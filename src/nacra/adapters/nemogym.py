"""Built-in ``nacra-adapter/1`` program for ``harness.kind: nemogym``.

Lab prototype (not part of Nacra). Registered on a worker as::

    worker:
      adapters:
        nemogym: [<nacra venv>/bin/python, -I, -B, <lab>/adapter/nemogym_adapter.py,
                  --gym-venv, <venv with nemo-gym>, --lab-dir, <lab>, --ports, 7891-7895]

It uses Nacra's own adapter library (``serve_stdio``, ``ManagedProcess``, the protocol models), the
way the built-in ``harbor`` adapter does, and never imports NeMo Gym: it drives Gym's CLI and HTTP
contract only (Gym needs Python >= 3.13.14 and lives in its own venv).

**Task** (one Gym row; see ``scripts/import_gym_tasks.py``)::

    environment/row.jsonl     the row as in Gym's dataset (responses_create_params + verifier fields)
    tests/nemogym.json        the verifier pin: {"resources_server": "mcqa[/flavor]", "overrides": [...]}
    instruction.md, task.toml  the prompt for humans, labels (nemogym_env=mcqa, ...)

**Arm** (``harness.kind: nemogym``)::

    harness:
      kind: nemogym
      version: "0.7.0"          # exact nemo-gym version; must be the one in --gym-venv
      agent: simple_agent       # optional: checked against the task config's agent implementation
      options:
        mode: per-trial         # per-trial (default): `gym eval run` starts head+servers, collects, stops
                                # shared: POST the row to a long-lived stack's environment server /run
        model_type: openai_model
        model_url: http://127.0.0.1:7872/v1     # used when no leased account carries a base_url
        shared_head: 127.0.0.1:7891              # shared mode: the stack's head server
        shared_log: <path>                       # shared mode: the stack's log (sliced into the bundle)
        model_failure: infra    # what a model-side failure (upstream 5xx/timeout) is: infra | void | zero
        pass_threshold: 0.5     # optional; without it only a 0/1 reward sets `passed`
        overrides: []           # extra non-secret Hydra overrides (key=value), e.g. fault injection
    model: stub-solve           # Gym's policy_model_name

**Classification** (``collect`` decides it, ``classify`` returns it):

=========================================================  =========================================
cancelled                                                  infra/cancelled (not retried)
adapter stopped the run at ``timeout_s``                   status timeout, infra/timeout (not retried)
scored row, ``mask_sample`` false                          ok; reward = verifier reward
scored row, ``mask_sample`` true                           void/<failure_kind or masked>
scored row without a finite reward                         void/no-reward
failed /run, the verifier (resources ``/verify``) raised   void/verifier-error
failed /run, the model upstream failed                     model_failure: infra/model-error (retried)
                                                           | void/model-error | zero (reward 0, ok)
failed /run, resources server unreachable or its routes    infra/resources-server (retried)
failed /run, anything else                                 infra/<gym failure class> (retried)
a server process died before readiness (per-trial)         infra/server-start-failed (retried unless
                                                           the log shows a deterministic error)
shared stack head unreachable (prepare)                    prepare failed -> infra/prepare-failed
=========================================================  =========================================
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from nacra.adapters.base import AdapterError, ProgressFn, progress
from nacra.adapters.process import DEFAULT_CAPTURE_MAX_BYTES, ManagedProcess, OutputCapture
from nacra.adapters.rpc import serve_stdio
from nacra.core.adapter_rpc import (
    AdapterDescription,
    ClassifyParams,
    CollectParams,
    CollectResult,
    PrepareParams,
    PrepareResult,
    RpcErrorCode,
    RunParams,
    RunResult,
)
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, TrialPhase

ADAPTER_VERSION = "0.1.0-lab"
log = logging.getLogger("nemogym-adapter")

_SECRETISH_KEY = re.compile(r"(api[_-]?key|token|secret|password|credential)", re.I)
_UPSTREAM_FAIL = re.compile(r"\[upstream_request_failed\].*?url=(\S+)\s+status=(\d+)")
_CONNECT_FAIL = re.compile(r"Cannot connect to host ([\w.\-]+):(\d+)")
_DETERMINISTIC_START = re.compile(
    r"can't open file|ModuleNotFoundError|ImportError|ConfigError|ValidationError|SyntaxError", re.I
)
_MODEL_FAILURE = ("infra", "void", "zero")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            with contextlib.suppress(json.JSONDecodeError):
                item = json.loads(line)
                if isinstance(item, dict):
                    out.append(item)
    return out


def _gym_version(site: Path) -> str:
    for meta in sorted(site.glob("nemo_gym-*.dist-info/METADATA")):
        for line in meta.read_text(encoding="utf-8").splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    return ""


def _lock_hash(site: Path) -> str:
    """Hash of the installed distributions (names + versions) of the Gym venv: what the adapter runs."""
    names = sorted(p.name for p in site.glob("*.dist-info"))
    return "sha256:" + hashlib.sha256("\n".join(names).encode()).hexdigest()


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds: TIME_WAIT is not "in use"
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _port_open(port: int) -> bool:
    """Whether something accepts connections on 127.0.0.1:port (a post-failure health probe)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", int(port))) == 0


def _server_entries(config: dict) -> dict[str, tuple[str, str]]:
    """``{top-level name: (server type, implementation)}`` of a Gym config (Hydra YAML)."""
    out: dict[str, tuple[str, str]] = {}
    for name, block in (config or {}).items():
        if not isinstance(block, dict) or len(block) != 1:
            continue
        server_type, inner = next(iter(block.items()))
        if server_type in (
            "resources_servers",
            "responses_api_agents",
            "responses_api_models",
            "environment_servers",
        ):
            if isinstance(inner, dict) and len(inner) == 1:
                out[name] = (server_type, next(iter(inner)))
    return out


class NemoGymAdapter:
    def __init__(
        self,
        *,
        gym_venv: Path,
        lab_dir: Path,
        ports: tuple[int, int],
        on_progress: ProgressFn | None,
        capture_max_bytes: int,
        kill_grace_s: float = 15.0,
    ) -> None:
        self.gym_venv = gym_venv
        self.site = next((gym_venv / "lib").glob("python3*/site-packages"))
        self.lab_dir = lab_dir
        self.ports = ports
        self.capture_max_bytes = capture_max_bytes
        self.kill_grace_s = kill_grace_s
        self._on_progress = on_progress
        self.gym_version = _gym_version(self.site)
        self.lock_hash = _lock_hash(self.site)
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._proc: ManagedProcess | None = None
        self._port_lock = None
        self._params: PrepareParams | None = None
        self._plan: dict[str, Any] = {}
        self._run: RunResult | None = None
        self._class: Classification | None = None
        self._omitted: dict[str, int] = {}

    # ------------------------------------------------------------------------------- describe
    def describe(self) -> AdapterDescription:
        return AdapterDescription(
            name="nemogym",
            version=ADAPTER_VERSION,
            harness_versions=([self.gym_version] if self.gym_version else []),
            agents=["simple_agent"],
            lock_hash=self.lock_hash,
            capabilities=["cancel", "trajectory"],
        )

    # -------------------------------------------------------------------------------- prepare
    def _options(self, params: PrepareParams) -> dict[str, Any]:
        o = dict(params.spec.harness.options)
        mode = o.get("mode", "per-trial")
        if mode not in ("per-trial", "shared"):
            raise AdapterError(
                RpcErrorCode.INVALID_PARAMS, "harness.options.mode must be per-trial or shared"
            )
        mf = o.get("model_failure", "infra")
        if mf not in _MODEL_FAILURE:
            raise AdapterError(
                RpcErrorCode.INVALID_PARAMS, f"harness.options.model_failure must be one of {_MODEL_FAILURE}"
            )
        overrides = o.get("overrides", [])
        if not isinstance(overrides, list) or not all(isinstance(x, str) and "=" in x for x in overrides):
            raise AdapterError(
                RpcErrorCode.INVALID_PARAMS, "harness.options.overrides must be a list of key=value"
            )
        for item in overrides:
            if _SECRETISH_KEY.search(item.split("=", 1)[0]):
                raise AdapterError(
                    RpcErrorCode.INVALID_PARAMS,
                    f"override {item.split('=', 1)[0]!r} looks like a secret; "
                    "keys reach Gym only from a leased account through ${oc.env:...}",
                )
        threshold = o.get("pass_threshold")
        if threshold is not None and _num(threshold) is None:
            raise AdapterError(RpcErrorCode.INVALID_PARAMS, "harness.options.pass_threshold must be a number")
        return {
            "mode": mode,
            "model_failure": mf,
            "overrides": overrides,
            "pass_threshold": _num(threshold),
            "model_type": str(o.get("model_type", "openai_model")),
            "model_url": o.get("model_url"),
            "shared_head": o.get("shared_head"),
            "shared_log": o.get("shared_log"),
        }

    def _task(self, task_dir: Path) -> tuple[dict, dict]:
        try:
            pin = json.loads((task_dir / "tests" / "nemogym.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdapterError.unsupported(
                f"task has no valid tests/nemogym.json: {type(exc).__name__}", reason="not-a-nemogym-task"
            ) from exc
        rows = _rows(task_dir / "environment" / "row.jsonl")
        if len(rows) != 1 or not isinstance(rows[0].get("responses_create_params"), dict):
            raise AdapterError.unsupported(
                "environment/row.jsonl must hold exactly one Gym row with responses_create_params",
                reason="not-a-nemogym-task",
            )
        if not isinstance(pin.get("resources_server"), str):
            raise AdapterError.unsupported(
                "tests/nemogym.json needs resources_server", reason="not-a-nemogym-task"
            )
        return pin, rows[0]

    def prepare(self, params: PrepareParams) -> PrepareResult:
        spec, harness = params.spec, params.spec.harness
        if harness.kind != "nemogym":
            raise AdapterError.unsupported(f"the nemogym adapter cannot run harness kind {harness.kind!r}")
        if spec.kind.value != "agent":
            raise AdapterError.unsupported(
                f"NeMo Gym has no {spec.kind.value} runs (agent trials only)", reason="kind-unsupported"
            )
        if harness.version != self.gym_version:
            raise AdapterError.unsupported(
                f"arm pins nemo-gym {harness.version!r}; this worker's Gym env has {self.gym_version} "
                "(a full adapter would build a pinned env under <home>/adapters/<lock>/)",
                reason="version-unavailable",
            )
        if not spec.model:
            raise AdapterError(RpcErrorCode.INVALID_PARAMS, "the arm needs a model (Gym's policy_model_name)")
        opts = self._options(params)
        task_dir, work, out = Path(params.task_dir), Path(params.work_dir), Path(params.output_dir)
        pin, row = self._task(task_dir)
        rs, _, flavor = pin["resources_server"].partition("/")
        cfg_path = self.site / "resources_servers" / rs / "configs" / f"{flavor or rs}.yaml"
        try:
            config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise AdapterError.unsupported(
                f"resources server {pin['resources_server']!r} is not in Gym {self.gym_version}",
                reason="unknown-resources-server",
            ) from exc
        entries = _server_entries(config)
        agents = [n for n, (t, _) in entries.items() if t == "responses_api_agents"]
        agent = pin.get("agent") or (agents[0] if len(agents) == 1 else None)
        if agent not in entries:
            raise AdapterError.unsupported(
                f"cannot tell the agent of {cfg_path.name}: {agents}", reason="config"
            )
        env_servers = [n for n, (t, _) in entries.items() if t == "environment_servers"]
        if harness.agent and entries[agent][1] != harness.agent:
            raise AdapterError.unsupported(
                f"arm wants agent {harness.agent!r}; the task's config uses {entries[agent][1]!r}",
                reason="agent-mismatch",
            )
        # model endpoint and key: a leased account wins over the arm's model_url
        model_url, key_env, child_env = opts["model_url"], None, {}
        for cred in params.credentials:
            if cred.base_url:
                model_url = cred.base_url
            if cred.env and key_env is None:
                key_env = cred.env[0]
        if key_env is None:  # no account: the stub ignores the key, Gym only needs one to be set
            key_env = "NGLAB_POLICY_API_KEY"
            child_env[key_env] = "unused-no-account"
        if not model_url and opts["mode"] == "per-trial":  # shared mode: the stack's model server has its own
            raise AdapterError(
                RpcErrorCode.INVALID_PARAMS,
                "no model endpoint: set harness.options.model_url or "
                "lease an openai-compatible account with a base_url",
            )
        work.mkdir(parents=True, exist_ok=True)
        (work / "tmp").mkdir(exist_ok=True)
        (out / "nemogym").mkdir(parents=True, exist_ok=True)
        clean = {k: v for k, v in row.items() if k != "agent_ref"}
        row_file = work / "row.jsonl"
        row_file.write_text(json.dumps(clean, ensure_ascii=False) + "\n", encoding="utf-8")
        self._params = params
        self._plan = {
            "mode": opts["mode"],
            "opts": opts,
            "rs": rs,
            "config": str(cfg_path),
            "entries": entries,
            "agent": agent,
            "env_servers": env_servers,
            "model_url": model_url,
            "key_env": key_env,
            "row": clean,
            "pin": pin,
        }
        notes = [
            f"nemo-gym {self.gym_version}",
            f"mode {opts['mode']}",
            f"resources server {rs}",
            f"agent {agent}",
        ]
        if opts["mode"] == "per-trial":
            self._prepare_per_trial(work, out, child_env)
        else:
            self._prepare_shared()
            notes.append(f"shared head {opts['shared_head']}")
        progress(self._on_progress, TrialPhase.PREPARING, "; ".join(notes))
        return PrepareResult(ready=True, lock_hash=self.lock_hash, notes=notes)

    def _lock_ports(self) -> None:
        lo, hi = self.ports
        lock_dir = self.lab_dir / "run" / "ports"
        lock_dir.mkdir(parents=True, exist_ok=True)
        fh = open(lock_dir / f"{lo}-{hi}.lock", "w")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise AdapterError.prepare_failed(
                f"port block {lo}-{hi} is held by another trial or a shared stack "
                "(Nacra gives adapters no per-slot port allocation)"
            ) from exc
        self._port_lock = fh
        busy = [p for p in range(lo, hi + 1) if not _port_free(p)]
        if busy:
            raise AdapterError.prepare_failed(f"ports {busy} on 127.0.0.1 are in use")

    def _prepare_per_trial(self, work: Path, out: Path, child_env: dict[str, str]) -> None:
        p, plan, opts = self._params, self._plan, self._plan["opts"]
        assert p is not None
        entries, agent = plan["entries"], plan["agent"]
        servers = [plan["rs"], agent, *plan["env_servers"]]
        lo, hi = self.ports
        if hi - lo + 1 < len(servers) + 2:
            raise AdapterError.unsupported(
                f"{len(servers) + 2} ports needed, {hi - lo + 1} configured", reason="ports"
            )
        self._lock_ports()
        port_map = {"head": lo, "policy_model": lo + 1 + len(servers)}
        overrides = [f"++head_server.port={lo}"]
        for i, name in enumerate(servers, start=1):
            stype, impl = entries[name]
            port_map[name] = lo + i
            overrides.append(f"++{name}.{stype}.{impl}.port={lo + i}")
        overrides.append(
            f"++policy_model.responses_api_models.{opts['model_type']}.port={port_map['policy_model']}"
        )
        agent_type, agent_impl = entries[agent]
        dataset = (
            f"++{agent}.{agent_type}.{agent_impl}.datasets=[{{name: nacra_task, type: validation, "
            f"jsonl_fpath: {work / 'row.jsonl'}, license: Apache 2.0}}]"
        )
        gym = str(self.gym_venv / "bin" / "gym")
        argv = [
            gym,
            "eval",
            "run",
            "--resources-server",
            plan["pin"]["resources_server"],
            "--model-type",
            opts["model_type"],
            "--model",
            p.spec.model or "",
            "--model-url",
            plan["model_url"],
            "--agent",
            agent,
            "--split",
            "validation",
            "--output",
            str(out / "nemogym" / "rollouts.jsonl"),
            "--num-repeats",
            "1",
            "--concurrency",
            "1",
            "--no-health-check",
            dataset,
            "++policy_api_key=${oc.env:" + plan["key_env"] + "}",
            f"++uv_venv_dir={self.lab_dir / 'gym-venvs'}",
            "++skip_venv_if_present=true",
            "++route_failures_to_sidecar=true",
            "++model_endpoint_readiness_timeout_seconds=30",
            *overrides,
            *[f"++{o}" if not o.startswith("+") else o for o in plan["pin"].get("overrides", [])],
            *[f"++{o}" if not o.startswith("+") else o for o in opts["overrides"]],
        ]
        env = dict(os.environ)
        env.update(child_env)
        env.update(
            {
                "NGLAB_NO_RAY": "1",
                "PYTHONPATH": str(self.lab_dir / "gympatch"),
                "MLFLOW_DISABLE_AGENT_HINT": "1",
                "TMPDIR": str(work / "tmp"),
                "HF_HUB_OFFLINE": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        plan.update(argv=argv, env=env, port_map=port_map)
        (out / "nemogym" / "command.json").write_text(
            json.dumps(
                {
                    "argv": argv,
                    "cwd": str(work),
                    "ports": port_map,
                    "env_added": sorted(k for k in env if k not in os.environ),
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    def _head(self, path: str, timeout: float = 5.0) -> tuple[int, bytes]:
        head = self._plan["opts"]["shared_head"]
        req = urllib.request.Request(f"http://{head}{path}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def _prepare_shared(self) -> None:
        plan, opts = self._plan, self._plan["opts"]
        head = opts["shared_head"]
        if not isinstance(head, str) or not re.fullmatch(r"127\.0\.0\.1:\d+", head):
            raise AdapterError(
                RpcErrorCode.INVALID_PARAMS, "harness.options.shared_head must be 127.0.0.1:<port>"
            )
        try:
            code, _ = self._head("/readyz")
            if code != 200:
                raise AdapterError.prepare_failed(
                    f"shared NeMo Gym stack at {head} is not ready (readyz {code})"
                )
            code, body = self._head("/global_config_dict_yaml")
        except (OSError, urllib.error.URLError) as exc:
            raise AdapterError.prepare_failed(
                f"shared NeMo Gym stack at {head} is unreachable: {type(exc).__name__}"
            ) from exc
        text = json.loads(body) if body[:1] == b'"' else body.decode()
        gcfg = yaml.safe_load(text)
        served = gcfg.get("policy_model_name")
        model = self._params.spec.model if self._params else None
        if served != model:
            raise AdapterError.unsupported(
                f"the shared stack at {head} serves model {served!r}, the arm wants {model!r} "
                "(a Gym model server is bound to one model)",
                reason="shared-model-mismatch",
            )
        entries = _server_entries(gcfg)
        agent = plan["agent"]
        env_server = next(
            (
                n
                for n, (t, _) in entries.items()
                if t == "environment_servers"
                and (gcfg[n][t][entries[n][1]].get("agent_server") or {}).get("name") == agent
            ),
            None,
        )
        if agent not in entries or env_server is None:
            raise AdapterError.unsupported(
                f"the shared stack at {head} has no environment server for agent {agent!r}",
                reason="shared-agent-missing",
            )
        stype, impl = entries[env_server]
        srv = gcfg[env_server][stype][impl]
        rs_cfg = (
            gcfg[plan["rs"]]["resources_servers"][entries[plan["rs"]][1]] if plan["rs"] in entries else {}
        )
        pm = gcfg.get("policy_model", {}).get("responses_api_models", {})
        pm_cfg = next(iter(pm.values()), {}) if pm else {}
        plan["run_url"] = f"http://{srv.get('host', '127.0.0.1')}:{srv['port']}/run"
        plan["port_map"] = {
            "head": int(head.split(":")[1]),
            env_server: srv["port"],
            plan["rs"]: rs_cfg.get("port"),
            "policy_model": pm_cfg.get("port"),
        }
        plan["model_url"] = pm_cfg.get("openai_base_url", plan["model_url"])
        (Path(self._params.output_dir) / "nemogym" / "shared_stack.json").write_text(
            json.dumps(
                {"head": head, "run_url": plan["run_url"], "ports": plan["port_map"], "model": served},
                indent=1,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------------------------ run
    def run(self, params: RunParams) -> RunResult:
        if self._params is None:
            raise AdapterError.prepare_failed("run called before a successful prepare")
        if self._cancelled.is_set():
            self._run = RunResult(duration_s=0.0, cancelled=True)
            return self._run
        if self._plan["mode"] == "per-trial":
            self._run = self._run_per_trial(params.timeout_s)
        else:
            self._run = self._run_shared(params.timeout_s)
        return self._run

    def _run_per_trial(self, timeout_s: float) -> RunResult:
        out = Path(self._params.output_dir) / "nemogym"
        stdout = OutputCapture(out / "gym.log", self.capture_max_bytes, name="gym stdout")
        stderr = OutputCapture(out / "gym.stderr.log", self.capture_max_bytes, name="gym stderr")
        t0 = time.monotonic()
        try:
            try:
                proc = ManagedProcess(
                    self._plan["argv"],
                    cwd=self._params.work_dir,
                    env=self._plan["env"],
                    stdout=stdout.fd,
                    stderr=stderr.fd,
                )
            except OSError as exc:
                raise AdapterError.prepare_failed(f"cannot start gym: {exc}") from exc
            stdout.started()
            stderr.started()
            with self._lock:
                self._proc = proc
            progress(self._on_progress, TrialPhase.RUNNING, f"gym eval run (pid {proc.program_pid})")
            code = proc.wait(timeout_s)
            timed_out = code is None and not self._cancelled.is_set()
            if code is None:  # SIGINT first: Gym's RunHelper shuts its servers down on an interrupt
                proc.terminate(self.kill_grace_s, first_signal=signal.SIGINT)
                code = proc.returncode
            else:
                proc.kill()
        finally:
            self._omitted = {"gym_stdout": stdout.finish(), "gym_stderr": stderr.finish()}
        cancelled = self._cancelled.is_set()
        return RunResult(
            exit_code=None if (timed_out or cancelled) else code,
            duration_s=round(time.monotonic() - t0, 3),
            timed_out=timed_out,
            cancelled=cancelled,
        )

    def _run_shared(self, timeout_s: float) -> RunResult:
        p, plan = self._params, self._plan
        out = Path(p.output_dir) / "nemogym"
        body = dict(plan["row"])
        body["agent_ref"] = {"name": plan["agent"]}
        body["_ng_task_index"] = 0
        body["_ng_rollout_index"] = p.spec.index
        (out / "rollouts_materialized_inputs.jsonl").write_text(json.dumps(body, ensure_ascii=False) + "\n")
        log_path = Path(plan["opts"]["shared_log"]) if plan["opts"].get("shared_log") else None
        start_off = log_path.stat().st_size if log_path and log_path.is_file() else 0
        result: dict[str, Any] = {}

        def post() -> None:
            req = urllib.request.Request(
                plan["run_url"],
                data=json.dumps(body).encode(),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s + 5) as resp:
                    result["status"], result["body"] = resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                result["status"], result["body"] = exc.code, exc.read()
            except Exception as exc:  # connection refused, reset, timeout
                result["error"] = f"{type(exc).__name__}: {exc}"

        t0 = time.monotonic()
        progress(self._on_progress, TrialPhase.RUNNING, f"POST {plan['run_url']}")
        worker = threading.Thread(target=post, daemon=True)
        worker.start()
        deadline = t0 + timeout_s
        while worker.is_alive() and time.monotonic() < deadline and not self._cancelled.is_set():
            worker.join(0.2)
        timed_out = worker.is_alive() and not self._cancelled.is_set()
        cancelled = self._cancelled.is_set()
        duration = round(time.monotonic() - t0, 3)
        if log_path and log_path.is_file():  # this trial's slice of the shared stack's log (slots=1 only)
            with open(log_path, "rb") as fh:
                fh.seek(start_off)
                (out / "shared-stack.log").write_bytes(fh.read(4 * 1024 * 1024))
        if not worker.is_alive():
            if result.get("status") == 200:
                with contextlib.suppress(json.JSONDecodeError):
                    row = json.loads(result["body"])
                    merged = {**body, **row} if isinstance(row, dict) else body
                    (out / "rollouts.jsonl").write_text(json.dumps(merged, ensure_ascii=False) + "\n")
            else:  # Gym's own failure-sidecar shape (rollout_collection._agent_request_failure_row)
                probe = {name: _port_open(port) for name, port in plan["port_map"].items() if port}
                fail = {
                    "_nglab_port_probe": probe,
                    "_ng_failure_class": "agent_run_error" if "status" in result else "transport_error",
                    "_ng_failure_message": result.get("error")
                    or f"/run answered HTTP {result.get('status')}",
                    "_ng_failure_http_status": result.get("status"),
                    "_ng_failure_response_body": (result.get("body") or b"").decode("utf-8", "replace")[
                        :20000
                    ],
                    "_ng_task_index": 0,
                    "_ng_rollout_index": p.spec.index,
                    "agent_ref": body["agent_ref"],
                }
                (out / "rollouts_failures.jsonl").write_text(json.dumps(fail, ensure_ascii=False) + "\n")
        return RunResult(
            exit_code=None if (timed_out or cancelled) else (0 if result.get("status") == 200 else 1),
            duration_s=duration,
            timed_out=timed_out,
            cancelled=cancelled,
        )

    # -------------------------------------------------------------------------------- collect
    def _diagnose(self, failure: dict, logs: str) -> tuple[str, str]:
        """Which component failed a /run: (stage, evidence). Gym 0.7.0's legacy path reports every failed
        /run as `agent_run_error`, so the stage comes from the servers' `upstream_request_failed` lines (the
        failing URL, mapped through the ports this adapter assigned) or the nested error body."""
        plan = self._plan
        ports = plan.get("port_map", {})
        rs_port = ports.get(plan["rs"])
        model_netloc = re.sub(r"^https?://", "", str(plan.get("model_url", ""))).split("/")[0]
        body = (
            str(failure.get("_ng_failure_response_body") or "")
            + " "
            + str(failure.get("_ng_failure_message") or "")
        )
        failed = _UPSTREAM_FAIL.findall(logs)
        probe = failure.get("_nglab_port_probe") or {}
        if probe and probe.get(plan["rs"]) is False:
            return (
                "resources",
                f"resources server {plan['rs']} no longer accepts connections (probe after the failed /run)",
            )
        if probe and not all(probe.values()):
            down = sorted(k for k, v in probe.items() if not v)
            return "stack", f"shared stack servers down after the failed /run: {down}"
        for url, status in failed:
            if model_netloc and model_netloc in url:
                return "model", f"model upstream {url} answered {status}"
        for url, status in failed:
            if rs_port and f":{rs_port}/verify" in url:
                return "verifier", f"resources server /verify answered {status}"
        for host, port in _CONNECT_FAIL.findall(logs + " " + body):
            if rs_port and int(port) == rs_port:
                return "resources", f"resources server {host}:{port} unreachable"
            if model_netloc.endswith(f":{port}"):
                return "model", f"model upstream {host}:{port} unreachable"
        for url, status in failed:
            if rs_port and f":{rs_port}/" in url:
                return "resources", f"resources server {url} answered {status}"
        if "SimpleModelServer" in body and "calling an inner server" in body:
            return "model", "the model server's upstream call failed (from the /run error body)"
        if re.search(r"TypeError|ValueError|KeyError|AttributeError|AssertionError", body) and not failed:
            return (
                "verifier",
                "an exception raised inside a server (from the /run error body; no upstream failure logged)",
            )
        return "unknown", str(failure.get("_ng_failure_class") or "agent_run_error")

    def collect(self, params: CollectParams) -> CollectResult:
        out = Path(params.output_dir)
        ng = out / "nemogym"
        run = self._run
        plan = self._plan
        opts = plan.get("opts", {})
        rollouts = _rows(ng / "rollouts.jsonl")
        failures = _rows(ng / "rollouts_failures.jsonl")
        logs = ""
        for name in ("gym.log", "gym.stderr.log", "shared-stack.log"):
            f = ng / name
            if f.is_file():
                logs += f.read_text(encoding="utf-8", errors="replace")
        metrics: dict[str, Any] = {
            "nemogym.mode": plan.get("mode", ""),
            "nemogym.version": self.gym_version,
            "nemogym.resources_server": plan.get("rs", ""),
            "nemogym.agent": plan.get("agent", ""),
        }
        for k, v in self._omitted.items():
            if v:
                metrics[f"capture.{k}_omitted_bytes"] = v
        status, reward, passed, error = OutcomeStatus.ERROR, None, None, None
        cls = Classification(kind=ClassKind.INFRA, reason="no-rollout", retryable=True)
        extra: dict[str, Any] = {}
        row = rollouts[0] if len(rollouts) == 1 else None
        if row is not None:
            for key in ("_ng_task_index", "_ng_rollout_index", "_ng_attempt_index"):
                if isinstance(row.get(key), (int, float)):
                    metrics[f"nemogym.{key.removeprefix('_ng_')}"] = row[key]
            for name, value in (row.get("reward_components") or {}).items():
                if _num(value) is not None:
                    metrics[f"reward.{name}"] = _num(value)
            if row.get("failure_kind"):
                metrics["nemogym.failure_kind"] = str(row["failure_kind"])
            verifier = {
                k: row[k]
                for k in ("expected_answer", "extracted_answer", "failure_kind", "failure_reason")
                if k in row
            }
            extra["nemogym"] = {"verifier": verifier}
        if run is not None and run.cancelled:
            status, error = OutcomeStatus.CANCELLED, "cancelled"
            cls = Classification(kind=ClassKind.INFRA, reason="cancelled")
        elif run is not None and run.timed_out:
            status = OutcomeStatus.TIMEOUT
            error = (
                f"the rollout did not finish within timeout_s; the adapter stopped it ({plan.get('mode')})"
            )
            if row is not None and _num(row.get("reward")) is not None:
                metrics["reported.reward"] = _num(row["reward"])
            cls = Classification(kind=ClassKind.INFRA, reason="timeout", retryable=False)
        elif len(rollouts) > 1 or (rollouts and failures):
            error = f"expected one rollout, got {len(rollouts)} rows and {len(failures)} failure rows"
            cls = Classification(kind=ClassKind.INFRA, reason="multiple-rollouts", retryable=False)
        elif row is not None:
            r = _num(row.get("reward"))
            if row.get("mask_sample"):
                status = OutcomeStatus.COMPLETED
                if r is not None:
                    metrics["nemogym.masked_reward"] = r
                error = str(row.get("failure_reason") or "Gym masked this sample (mask_sample=true)")[:4096]
                cls = Classification(
                    kind=ClassKind.VOID, reason=str(row.get("failure_kind") or "masked")[:200]
                )
            elif r is None:
                status, error = (
                    OutcomeStatus.COMPLETED,
                    f"rollout has no finite reward: {row.get('reward')!r}",
                )
                cls = Classification(kind=ClassKind.VOID, reason="no-reward")
            else:
                status, reward = OutcomeStatus.COMPLETED, r
                threshold = opts.get("pass_threshold")
                passed = (r >= threshold) if threshold is not None else {0.0: False, 1.0: True}.get(r)
                cls = Classification(kind=ClassKind.OK)
        elif failures:
            fail = failures[0]
            stage, evidence = self._diagnose(fail, logs)
            metrics.update(
                {
                    "nemogym.failure_class": str(fail.get("_ng_failure_class") or ""),
                    "nemogym.failure_stage": stage,
                    "nemogym.failure_http_status": fail.get("_ng_failure_http_status"),
                }
            )
            if fail.get("_ng_failure_kind"):
                metrics["nemogym.failure_kind"] = str(fail["_ng_failure_kind"])
            error = f"{evidence}; {fail.get('_ng_failure_message') or ''}"[:4096]
            if stage == "verifier":
                cls = Classification(kind=ClassKind.VOID, reason="verifier-error")
            elif stage == "model":
                mf = opts.get("model_failure", "infra")
                if mf == "zero":
                    status, reward, passed = OutcomeStatus.COMPLETED, 0.0, False
                    metrics["nemogym.failure_counted_as_zero"] = True
                    cls = Classification(kind=ClassKind.OK)
                elif mf == "void":
                    cls = Classification(kind=ClassKind.VOID, reason="model-error")
                else:
                    cls = Classification(kind=ClassKind.INFRA, reason="model-error", retryable=True)
            elif stage == "resources":
                cls = Classification(kind=ClassKind.INFRA, reason="resources-server", retryable=True)
            elif stage == "stack":
                cls = Classification(kind=ClassKind.INFRA, reason="shared-stack-down", retryable=True)
            else:
                cls = Classification(
                    kind=ClassKind.INFRA,
                    reason=str(fail.get("_ng_failure_class") or "agent-run-error")[:200],
                    retryable=not bool(fail.get("_ng_failure_terminal")),
                )
        else:
            dead = re.search(r"Process `([^`]+)` finished unexpectedly", logs)
            if dead:
                deterministic = bool(_DETERMINISTIC_START.search(logs))
                error = f"Gym server `{dead.group(1)}` died before readiness" + (
                    " (deterministic start error)" if deterministic else ""
                )
                metrics["nemogym.failed_server"] = dead.group(1)
                cls = Classification(
                    kind=ClassKind.INFRA, reason="server-start-failed", retryable=not deterministic
                )
            elif "never answered within" in logs:
                error = "a model endpoint never answered Gym's readiness probe"
                cls = Classification(
                    kind=ClassKind.INFRA, reason="model-endpoint-unreachable", retryable=True
                )
            elif run is not None and run.exit_code not in (0, None):
                error = f"gym exited {run.exit_code} without a rollout or a failure row"
                cls = Classification(kind=ClassKind.INFRA, reason="gym-error", retryable=True)
            else:
                error = "gym wrote no rollout and no failure row"
        self._class = cls
        outcome = Outcome(
            status=status,
            reward=reward,
            passed=passed,
            exit_code=run.exit_code if run else None,
            duration_s=run.duration_s if run else None,
            error=error,
            metrics=metrics,
            **extra,
        )
        trajectory = self._write_trajectory(out, row, failures[0] if failures else None, cls)
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        (ng / "adapter_decision.json").write_text(
            json.dumps(
                {"outcome": outcome.model_dump(mode="json"), "classification": cls.model_dump(mode="json")},
                indent=1,
            )
        )
        return CollectResult(outcome=outcome, trajectory=trajectory, files=files[:1000])

    def _write_trajectory(
        self, out: Path, row: dict | None, failure: dict | None, cls: Classification
    ) -> str | None:
        """A plain-JSON trajectory of the episode (Gym 0.7.0's ATIF exporter needs `ng_trajectory`, which the
        simple_agent records only with model-call capture on). Messages in, Responses output items out
        (message, function_call, function_call_output, reasoning), then the verifier's result."""
        plan, p = self._plan, self._params
        if p is None:
            return None
        rcp = (row or plan.get("row") or {}).get("responses_create_params", {})
        steps: list[dict[str, Any]] = []
        for item in rcp.get("input", []) if isinstance(rcp.get("input"), list) else []:
            steps.append(
                {"source": item.get("role", "user"), "kind": "message", "content": item.get("content")}
            )
        for item in ((row or {}).get("response") or {}).get("output", []) or []:
            kind = item.get("type")
            step: dict[str, Any] = {
                "source": "agent" if kind != "function_call_output" else "tool",
                "kind": kind,
            }
            if kind == "message":
                step["content"] = "".join(
                    c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict)
                )
            elif kind == "function_call":
                step.update(
                    name=item.get("name"), arguments=item.get("arguments"), call_id=item.get("call_id")
                )
            elif kind == "function_call_output":
                step.update(call_id=item.get("call_id"), output=item.get("output"))
            else:
                step["raw"] = item
            steps.append(step)
        doc = {
            "schema_version": "nemogym-lab-trajectory/1",
            "session_id": f"{p.trial_id}-a{p.attempt}",
            "agent": {
                "name": f"nemogym/{plan.get('agent')}",
                "version": self.gym_version,
                "model_name": p.spec.model,
            },
            "task": {"name": p.spec.task, "version": p.spec.task_version, "resources_server": plan.get("rs")},
            "tools": rcp.get("tools", []),
            "steps": steps,
            "verifier": None
            if row is None
            else {
                k: row.get(k)
                for k in (
                    "reward",
                    "mask_sample",
                    "failure_kind",
                    "failure_reason",
                    "expected_answer",
                    "extracted_answer",
                )
                if k in row
            },
            "failure": failure and {k: v for k, v in failure.items() if k.startswith("_ng_failure")},
            "classification": cls.model_dump(mode="json"),
            "usage": ((row or {}).get("response") or {}).get("usage"),
        }
        (out / "trajectory.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return "trajectory.json"

    # ------------------------------------------------------------------------------- classify
    def classify(self, params: ClassifyParams) -> Classification:
        if self._cancelled.is_set():
            return Classification(kind=ClassKind.INFRA, reason="cancelled")
        return self._class or Classification(kind=ClassKind.INFRA, reason="no-collect", retryable=True)

    # --------------------------------------------------------------------------- cancel/close
    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            proc = self._proc
        if proc is not None and proc.alive():
            proc.signal(signal.SIGINT)
            timer = threading.Timer(self.kill_grace_s, proc.kill)
            timer.daemon = True
            timer.start()

    def close(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is not None and proc.alive():
            proc.terminate(self.kill_grace_s, first_signal=signal.SIGINT)
        if self._port_lock is not None:
            with contextlib.suppress(OSError):
                self._port_lock.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Built-in nacra-adapter/1 program for NeMo Gym")
    ap.add_argument(
        "--gym-venv",
        type=Path,
        default=Path(os.environ.get("NACRA_NEMOGYM_VENV", str(Path(sys.executable).parent.parent))),
    )
    ap.add_argument(
        "--lab-dir",
        type=Path,
        default=Path(os.environ.get("NACRA_NEMOGYM_DIR", str(Path(tempfile.gettempdir()) / "nacra-nemogym"))),
    )
    ap.add_argument(
        "--ports",
        default=os.environ.get("NACRA_NEMOGYM_PORTS", "7891-7895"),
        help="LO-HI: the 127.0.0.1 port block per-trial stacks use",
    )
    ap.add_argument("--capture-max-bytes", type=int, default=DEFAULT_CAPTURE_MAX_BYTES)
    a = ap.parse_args(argv)
    a.lab_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.ports.split("-"))
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return serve_stdio(
        lambda on_progress: NemoGymAdapter(
            gym_venv=a.gym_venv,
            lab_dir=a.lab_dir,
            ports=(lo, hi),
            on_progress=on_progress,
            capture_max_bytes=max(65536, a.capture_max_bytes),
        )
    )


if __name__ == "__main__":
    sys.exit(main())
