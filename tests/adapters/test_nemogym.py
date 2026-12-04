"""The built-in NeMo Gym adapter (``harness.kind: nemogym``).

NeMo Gym itself is never installed: a fake Gym venv holds the ``nemo_gym`` dist-info, one
resources-server config and a ``bin/gym`` that runs ``fake_gym.py``, which writes what Gym 0.7.0
writes (a rollout row, a failure-sidecar row, or log lines). Shared mode talks to a small HTTP
server standing in for a long-lived Gym stack. What is under test is the adapter's job: refusing
arms and tasks it cannot run, building the ``gym eval run`` invocation, enforcing ``timeout_s``, and
classifying what Gym wrote.
"""

from __future__ import annotations

import json
import random
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from nacra.adapters.base import AdapterError
from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.nemogym import NemoGymAdapter
from nacra.core.adapter_rpc import (
    ClassifyParams,
    CollectParams,
    MaterializedCredential,
    RpcErrorCode,
    RunParams,
)
from nacra.core.models import ClassKind, EvidenceKind, OutcomeStatus

HERE = Path(__file__).resolve().parent
GYM_VERSION = "0.7.0"
MODEL_URL = "http://127.0.0.1:9/v1"  # never called: the fake gym does not talk to a model

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the NeMo Gym adapter uses flock and signals")

# a resources server, its simple agent, as Gym 0.7.0's resources_servers/mcqa/configs/mcqa.yaml
MCQA_CONFIG = {
    "mcqa": {"resources_servers": {"mcqa": {"host": "127.0.0.1", "port": 0}}},
    "mcqa_simple_agent": {
        "responses_api_agents": {"simple_agent": {"port": 0, "resources_server": {"name": "mcqa"}}}
    },
}


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _free_block(size: int = 4) -> tuple[int, int]:
    for _ in range(200):
        lo = random.randint(20000, 60000)
        if all(_port_free(p) for p in range(lo, lo + size)):
            return lo, lo + size - 1
    raise RuntimeError("no free port block")


@pytest.fixture
def gym_venv(tmp_path: Path) -> Path:
    venv = tmp_path / "gym-venv"
    site = venv / "lib" / "python3.13" / "site-packages"
    dist = site / f"nemo_gym-{GYM_VERSION}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.4\nName: nemo-gym\nVersion: {GYM_VERSION}\n")
    (site / "pydantic-2.9.0.dist-info").mkdir()
    configs = site / "resources_servers" / "mcqa" / "configs"
    configs.mkdir(parents=True)
    (configs / "mcqa.yaml").write_text(yaml.safe_dump(MCQA_CONFIG))
    (venv / "bin").mkdir()
    gym = venv / "bin" / "gym"
    gym.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_gym.py"}" "$@"\n')
    gym.chmod(0o755)
    return venv


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    """A NeMo Gym task: one dataset row and the verifier pin."""
    d = tmp_path / "task"
    (d / "environment").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "instruction.md").write_text("Answer the multiple-choice question.\n")
    row = {
        "responses_create_params": {"input": [{"role": "user", "content": "Which answer? A or B"}]},
        "expected_answer": "B",
        "agent_ref": {"name": "mcqa_simple_agent"},
    }
    (d / "environment" / "row.jsonl").write_text(json.dumps(row) + "\n")
    (d / "tests" / "nemogym.json").write_text(json.dumps({"resources_server": "mcqa"}))
    return d


def _adapter(tmp_path: Path, gym_venv: Path, ports: tuple[int, int] | None = None) -> NemoGymAdapter:
    return NemoGymAdapter(
        gym_venv=gym_venv,
        lab_dir=tmp_path / "lab",
        ports=ports or _free_block(),
        on_progress=None,
        capture_max_bytes=1 << 20,
        kill_grace_s=3.0,
    )


def _trial(make_trial, scenario: str | None = "ok", *, version: str = GYM_VERSION, **options: Any):
    options.setdefault("model_url", MODEL_URL)
    if scenario is not None:
        options.setdefault("overrides", []).append(f"fake.scenario={scenario}")
    return make_trial(kind="nemogym", version=version, options=options)


def _session(adapter: NemoGymAdapter, params, timeout_s: float = 30):
    description = adapter.describe()
    prep = adapter.prepare(params)
    run = adapter.run(RunParams(timeout_s=timeout_s))
    collected = adapter.collect(CollectParams(output_dir=params.output_dir))
    cls = adapter.classify(ClassifyParams(outcome=collected.outcome, exit_code=run.exit_code))
    adapter.close()
    return description, prep, run, collected, cls


def _ng(params) -> Path:
    return Path(params.output_dir) / "nemogym"


# ------------------------------------------------------------------------------- a scored rollout


def test_scored_rollout_is_graded_and_the_invocation_recorded(tmp_path, gym_venv, make_trial, make_params):
    ports = _free_block()
    params = make_params(_trial(make_trial))
    description, prep, run, collected, cls = _session(_adapter(tmp_path, gym_venv, ports), params)

    assert description.harness_versions == [GYM_VERSION] and description.lock_hash.startswith("sha256:")
    assert prep.notes[:2] == [f"nemo-gym {GYM_VERSION}", "mode per-trial"]
    assert run.exit_code == 0
    out = collected.outcome
    assert (out.status, out.reward, out.passed, cls.kind) == (
        OutcomeStatus.COMPLETED,
        1.0,
        True,
        ClassKind.OK,
    )
    assert out.metrics["reward.accuracy"] == 1.0 and out.metrics["nemogym.resources_server"] == "mcqa"
    assert out.model_extra["nemogym"]["verifier"]["extracted_answer"] == "B"

    argv = json.loads((_ng(params) / "seen.json").read_text())["argv"]
    assert argv[argv.index("--model") + 1] == "model-a"
    assert argv[argv.index("--model-url") + 1] == MODEL_URL
    assert argv[argv.index("--resources-server") + 1] == "mcqa"
    assert f"++head_server.port={ports[0]}" in argv
    assert f"++mcqa.resources_servers.mcqa.port={ports[0] + 1}" in argv
    assert "++policy_api_key=${oc.env:NGLAB_POLICY_API_KEY}" in argv  # a reference, never a value
    command = json.loads((_ng(params) / "command.json").read_text())
    assert command["ports"]["head"] == ports[0]

    trajectory = json.loads(Path(params.output_dir, collected.trajectory).read_text())
    assert [s["kind"] for s in trajectory["steps"]] == [
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert trajectory["verifier"]["reward"] == 1.0 and trajectory["classification"]["kind"] == "ok"
    decision = json.loads((_ng(params) / "adapter_decision.json").read_text())
    assert decision["outcome"]["reward"] == 1.0
    # the dataset row Gym reads is the task's row without its agent_ref
    assert "agent_ref" not in json.loads(Path(params.work_dir, "row.jsonl").read_text())


def test_partial_reward_passes_only_with_a_threshold(tmp_path, gym_venv, make_trial, make_params):
    _, _, _, collected, _ = _session(_adapter(tmp_path, gym_venv), make_params(_trial(make_trial, "partial")))
    assert (collected.outcome.reward, collected.outcome.passed) == (0.5, None)

    params = make_params(_trial(make_trial, "partial", pass_threshold=0.5))
    _, _, _, collected, _ = _session(_adapter(tmp_path, gym_venv), params)
    assert (collected.outcome.reward, collected.outcome.passed) == (0.5, True)


# ------------------------------------------------------------------- the classification table


@pytest.mark.parametrize(
    ("scenario", "status", "kind", "reason", "retryable"),
    [
        ("masked", OutcomeStatus.COMPLETED, ClassKind.VOID, "judge_refused", False),
        ("nan", OutcomeStatus.COMPLETED, ClassKind.VOID, "no-reward", False),
        ("two_rows", OutcomeStatus.ERROR, ClassKind.INFRA, "multiple-rollouts", False),
        ("model_fail", OutcomeStatus.ERROR, ClassKind.INFRA, "model-error", True),
        ("verifier_fail", OutcomeStatus.ERROR, ClassKind.VOID, "verifier-error", False),
        ("resources_down", OutcomeStatus.ERROR, ClassKind.INFRA, "resources-server", True),
        ("terminal_fail", OutcomeStatus.ERROR, ClassKind.INFRA, "agent_timeout", False),
        ("server_died", OutcomeStatus.ERROR, ClassKind.INFRA, "server-start-failed", False),
        ("server_died_flaky", OutcomeStatus.ERROR, ClassKind.INFRA, "server-start-failed", True),
        ("model_never_ready", OutcomeStatus.ERROR, ClassKind.INFRA, "model-endpoint-unreachable", True),
        ("exit_silently", OutcomeStatus.ERROR, ClassKind.INFRA, "gym-error", True),
    ],
)
def test_what_gym_wrote_maps_to_outcome_and_classification(
    tmp_path, gym_venv, make_trial, make_params, scenario, status, kind, reason, retryable
):
    _, _, _, collected, cls = _session(
        _adapter(tmp_path, gym_venv), make_params(_trial(make_trial, scenario))
    )
    assert collected.outcome.status is status
    assert (cls.kind, cls.reason, cls.retryable) == (kind, reason, retryable)
    assert collected.outcome.reward is None  # a trial that is not a genuine result never carries a reward


def test_masked_sample_keeps_its_reward_only_as_a_metric(tmp_path, gym_venv, make_trial, make_params):
    _, _, _, collected, _ = _session(_adapter(tmp_path, gym_venv), make_params(_trial(make_trial, "masked")))
    assert collected.outcome.reward is None and collected.outcome.metrics["nemogym.masked_reward"] == 0.0
    assert collected.outcome.error == "judge said no"


@pytest.mark.parametrize(
    ("model_failure", "kind", "reward", "passed"),
    [
        ("zero", ClassKind.OK, 0.0, False),
        ("void", ClassKind.VOID, None, None),
        ("infra", ClassKind.INFRA, None, None),
    ],
)
def test_model_failure_policy_is_the_arms_choice(
    tmp_path, gym_venv, make_trial, make_params, model_failure, kind, reward, passed
):
    params = make_params(_trial(make_trial, "model_fail", model_failure=model_failure))
    _, _, _, collected, cls = _session(_adapter(tmp_path, gym_venv), params)
    assert cls.kind is kind
    assert (collected.outcome.reward, collected.outcome.passed) == (reward, passed)
    assert collected.outcome.metrics["nemogym.failure_stage"] == "model"


# ---------------------------------------------------------------------------- timeout and cancel


def test_timeout_interrupts_gym_and_is_not_retried(tmp_path, gym_venv, make_trial, make_params):
    params = make_params(_trial(make_trial, "hang"))
    t0 = time.monotonic()
    _, _, run, collected, cls = _session(_adapter(tmp_path, gym_venv), params, timeout_s=2)
    assert time.monotonic() - t0 < 20
    assert run.timed_out and run.exit_code is None
    assert (_ng(params) / "got-sigint").exists()  # SIGINT first, so Gym can stop its servers
    assert collected.outcome.status is OutcomeStatus.TIMEOUT and collected.outcome.reward is None
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "timeout", False)


def test_cancel_interrupts_gym(tmp_path, gym_venv, make_trial, make_params):
    adapter = _adapter(tmp_path, gym_venv)
    params = make_params(_trial(make_trial, "hang"))
    adapter.prepare(params)
    threading.Timer(1.5, adapter.cancel).start()
    t0 = time.monotonic()
    run = adapter.run(RunParams(timeout_s=60))
    assert run.cancelled and time.monotonic() - t0 < 20
    collected = adapter.collect(CollectParams(output_dir=params.output_dir))
    cls = adapter.classify(ClassifyParams(outcome=collected.outcome))
    adapter.close()
    assert collected.outcome.status is OutcomeStatus.CANCELLED
    assert (cls.kind, cls.reason) == (ClassKind.INFRA, "cancelled")


# ------------------------------------------------------------------------- model endpoint and keys


def test_leased_account_endpoint_and_key_reach_gym_by_reference(
    tmp_path, gym_venv, make_trial, make_params, monkeypatch
):
    secret = "sk-test-FAKE-nemogym-key"
    monkeypatch.setenv("LAB_OPENAI_KEY", secret)
    cred = MaterializedCredential(
        account="lab", provider="openai-compatible", env=["LAB_OPENAI_KEY"], base_url="http://127.0.0.1:8/v1"
    )
    params = make_params(_trial(make_trial), credentials=[cred])
    _session(_adapter(tmp_path, gym_venv), params)
    seen = json.loads((_ng(params) / "seen.json").read_text())
    argv = seen["argv"]
    assert argv[argv.index("--model-url") + 1] == "http://127.0.0.1:8/v1"  # the account wins
    assert "++policy_api_key=${oc.env:LAB_OPENAI_KEY}" in argv and seen["key_present"]
    for f in Path(params.output_dir).rglob("*"):  # the value is in no file that goes into the bundle
        if f.is_file():
            assert secret not in f.read_text(errors="replace"), f.name


# --------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("change", "code", "reason"),
    [
        ({"version": "0.6.0"}, RpcErrorCode.UNSUPPORTED, "version-unavailable"),
        ({"evidence": EvidenceKind.ORACLE}, RpcErrorCode.UNSUPPORTED, "kind-unsupported"),
        ({"model": None}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"mode": "batch"}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"model_failure": "retry"}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"overrides": ["policy_api_key=sk-test-FAKE"]}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"overrides": ["no-equals-sign"]}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"pass_threshold": "high"}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"options": {"model_url": None}}, RpcErrorCode.INVALID_PARAMS, None),
        ({"agent": "react_agent"}, RpcErrorCode.UNSUPPORTED, "agent-mismatch"),
        ({"pin": {"resources_server": "unknown_rs"}}, RpcErrorCode.UNSUPPORTED, "unknown-resources-server"),
        ({"pin": None}, RpcErrorCode.UNSUPPORTED, "not-a-nemogym-task"),
        ({"rows": 2}, RpcErrorCode.UNSUPPORTED, "not-a-nemogym-task"),
        ({"ports": 2}, RpcErrorCode.UNSUPPORTED, "ports"),
    ],
)
def test_prepare_refuses_what_it_cannot_run(
    tmp_path, gym_venv, task_dir, make_trial, make_params, change, code, reason
):
    options: dict[str, Any] = {"model_url": MODEL_URL, **change.get("options", {})}
    trial = make_trial(
        kind="nemogym",
        version=change.get("version", GYM_VERSION),
        agent=change.get("agent"),
        evidence=change.get("evidence", EvidenceKind.AGENT),
        model=change.get("model", "model-a"),
        options={k: v for k, v in options.items() if v is not None},
    )
    if "pin" in change:
        pin = task_dir / "tests" / "nemogym.json"
        pin.write_text(json.dumps(change["pin"])) if change["pin"] else pin.unlink()
    if "rows" in change:
        row = (task_dir / "environment" / "row.jsonl").read_text()
        (task_dir / "environment" / "row.jsonl").write_text(row * change["rows"])
    lo = _free_block()[0]
    ports = (lo, lo + change["ports"] - 1) if "ports" in change else None
    adapter = _adapter(tmp_path, gym_venv, ports)
    with pytest.raises(AdapterError) as err:
        adapter.prepare(make_params(trial))
    adapter.close()
    assert err.value.code == code
    if reason:
        assert err.value.data["reason"] == reason


def test_a_port_block_serves_one_trial_at_a_time(tmp_path, gym_venv, make_trial, make_params):
    ports = _free_block()
    first = _adapter(tmp_path, gym_venv, ports)
    first.prepare(make_params(_trial(make_trial)))
    second = _adapter(tmp_path, gym_venv, ports)
    with pytest.raises(AdapterError) as err:
        second.prepare(make_params(_trial(make_trial)))
    assert err.value.code == RpcErrorCode.PREPARE_FAILED
    first.close()
    second.close()
    third = _adapter(tmp_path, gym_venv, ports)
    assert third.prepare(make_params(_trial(make_trial))).ready
    third.close()


# ------------------------------------------------------------------------------- shared mode


class _Stack:
    """A long-lived Gym stack: head (``/readyz``, ``/global_config_dict_yaml``) and env server
    (``/run``) on one port."""

    def __init__(self, model: str = "model-a", run_status: int = 200, ready: int = 200) -> None:
        stack = self
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _send(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/readyz":
                    self._send(ready, b"ok")
                elif self.path == "/global_config_dict_yaml":
                    self._send(200, json.dumps(yaml.safe_dump(stack.config())).encode())
                else:
                    self._send(404, b"")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stack.requests.append(body)
                if run_status != 200:
                    self._send(run_status, b'{"detail": "the agent server raised"}')
                    return
                self._send(200, json.dumps({"reward": 1.0, "response": {"output": []}}).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.model = model
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def config(self) -> dict:
        p = self.port
        return {
            "policy_model_name": self.model,
            **MCQA_CONFIG,
            "mcqa_env": {
                "environment_servers": {
                    "simple_env": {
                        "host": "127.0.0.1",
                        "port": p,
                        "agent_server": {"name": "mcqa_simple_agent"},
                    }
                }
            },
            "policy_model": {
                "responses_api_models": {"openai_model": {"port": p, "openai_base_url": MODEL_URL}}
            },
        }

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _shared_trial(make_trial, head: str, **options: Any):
    return make_trial(
        kind="nemogym", version=GYM_VERSION, options={"mode": "shared", "shared_head": head, **options}
    )


def test_shared_mode_posts_the_row_to_the_stack(tmp_path, gym_venv, make_trial, make_params):
    stack = _Stack()
    try:
        params = make_params(_shared_trial(make_trial, f"127.0.0.1:{stack.port}"))
        _, prep, _, collected, cls = _session(_adapter(tmp_path, gym_venv), params)
    finally:
        stack.close()
    assert f"shared head 127.0.0.1:{stack.port}" in prep.notes
    assert (collected.outcome.reward, cls.kind) == (1.0, ClassKind.OK)
    assert stack.requests[0]["agent_ref"] == {"name": "mcqa_simple_agent"}
    assert stack.requests[0]["responses_create_params"]["input"][0]["content"].startswith("Which answer")


def test_shared_mode_failed_run_is_retryable_infra(tmp_path, gym_venv, make_trial, make_params):
    stack = _Stack(run_status=500)
    try:
        params = make_params(_shared_trial(make_trial, f"127.0.0.1:{stack.port}"))
        _, _, run, collected, cls = _session(_adapter(tmp_path, gym_venv), params)
    finally:
        stack.close()
    assert run.exit_code == 1 and collected.outcome.reward is None
    assert cls.kind is ClassKind.INFRA and cls.retryable
    assert collected.outcome.metrics["nemogym.failure_http_status"] == 500


@pytest.mark.parametrize(
    ("setup", "code", "reason"),
    [
        ("down", RpcErrorCode.PREPARE_FAILED, None),
        ("not_ready", RpcErrorCode.PREPARE_FAILED, None),
        ("other_model", RpcErrorCode.UNSUPPORTED, "shared-model-mismatch"),
        ("remote_head", RpcErrorCode.INVALID_PARAMS, None),
    ],
)
def test_shared_mode_prepare_checks_the_stack(
    tmp_path, gym_venv, make_trial, make_params, setup, code, reason
):
    stack = _Stack(
        model="other-model" if setup == "other_model" else "model-a",
        ready=503 if setup == "not_ready" else 200,
    )
    head = f"127.0.0.1:{stack.port}"
    if setup == "down":
        stack.close()
    elif setup == "remote_head":
        head = f"10.0.0.5:{stack.port}"
    adapter = _adapter(tmp_path, gym_venv)
    try:
        with pytest.raises(AdapterError) as err:
            adapter.prepare(make_params(_shared_trial(make_trial, head)))
    finally:
        adapter.close()
        if setup != "down":
            stack.close()
    assert err.value.code == code
    if reason:
        assert err.value.data["reason"] == reason


# ---------------------------------------------------------------------------- as a worker sees it


def test_factory_starts_it_as_an_rpc_program(tmp_path, make_trial):
    factory = DefaultAdapterFactory(tmp_path / "adapters")
    adapter = factory.create(
        make_trial(kind="nemogym", version=GYM_VERSION), work_dir=tmp_path / "w", log_dir=tmp_path / "logs"
    )
    try:
        description = adapter.describe()
    finally:
        adapter.close()
    assert description.name == "nemogym" and "cancel" in description.capabilities
