"""Helpers of the end-to-end tests: a toy task in a git repo, configs and a running ``nacrad``.

Everything runs on loopback with the real modules (git task store, fs blob store, Parquet catalog, CEL
policies, the worker with the ``command`` adapter). Credentials are obviously fake values.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

from nacra.control.client import HttpControlClient
from nacra.control.daemon import Daemon
from nacra.core.config import NacraConfig, ensure_home, load_config

TASK = "toy"
FAKE_KEY = "sk-test-FAKE-e2e-canary-0123456789abcdef"  # an obviously fake credential value

AGENT = textwrap.dedent(
    """\
    # The toy "agent": answers, writes a tiny trajectory and its result.json.
    import json
    import os
    import pathlib

    out = pathlib.Path(os.environ["NACRA_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    trial, attempt = os.environ["NACRA_TRIAL_ID"], os.environ["NACRA_ATTEMPT"]
    (out / "answer.txt").write_text(f"hello from {trial} attempt {attempt}\\n")
    (out / "trajectory.json").write_text(json.dumps({"steps": [{"role": "agent", "text": "hello"}]}))
    if os.environ.get("E2E_MODE") == "leak":
        # A careless agent that logs the credential it was given.
        (out / "debug.log").write_text("api key: " + os.environ.get("E2E_API_KEY", "") + "\\n")
    result = {
        "status": "completed",
        "reward": 1.0,
        "passed": True,
        "metrics": {"token_visible": "NACRA_TOKEN" in os.environ},
    }
    (out / "result.json").write_text(json.dumps(result))
    """
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    out = subprocess.run(
        ["git", "-c", "user.name=e2e", "-c", "user.email=e2e@example.invalid", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def toy_task_files(task: Path) -> Path:
    """Write the toy task (``task.toml``, ``instruction.md``, ``agent.py``, ``tests/``) to ``task``."""
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n\n[metadata]\nsuite = "toy"\ndifficulty = "easy"\n')
    (task / "instruction.md").write_text("Say hello.\n")
    (task / "agent.py").write_text(AGENT)
    (task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    (task / "tests" / "test.sh").chmod(0o755)
    return task


@dataclass
class ToyRepo:
    root: Path

    @property
    def task_dir(self) -> Path:
        return self.root / "tasks" / TASK

    def tree_id(self) -> str:
        """The git tree id of the task directory at HEAD: Nacra's TaskVersion id for it."""
        return git(self.root, "rev-parse", f"HEAD:tasks/{TASK}")


def make_config(home: Path, **worker: object) -> NacraConfig:
    """A config on a free port; the worker may start this interpreter (``worker.command_allow``)."""
    cfg = load_config(home, env={})
    worker = {"command_allow": [sys.executable], **worker}
    cfg = cfg.model_copy(
        update={
            "server": cfg.server.model_copy(update={"port": free_port()}),
            "worker": cfg.worker.model_copy(update=worker),
            "log_level": "WARNING",
        }
    )
    ensure_home(cfg)
    return cfg


@dataclass
class Running:
    daemon: Daemon
    owner_token: str

    @property
    def url(self) -> str:
        return self.daemon.url

    def client(self, token: str | None = None, **headers: str) -> HttpControlClient:
        return HttpControlClient(self.url, token or self.owner_token, **headers)


PYTHON = sys.executable
