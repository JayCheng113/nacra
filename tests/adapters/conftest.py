"""Fixtures for the adapter tests: trial builders, prepare params and the fake programs.

The fake ``harbor`` and ``uv`` are small Python scripts behind ``/bin/sh`` wrappers; real Harbor,
uv installs and Docker are never used here.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nacra.core.adapter_rpc import MaterializedCredential, PrepareParams
from nacra.core.ids import digest_json, new_id
from nacra.core.models import EvidenceKind, HarnessSpec, Principal, Role, Trial, TrialSpec

HERE = Path(__file__).resolve().parent
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _make_trial(
    *,
    kind: str = "command",
    command: list[str] | None = None,
    version: str | None = None,
    agent: str | None = None,
    agent_version: str | None = None,
    options: dict[str, Any] | None = None,
    transforms: list[str] | None = None,
    evidence: EvidenceKind = EvidenceKind.AGENT,
    model: str | None = "model-a",
    env: dict[str, str] | None = None,
    timeout_s: int = 60,
    attempt: int = 1,
    user: str = "alice",
) -> Trial:
    harness = HarnessSpec(
        kind=kind,
        command=command,
        version=version,
        agent=agent,
        agent_version=agent_version,
        options=options or {},
        transforms=transforms or [],
    )
    spec = TrialSpec(
        campaign="example",
        arm="arm-a",
        task="toy",
        task_version="a" * 40,
        dep_key=digest_json({"toy": 1}),
        kind=evidence,
        harness=harness,
        model=model,
        env=env or {},
        timeout_s=timeout_s,
    )
    return Trial(
        id=new_id("tr"),
        spec=spec,
        key=spec.key(),
        launched_by=Principal(user=user, role=Role.CONTROLLER),
        attempt=attempt,
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.fixture
def make_trial() -> Callable[..., Trial]:
    return _make_trial


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    """A Harbor-layout toy task."""
    d = tmp_path / "task"
    (d / "tests").mkdir(parents=True)
    (d / "solution").mkdir()
    (d / "environment").mkdir()
    (d / "instruction.md").write_text("Write hello to /tmp/out.\n")
    (d / "task.toml").write_text(
        'version = "1.0"\n\n[metadata]\ndifficulty = "easy"\n\n[verifier]\ntimeout_sec = 120.0\n\n'
        '[agent]\ntimeout_sec = 300.0\n\n[environment]\ndocker_image = "example/toy:1"\n'
    )
    (d / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    (d / "solution" / "solve.sh").write_text("#!/bin/sh\necho hello\n")
    (d / "environment" / "Dockerfile").write_text("FROM scratch\n")
    return d


@pytest.fixture
def make_params(tmp_path: Path, task_dir: Path) -> Callable[..., PrepareParams]:
    def make(trial: Trial, credentials: list[MaterializedCredential] | None = None, env: dict | None = None):
        work = tmp_path / "scratch"
        out = tmp_path / "spool" / "output"
        work.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        return PrepareParams(
            trial_id=trial.id,
            attempt=trial.attempt,
            spec=trial.spec,
            task_dir=str(task_dir),
            work_dir=str(work),
            output_dir=str(out),
            credentials=credentials or [],
            env=env or dict(trial.spec.env),
            labels={"nacra.trial": trial.id},
        )

    return make


def _wrapper(path: Path, script: Path, env: dict[str, str] | None = None) -> Path:
    exports = "".join(f"{k}={v} " for k, v in (env or {}).items())
    path.write_text(f'#!/bin/sh\n{exports}exec "{sys.executable}" "{script}" "$@"\n')
    path.chmod(0o755)
    return path


@pytest.fixture
def fake_harbor(tmp_path: Path) -> Path:
    """An executable that behaves like ``harbor`` 0.27.0."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    return _wrapper(bindir / "harbor", HERE / "fake_harbor.py", {"FAKE_HARBOR_VERSION": "0.27.0"})


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """``(uv executable, call log)``."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "uv-calls.jsonl"
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    return _wrapper(bindir / "uv", HERE / "fake_uv.py"), log


@pytest.fixture
def toy_adapter_argv() -> list[str]:
    return [sys.executable, str(HERE / "toy_adapter.py")]


@pytest.fixture
def base_env() -> dict[str, str]:
    """A minimal child environment (no secrets of the test runner leak into children)."""
    import os

    return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR", "FAKE_UV_LOG")}
