"""Fixtures of the end-to-end tests (helpers live in ``e2e_support``)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from e2e_support import TASK, Running, ToyRepo, git, make_config, toy_task_files

from nacra.control.daemon import Daemon
from nacra.core.config import NacraConfig

_ENV = ("NACRA_HOME", "NACRA_URL", "NACRA_TOKEN", "NACRA_HOST", "NACRA_PORT", "NACRA_WORK_DIR")


@pytest.fixture
def toy_repo(tmp_path: Path) -> ToyRepo:
    """A git repository holding one toy task at ``tasks/toy/``."""
    root = tmp_path / "toy-suite"
    toy_task_files(root / "tasks" / TASK)
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "toy task")
    return ToyRepo(root)


@pytest.fixture
def e2e_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NacraConfig:
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)
    return make_config(
        tmp_path / "home",
        name="e2e-host",
        work_dir=tmp_path / "worker",  # outside the home: a quarantined spool stays on the worker
        poll_timeout_s=1.0,
        labels={"pool": "e2e"},
    )


@pytest.fixture
def nacrad(e2e_config: NacraConfig) -> Iterator[Running]:
    """nacrad with every real module wired (``components=None``), MCP at ``/mcp``, owner ``alice``."""
    daemon = Daemon(e2e_config, sweep_interval_s=0.2)
    token = daemon.plane.bootstrap("alice", "Alice").token
    assert token is not None
    daemon.start_background()
    running = Running(daemon, token)
    try:
        yield running
    finally:
        running.daemon.shutdown()
