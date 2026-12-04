"""Shared fixtures (scaffold-owned). Module owners put their own fixtures in tests/<module>/conftest.py.

Do not add ``__init__.py`` files under tests/: with ``--import-mode=importlib`` they are not needed,
and a ``tests/mcp`` package could shadow the MCP SDK under other import modes.
"""

from __future__ import annotations

import os

# Typer forces a color terminal when GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is set, and the help
# tests then see ANSI codes and boxes. It reads this at import, so set it before anything imports typer.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig, ensure_home, load_config
from nacra.core.models import Principal, Role

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def nacra_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty Nacra home in a temp dir, exported as ``NACRA_HOME``."""
    home = tmp_path / "nacra-home"
    monkeypatch.setenv("NACRA_HOME", str(home))
    for var in ("NACRA_URL", "NACRA_TOKEN", "NACRA_HOST", "NACRA_PORT", "NACRA_WORK_DIR"):
        monkeypatch.delenv(var, raising=False)
    return home


@pytest.fixture
def config(nacra_home: Path) -> NacraConfig:
    cfg = load_config(nacra_home, env={})
    ensure_home(cfg)
    return cfg


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 1, 1, tzinfo=UTC))


@pytest.fixture
def alice() -> Principal:
    """A human user acting directly."""
    return Principal(user="alice", role=Role.OWNER)


@pytest.fixture
def alice_agent() -> Principal:
    """An agent acting for alice through a sub-token."""
    return Principal(
        user="alice",
        role=Role.CONTROLLER,
        agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        harness="claude-code",
        token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D",
    )


@pytest.fixture
def bob() -> Principal:
    return Principal(user="bob", role=Role.AUDITOR)


@pytest.fixture
def small_frames(monkeypatch: pytest.MonkeyPatch) -> int:
    """Lower :data:`~nacra.store.seekable.MIN_FRAME_SIZE` (64 KiB) to 512 bytes for this test, so a
    bundle of a few small fixture files has many frames (the multi-frame layout and the frame cache
    are exercised without megabytes of fixture data). Returns the lowered bound."""
    import nacra.store.builder as builder_mod
    import nacra.store.reader as reader_mod

    monkeypatch.setattr(builder_mod, "MIN_FRAME_SIZE", 512)
    monkeypatch.setattr(reader_mod, "MIN_FRAME_SIZE", 512)
    return 512
