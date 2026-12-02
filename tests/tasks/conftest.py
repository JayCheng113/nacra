"""Fixtures for the task store tests: a store in a temp home, Harbor-layout task dirs, a git helper."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.clock import FakeClock
from nacra.core.models import (
    EvidenceKind,
    HarnessSpec,
    Principal,
    TaskVersion,
    Trial,
    TrialSpec,
    TrialState,
    Verdict,
)
from nacra.tasks import GitTaskStore
from nacra.tasks.git import git_env

FileSpec = str | bytes | tuple[str | bytes, int]
"""File content, or (content, mode). A ``symlink:`` prefixed string makes a symlink."""

BASE_TASK: dict[str, FileSpec] = {
    "instruction.md": "Make the tests pass.\n",
    "task.toml": '[metadata]\ndifficulty = "easy"\ncategory = "demo"\ntags = ["x", "y"]\n',
    "environment/Dockerfile": "FROM scratch\n",
    "tests/test.sh": ("#!/bin/sh\nline1\nline2\nline3\nexit 0\n", 0o755),
    "solution/solve.sh": ("#!/bin/sh\necho solved\n", 0o755),
}


def write_files(root: Path, files: Mapping[str, FileSpec | None]) -> Path:
    """Write (or with ``None`` delete) files under ``root``. Deleting the last file of a directory
    removes the directory too (the task store refuses empty directories)."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, spec in files.items():
        path = root / rel
        if spec is None:
            if path.is_symlink() or path.is_file():
                path.unlink()
            parent = path.parent
            while parent != root and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or path.exists():
            path.unlink()
        mode = None
        if isinstance(spec, tuple):
            spec, mode = spec
        if isinstance(spec, str) and spec.startswith("symlink:"):
            os.symlink(spec.removeprefix("symlink:"), path)
            continue
        path.write_bytes(spec.encode() if isinstance(spec, str) else spec)
        path.chmod(mode if mode is not None else 0o644)
    return root


@pytest.fixture
def make_task(tmp_path: Path) -> Callable[..., Path]:
    """``make_task(name, **changes)`` writes a Harbor-layout task dir under ``tmp_path/src``."""

    def _make(
        name: str = "t1", files: Mapping[str, FileSpec | None] | None = None, base: bool = True
    ) -> Path:
        root = tmp_path / "src" / name
        content: dict[str, FileSpec | None] = dict(BASE_TASK) if base else {}
        content.update(files or {})
        return write_files(root, content)

    return _make


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def store(home: Path, clock: FakeClock) -> GitTaskStore:
    s = GitTaskStore(home / "tasks.git", clock=clock, reflink=None)
    s.init()
    return s


def run_git(cwd: Path, *args: str, when: int | None = None, input: bytes | None = None) -> str:
    """git in a test repository, with fake identities and a fixed date."""
    stamp = f"@{when if when is not None else 1_700_000_000} +0000"
    env = git_env(
        {
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "author@example.invalid",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "author@example.invalid",
            "GIT_AUTHOR_DATE": stamp,
            "GIT_COMMITTER_DATE": stamp,
        }
    )
    proc = subprocess.run(["git", *args], cwd=cwd, env=env, input=input, capture_output=True, check=True)
    return proc.stdout.decode().strip()


@pytest.fixture
def git() -> Callable[..., str]:
    return run_git


@pytest.fixture
def sgit(store: GitTaskStore) -> Callable[..., str]:
    """git against the store's bare repository."""

    def _run(*args: str, input: bytes | None = None) -> str:
        return run_git(store.repo, f"--git-dir={store.repo}", *args, input=input)

    return _run


@pytest.fixture
def write() -> Callable[..., Path]:
    return write_files


@pytest.fixture
def trial() -> Callable[..., Trial]:
    return make_trial


def make_trial(
    version: TaskVersion,
    *,
    kind: EvidenceKind = EvidenceKind.AGENT,
    verdict: Verdict = Verdict.GENUINE_PASS,
    state: TrialState = TrialState.COMMITTED,
    index: int = 0,
) -> Trial:
    """A trial whose evidence was produced against ``version``."""
    spec = TrialSpec(
        arm="arm-a",
        task=version.task,
        task_version=version.id,
        dep_key=version.dep_key(kind),
        kind=kind,
        index=index,
        harness=HarnessSpec(kind="command", command=["true"]),
        model="model-a",
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return Trial(
        id=f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B{index:02d}",
        spec=spec,
        key=spec.key(),
        launched_by=Principal(user="alice", role="controller"),
        state=state,
        verdict=verdict,
        reward=1.0 if verdict is Verdict.GENUINE_PASS else (0.0 if verdict is Verdict.GENUINE_FAIL else None),
        created_at=now,
        updated_at=now,
    )
