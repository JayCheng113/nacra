"""Fixtures for the store tests: blob stores (fs, memory, a local S3 mock), trial dirs and trials."""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.config import StoreTier
from nacra.core.ids import new_id
from nacra.core.models import (
    Classification,
    ClassKind,
    HarnessSpec,
    Outcome,
    OutcomeStatus,
    Principal,
    Role,
    Trial,
    TrialSpec,
    TrialState,
    Verdict,
)
from nacra.store.blobstore import OpenDalBlobStore, open_tier

T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
FAKE_KEY_ID = "test-key-id-FAKE"
FAKE_SECRET = "test-secret-FAKE-not-a-real-key"


@pytest.fixture
def t0() -> datetime:
    """A fixed creation time for bundles and trials."""
    return T0


# --------------------------------------------------------------------------------------- stores


@pytest.fixture
def fs_store(tmp_path: Path) -> OpenDalBlobStore:
    return OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "store")})


@pytest.fixture
def mem_store() -> OpenDalBlobStore:
    return OpenDalBlobStore("mem", "memory", {})


@pytest.fixture(scope="session")
def s3_endpoint() -> Iterator[str]:
    """A local S3 mock in a subprocess (loopback only; no real credentials anywhere)."""
    script = Path(__file__).with_name("s3_mock_server.py")
    proc = subprocess.Popen(
        [sys.executable, "-I", str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line.startswith("PORT "), line
        yield f"http://127.0.0.1:{int(line.split()[1])}"
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _s3_tier(endpoint: str, root: str) -> StoreTier:
    return StoreTier(
        name="bucket",
        scheme="s3",
        role="hot",
        options={
            "bucket": "rollouts",
            "region": "us-east-1",
            "endpoint": endpoint,
            "root": root,
            "access_key_id_env": "NACRA_TEST_S3_KEY_ID",
            "secret_access_key_env": "NACRA_TEST_S3_SECRET",
            "disable_config_load": "true",  # never read ~/.aws in tests
            "disable_ec2_metadata": "true",  # never call an instance metadata endpoint
        },
    )


S3_ENV = {"NACRA_TEST_S3_KEY_ID": FAKE_KEY_ID, "NACRA_TEST_S3_SECRET": FAKE_SECRET}


@pytest.fixture
def s3_env() -> dict[str, str]:
    """The (fake) environment the S3 tier resolves its ``*_env`` options from."""
    return dict(S3_ENV)


@pytest.fixture
def make_s3_tier(s3_endpoint: str) -> Callable[[str], StoreTier]:
    return lambda root: _s3_tier(s3_endpoint, root)


@pytest.fixture
def s3_store(s3_endpoint: str) -> OpenDalBlobStore:
    return open_tier(_s3_tier(s3_endpoint, f"/t-{uuid.uuid4().hex}"), env=S3_ENV)


@pytest.fixture(params=["fs", "memory", "s3"])
def any_store(request: pytest.FixtureRequest) -> OpenDalBlobStore:
    name = {"fs": "fs_store", "memory": "mem_store", "s3": "s3_store"}[request.param]
    return request.getfixturevalue(name)


# ------------------------------------------------------------------------------------ trial dirs

MakeTrialDir = Callable[..., Path]


@pytest.fixture
def make_trial_dir(tmp_path: Path) -> MakeTrialDir:
    """Build a worker trial directory in the ``nacra-bundle/1`` layout."""

    def make(
        name: str = "spool",
        *,
        outcome: dict | None = None,
        files: dict[str, bytes] | None = None,
        big: int = 0,
    ) -> Path:
        root = tmp_path / name / "tr_dir"
        root.mkdir(parents=True)
        (root / "trial.json").write_text(json.dumps({"id": "tr_x", "attempt": 1}))
        (root / "facts.json").write_text(json.dumps({"cpu": 4}))
        (root / "result.json").write_text(
            json.dumps(outcome or {"status": "completed", "reward": 1.0, "passed": True})
        )
        (root / "classification.json").write_text(json.dumps({"kind": "ok"}))
        (root / "adapter").mkdir()
        (root / "adapter" / "stderr.txt").write_text("adapter log line\n" * 50)
        out = root / "output"
        out.mkdir()
        (out / "answer.txt").write_text("42\n")
        (out / "empty.txt").write_bytes(b"")
        (out / "nested" / "deeper").mkdir(parents=True)
        (out / "nested" / "deeper" / "notes.md").write_text("# notes\n" + "lorem ipsum " * 400)
        script = out / "run.sh"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o755)
        if big:
            (out / "big.bin").write_bytes(bytes(range(256)) * (big // 256 + 1))
        for rel, data in (files or {}).items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return root

    return make


# ---------------------------------------------------------------------------------------- trials

MakeTrial = Callable[..., Trial]

ALICE = Principal(user="alice", role=Role.CONTROLLER)
ALICE_AGENT = Principal(
    user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", harness="claude-code"
)


@pytest.fixture
def make_trial() -> MakeTrial:
    def make(
        *,
        trial_id: str | None = None,
        arm: str = "model-a",
        task: str = "toy",
        index: int = 0,
        state: TrialState = TrialState.COMMITTED,
        verdict: Verdict = Verdict.GENUINE_PASS,
        reward: float | None = 1.0,
        outcome: Outcome | None = None,
        classification: Classification | None = None,
        launched_by: Principal = ALICE_AGENT,
        updated_at: datetime = T0,
        **extra: object,
    ) -> Trial:
        spec = TrialSpec(
            campaign="demo",
            arm=arm,
            task=task,
            task_version="a" * 40,
            dep_key="blake3:" + "b" * 64,
            index=index,
            harness=HarnessSpec(kind="command", command=["true"]),
            model="model-a",
        )
        return Trial(
            id=trial_id or new_id("tr"),
            spec=spec,
            key=spec.key(),
            launched_by=launched_by,
            state=state,
            verdict=verdict,
            reward=reward if verdict.carries_reward else None,
            outcome=outcome
            or Outcome(status=OutcomeStatus.COMPLETED, reward=1.0, passed=True, duration_s=2.5),
            classification=classification or Classification(kind=ClassKind.OK),
            host="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E",
            created_at=T0,
            updated_at=updated_at,
            **extra,  # type: ignore[arg-type]
        )

    return make
