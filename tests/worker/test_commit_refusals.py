"""A commit the control plane refuses for good is not retried by running the agent again, and the
outcome is bounded by the control plane's own limit (which the assignment carries)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.process import ContainerReaper
from nacra.core.errors import Conflict, InvalidRequest, PolicyDenied
from nacra.core.models import ClassKind
from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

PY = sys.executable


def _program(extra: str = "") -> list[str]:
    return [
        PY,
        "-c",
        "import json, os, pathlib\n"
        "pathlib.Path(os.environ['NACRA_OUTPUT_DIR'], 'result.json').write_text(json.dumps("
        f"{{'status': 'completed', 'passed': True, 'reward': 1.0{extra}}}))\n",
    ]


@pytest.fixture
def worker(tmp_path, api, scrubber, bundler, worker_environ) -> Worker:
    def runner(argv, **_):
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    w = Worker(
        api,
        options=WorkerOptions(
            work_dir=tmp_path / "work",
            name="test-host",
            poll_timeout_s=0.05,
            probe_samples=1,
            retry_window_s=5.0,
        ),
        probe=LocalHostProbe("test-host", runtimes=(), fsync_rounds=2, write_bytes=0),
        broker=LocalCredentialBroker(base_dir=tmp_path / "creds", environ=worker_environ),
        adapters=DefaultAdapterFactory(tmp_path / "adapters", environ=worker_environ, kill_grace_s=2.0),
        scrubber=scrubber,
        bundler=bundler,
        reaper=ContainerReaper(["docker"], runner=runner),
    )
    w.start()
    return w


@pytest.mark.parametrize(
    "refusal",
    [
        InvalidRequest(
            "the outcome is larger than limits.outcome_max_bytes (16384 bytes)",
            field="outcome",
            expected=16384,
        ),
        Conflict("index entry count differs from the ref", current=3),
        PolicyDenied("core.verdict.transition", "propose a verdict instead", "an outcome cannot move it"),
    ],
    ids=["outcome-too-large", "unverifiable-bundle", "verdict-refused"],
)
def test_a_commit_refused_with_a_4xx_ends_the_attempt_for_good(api, builders, worker, monkeypatch, refusal):
    calls: list[str] = []

    def refuse(trial, lease_id, epoch, **kw):  # type: ignore[no-untyped-def]
        calls.append(trial)
        raise refusal

    monkeypatch.setattr(api, "commit_trial", refuse)
    api.queue.append(builders["assignment"](builders["trial"](command=_program())))
    report = worker.run_once()
    assert report.status == "released" and len(calls) == 1  # asked once, not retried
    release = api.last("release_trial")
    cls = release["classification"]
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "commit-refused", False)
    assert release["detail"].startswith(f"commit refused: {refusal.code}")


def test_a_cas_blob_uploaded_again_meanwhile_is_uploaded_and_committed_again(
    api, builders, worker, monkeypatch
):
    original = api.commit_trial
    calls: list[str] = []

    def changed_once(trial, lease_id, epoch, **kw):  # type: ignore[no-untyped-def]
        calls.append(trial)
        if len(calls) == 1:
            raise Conflict("CAS object changed while it was verified", reason="cas_changed", digest="x")
        return original(trial, lease_id, epoch, **kw)

    monkeypatch.setattr(api, "commit_trial", changed_once)
    api.queue.append(builders["assignment"](builders["trial"](command=_program())))
    assert worker.run_once().status == "committed" and len(calls) == 2


def test_the_outcome_is_bounded_by_the_control_planes_limit(api, builders, worker):
    trial = builders["trial"](command=_program(", 'note': 'x' * 40000"))
    assignment = builders["assignment"](trial).model_copy(update={"outcome_max_bytes": 16 * 1024})
    api.queue.append(assignment)
    assert worker.run_once().status == "committed"  # the worker's own limit is 64 KiB
    outcome = api.last("commit_trial")["outcome"]
    assert len(outcome.model_dump_json().encode("utf-8")) <= 16 * 1024
    assert outcome.model_extra["extra_truncated"] is True and outcome.reward == 1.0
