"""An adapter result the core cannot carry (a NaN reward) is classified once, never retried."""

from __future__ import annotations

import subprocess
import sys

import pytest

from nacra.adapters.command import CommandAdapter
from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.process import ContainerReaper
from nacra.core.models import ClassKind, Outcome, OutcomeStatus
from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

PY = sys.executable
NAN_PROGRAM = [
    PY,
    "-c",
    "import os, pathlib; pathlib.Path(os.environ['NACRA_OUTPUT_DIR'], 'result.json')"
    '.write_text(\'{"passed": true, "reward": NaN}\')',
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


def test_a_nan_reward_is_committed_once_as_invalid_outcome(api, builders, worker):
    api.queue.append(builders["assignment"](builders["trial"](command=NAN_PROGRAM)))
    assert worker.run_once().status == "committed"
    assert api.names().count("commit_trial") == 1 and "release_trial" not in api.names()
    commit = api.last("commit_trial")
    cls = commit["classification"]
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "invalid-outcome", False)
    assert commit["outcome"].reward is None


def test_an_adapter_that_builds_an_invalid_outcome_is_not_retried(api, builders, worker, monkeypatch):
    def collect(self, params):
        Outcome(status=OutcomeStatus.COMPLETED, reward=float("inf"))  # raises a ValidationError

    monkeypatch.setattr(CommandAdapter, "collect", collect)
    api.queue.append(builders["assignment"](builders["trial"](command=NAN_PROGRAM)))
    assert worker.run_once().status == "committed"
    cls = api.last("commit_trial")["classification"]
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "invalid-outcome", False)
    assert api.last("commit_trial")["outcome"].status is OutcomeStatus.ERROR


def test_an_in_process_invalid_outcome_names_the_field(api, builders, worker, monkeypatch):
    """R8-T7: the in-process adapter's ValidationError was reported as '1 validation error(s)';
    the outcome error now names the field and the problem, as for an RPC adapter's result."""

    def collect(self, params):
        Outcome(status=OutcomeStatus.COMPLETED, reward=float("inf"))  # raises a ValidationError

    monkeypatch.setattr(CommandAdapter, "collect", collect)
    api.queue.append(builders["assignment"](builders["trial"](command=NAN_PROGRAM)))
    assert worker.run_once().status == "committed"
    error = api.last("commit_trial")["outcome"].error or ""
    assert "invalid collect result: reward: Input should be a finite number" in error, error
    assert "validation error(s)" not in error
