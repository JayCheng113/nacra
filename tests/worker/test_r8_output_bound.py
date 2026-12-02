"""Round 8 C12: the worker bounds an attempt's output before scrubbing it, and a scrub or a bundle
build stops when the lease is lost, the trial cancelled or the worker stopped."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.process import ContainerReaper
from nacra.core.config import OUTPUT_MAX_BYTES, WorkerConfig
from nacra.core.interfaces import Stopped
from nacra.core.models import ClassKind
from nacra.store.builder import SeekableBundleBuilder
from nacra.store.scrub import CanaryScrubber
from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

PY = sys.executable


def _program(body: str) -> list[str]:
    return [
        PY,
        "-c",
        "import os, pathlib\nout = pathlib.Path(os.environ['NACRA_OUTPUT_DIR'])\n"
        "(out / 'result.json').write_text('{\"passed\": true, \"reward\": 1.0}')\n" + body,
    ]


SPARSE = _program(
    "with open(out / 'huge.bin', 'wb') as f:\n"
    "    try:\n        f.truncate(1 << 40)\n    except OSError:\n        f.truncate(1 << 36)\n"
)
SMALL = _program("(out / 'log.txt').write_text('hello\\n' * 1000)\n")


class _ScanSpy:
    """Wraps a scrubber: counts scans; ``block`` makes a scan wait for ``should_stop``."""

    def __init__(self, inner, block: bool = False) -> None:
        self.inner = inner
        self.block = block
        self.scans = 0
        self.started = threading.Event()

    def scan(self, root, canaries, *, exclude=(), should_stop=None, sizes=None):
        self.scans += 1
        if self.block:
            self.started.set()
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if should_stop is not None and should_stop():
                    raise Stopped
                time.sleep(0.01)
            raise AssertionError("should_stop never turned true")
        return self.inner.scan(root, canaries, exclude=exclude, should_stop=should_stop, sizes=sizes)

    def redact(self, text, canaries):
        return self.inner.redact(text, canaries)


def _worker(tmp_path, api, scrubber, bundler, worker_environ, **options) -> Worker:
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
            **options,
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


def test_the_default_bound_is_16_gib_and_0_means_none() -> None:
    assert WorkerConfig().output_max_bytes == OUTPUT_MAX_BYTES == 16 << 30
    assert WorkerConfig(output_max_bytes=0).output_max_bytes == 0
    with pytest.raises(ValueError):
        WorkerConfig(output_max_bytes=-1)


def test_a_sparse_terabyte_output_is_released_at_once_without_a_scrub(
    tmp_path, api, builders, scrubber, bundler, worker_environ
):
    """R8-T3: a 1 TiB sparse file (no disk blocks) in the output tied up a slot for hours while the
    scrubber read every byte. A stat walk now finds it over the 16 GiB default first: the attempt is
    released as infra/output-too-large (not retryable), naming the file, and nothing reads it."""
    spy = _ScanSpy(scrubber)
    worker = _worker(tmp_path, api, spy, bundler, worker_environ)
    api.queue.append(builders["assignment"](builders["trial"](command=SPARSE)))
    started = time.monotonic()
    report = worker.run_once()
    assert time.monotonic() - started < 30
    assert report.status == "released"
    cls = report.classification
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "output-too-large", False)
    assert spy.scans == 0 and "commit_trial" not in api.names()
    detail = api.last("release_trial")["detail"]
    assert "worker.output_max_bytes" in detail and "output/huge.bin" in detail


def test_a_bound_of_0_turns_the_check_off(tmp_path, api, builders, scrubber, bundler, worker_environ):
    worker = _worker(tmp_path, api, scrubber, bundler, worker_environ, output_max_bytes=0)
    api.queue.append(builders["assignment"](builders["trial"](command=SMALL)))
    assert worker.run_once().status == "committed"
    small = _worker(tmp_path / "b", api, scrubber, bundler, worker_environ, output_max_bytes=1000)
    api.queue.append(builders["assignment"](builders["trial"](command=SMALL)))
    assert small.run_once().classification.reason == "output-too-large"


@pytest.mark.parametrize("how", ["lease-lost", "second-signal"])
def test_a_scrub_in_progress_ends_with_the_lease_or_the_worker(
    how, tmp_path, api, builders, scrubber, bundler, worker_environ
):
    """The scrub is asked to stop when the lease is lost (or the trial cancelled) and on the
    worker's second signal: the slot ends instead of reading the output through."""
    spy = _ScanSpy(scrubber, block=True)
    worker = _worker(tmp_path, api, spy, bundler, worker_environ)
    trial = builders["trial"](command=SMALL)
    api.queue.append(builders["assignment"](trial))

    def interrupt() -> None:
        assert spy.started.wait(30)
        if how == "lease-lost":
            worker._active[trial.id].heartbeat.mark_lost("cancelled")
        else:
            worker.stop(drain=True)
            worker.stop(drain=False)

    t = threading.Thread(target=interrupt)
    t.start()
    report = worker.run_once()
    t.join()
    assert "commit_trial" not in api.names()
    if how == "lease-lost":
        assert report.status == "lost"
    else:
        assert report.status == "released" and report.classification.reason == "worker-shutdown"


def test_the_scrubber_stops_within_one_chunk(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    root.mkdir()
    (root / "a.bin").write_bytes(os.urandom(64 << 10))
    (root / "b.bin").write_bytes(os.urandom(64 << 10))
    asked = []

    def should_stop() -> bool:
        asked.append(1)
        return len(asked) >= 5

    with pytest.raises(Stopped):
        CanaryScrubber(chunk_size=4096).scan(root, [], should_stop=should_stop)
    assert len(asked) == 5  # it stopped at the first true answer
    assert CanaryScrubber(chunk_size=4096).scan(root, [], should_stop=lambda: False).clean


def test_the_bundle_builder_stops(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    (root / "output").mkdir(parents=True)
    (root / "result.json").write_text('{"status": "completed", "reward": 1.0, "passed": true}')
    (root / "output" / "big.bin").write_bytes(os.urandom(4 << 20))  # a CAS member, hashed in chunks
    asked = []

    def should_stop() -> bool:
        asked.append(1)
        return len(asked) >= 3

    from datetime import UTC, datetime

    with pytest.raises(Stopped):
        SeekableBundleBuilder().build(
            "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
            root,
            tmp_path / "out",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            should_stop=should_stop,
        )
    assert len(asked) == 3


# --------------------------------------- a release bundle keeps the same bounds (round 8 review, I3)

# an RPC adapter whose run writes to the output dir and then reports a cancelled run; argv[1] says
# whether the run also writes a sparse terabyte
CANCELLED_RUN = """\
import json, os, pathlib, sys
huge = sys.argv[1] == "huge"
out = None
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method, result = msg["method"], None
    if method == "describe":
        result = {"protocol": "nacra-adapter/1", "name": "raw", "version": "1",
                  "credential_paths": ["output/token.txt"]}
    elif method == "prepare":
        out = pathlib.Path(msg["params"]["output_dir"])
        result = {}
    elif method == "run":
        out.mkdir(parents=True, exist_ok=True)
        (out / "token.txt").write_text("derived-secret-the-canaries-do-not-know")
        (out / "log.txt").write_text("hello")
        if huge:
            with open(out / "huge.bin", "wb") as f:
                try:
                    f.truncate(1 << 40)
                except OSError:
                    f.truncate(1 << 36)
        print("run cancelled", file=sys.stderr, flush=True)
        result = {"exit_code": None, "duration_s": 0.1, "cancelled": True}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\\n")
    sys.stdout.flush()
    if method == "shutdown":
        break
"""


class _BuildSpy:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[dict] = []

    def build(self, trial, src_dir, out_dir, **kw):
        self.calls.append(kw)
        return self.inner.build(trial, src_dir, out_dir, **kw)


class _ScanArgs(_ScanSpy):
    def __init__(self, inner) -> None:
        super().__init__(inner)
        self.calls: list[dict] = []

    def scan(self, root, canaries, *, exclude=(), should_stop=None, sizes=None):
        self.calls.append({"exclude": list(exclude), "should_stop": should_stop})
        return super().scan(root, canaries, exclude=exclude, should_stop=should_stop, sizes=sizes)


def _cancelled_worker(tmp_path, api, scan, build, worker_environ, huge: bool, **options) -> Worker:
    from nacra.core.api import FEATURES, Features

    api.features = lambda: Features(features=list(FEATURES))
    worker = _worker(tmp_path, api, scan, build, worker_environ, **options)
    worker.adapters.programs["raw"] = [PY, "-c", CANCELLED_RUN, "huge" if huge else "small"]
    return worker


def test_a_release_bundle_leaves_out_credential_paths_and_can_be_stopped(
    tmp_path, api, builders, scrubber, bundler, worker_environ
):
    """The release bundle of a run the adapter reported cancelled was scrubbed and built with no
    ``exclude``, so the files the adapter declared as ``credential_paths`` were uploaded, and with
    no ``should_stop``, so a lost lease could not end it. It now gets both, as a commit does."""
    scan, build = _ScanArgs(scrubber), _BuildSpy(bundler)
    worker = _cancelled_worker(tmp_path, api, scan, build, worker_environ, huge=False)
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    report = worker.run_once()
    assert report.status == "released" and report.classification.reason == "cancelled"
    assert "bundle" in api.last("release_trial")
    assert [c["exclude"] for c in scan.calls] == [["output/token.txt"]]
    assert [c["exclude"] for c in build.calls] == [["output/token.txt"]]
    assert callable(scan.calls[0]["should_stop"]) and callable(build.calls[0]["should_stop"])


def test_a_release_bundle_of_an_output_over_the_bound_is_not_built(
    tmp_path, api, builders, scrubber, bundler, worker_environ
):
    """A run that wrote a sparse terabyte and then reported itself cancelled made the worker scrub,
    build and upload all of it for the release bundle. Over ``output_max_bytes`` the attempt is now
    released without a bundle, and nothing reads the output."""
    scan, build = _ScanArgs(scrubber), _BuildSpy(bundler)
    worker = _cancelled_worker(tmp_path, api, scan, build, worker_environ, huge=True)
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    started = time.monotonic()
    report = worker.run_once()
    assert time.monotonic() - started < 30
    assert report.status == "released" and report.classification.reason == "cancelled"
    assert "bundle" not in api.last("release_trial")
    assert scan.calls == [] and build.calls == []
