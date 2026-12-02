"""Round 10 worker fixes: describe answers the host facts refuse (C05), unusable loopback port lock
files (C07), release notes for logs not kept (C09), output changed after it was checked (C29) and a
dropped trajectory_format tag (C31)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys

import pytest

from nacra.core.errors import InvalidRequest

PY = sys.executable

# answers each call with a canned result from the JSON file argv[1]
RAW_ADAPTER = """\
import json, sys
answers = json.load(open(sys.argv[1]))
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    reply = {"jsonrpc": "2.0", "id": msg["id"], "result": answers.get(msg["method"])}
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
    if msg["method"] == "shutdown":
        break
"""

BAD = "x​y"  # a zero-width space: host facts refuse it (round 9, C21)

ANSWERS = {
    "describe": {
        "protocol": "nacra-adapter/1",
        "name": "raw",
        "version": "1",
        "harness_versions": ["2.0"],
        "capabilities": ["exact-versions"],
    },
    "prepare": {},
    "run": {"exit_code": 0, "duration_s": 0.1},
    "collect": {"status": "completed", "reward": 1.0, "passed": True},
}


@pytest.fixture
def make_worker(tmp_path, api, scrubber, bundler, worker_environ):
    from nacra.adapters.factory import DefaultAdapterFactory
    from nacra.adapters.process import ContainerReaper
    from nacra.core.api import FEATURES, Features
    from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

    api.features = lambda: Features(features=list(FEATURES))

    def make(program: list[str], **extra):
        def runner(argv, **_):
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        options = WorkerOptions(
            work_dir=tmp_path / "work",
            name="test-host",
            poll_timeout_s=0.05,
            probe_samples=1,
            retry_window_s=1.0,
            keep_spool=False,
            **extra,
        )
        return Worker(
            api,
            options=options,
            probe=LocalHostProbe("test-host", runtimes=(), fsync_rounds=2, write_bytes=0),
            broker=LocalCredentialBroker(base_dir=tmp_path / "creds", environ=worker_environ),
            adapters=DefaultAdapterFactory(
                tmp_path / "adapters", environ=worker_environ, kill_grace_s=2.0, programs={"raw": program}
            ),
            scrubber=scrubber,
            bundler=bundler,
            reaper=ContainerReaper(["docker"], runner=runner),
        )

    return make


def _raw(tmp_path, answers=ANSWERS) -> list[str]:
    canned = tmp_path / "answers.json"
    if not canned.exists():  # its mtime is part of the adapter's identity (described.json)
        canned.write_text(json.dumps(answers))
    return [PY, "-c", RAW_ADAPTER, str(canned)]


# ----------------------------------------------------------------------------------------- C05
def test_a_describe_entry_the_host_facts_refuse_is_dropped_before_it_is_learned(
    api, make_worker, tmp_path, caplog
) -> None:
    """Round 10 (C05): the worker kept, saved and reported a describe entry the host facts refuse,
    so every later facts report and the next registration failed."""
    from nacra.core.adapter_rpc import AdapterDescription
    from nacra.worker.loop import DESCRIBED_FILE

    worker = make_worker(_raw(tmp_path))
    worker.start()
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        worker._learn(
            "raw",
            AdapterDescription(name="raw", version="1", harness_versions=["2.0", BAD], capabilities=[BAD]),
        )
    assert worker._described["raw"] == (["2.0"], [])
    saved = json.loads((tmp_path / "work" / DESCRIBED_FILE).read_text())
    assert saved["raw"]["harness_versions"] == ["2.0"]
    reported = api.last("report_facts")["facts"]
    assert reported.harness_versions == {"raw": ["2.0"]}
    assert reported.reported_problem() is None
    text = caplog.text
    assert "dropping the raw adapter's describe entry" in text and "U+200B" in text
    assert BAD not in text  # quoted with the character escaped
    worker.close()


def test_a_saved_describe_entry_the_host_facts_refuse_is_dropped_at_start(api, make_worker, tmp_path) -> None:
    from nacra.core.adapter_rpc import AdapterDescription
    from nacra.worker.loop import DESCRIBED_FILE

    worker = make_worker(_raw(tmp_path))
    worker.start()
    worker._learn("raw", AdapterDescription(name="raw", version="1", harness_versions=["2.0"]))
    worker.close()
    path = tmp_path / "work" / DESCRIBED_FILE
    data = json.loads(path.read_text())
    data["raw"]["harness_versions"].append(BAD)  # what an earlier build saved
    path.write_text(json.dumps(data))
    again = make_worker(_raw(tmp_path))
    again.start()
    facts = api.last("register_host")["facts"]
    assert facts.harness_versions == {"raw": ["2.0"]}
    assert facts.reported_problem() is None
    again.close()


def test_a_registration_refusing_one_kinds_describe_answer_is_retried_without_it(
    api, make_worker, tmp_path
) -> None:
    """A control plane with a stricter fact check than this worker refuses one kind's describe
    entry: the worker forgets that kind's answer and registers again instead of exiting."""
    from nacra.core.adapter_rpc import AdapterDescription
    from nacra.worker.loop import DESCRIBED_FILE

    worker = make_worker(_raw(tmp_path))
    worker.start()
    worker._learn("raw", AdapterDescription(name="raw", version="1", harness_versions=["2.0"]))
    worker.close()
    real = api.register_host
    refused = []

    def strict(facts, op_id, **kw):
        if facts.harness_versions:
            refused.append(op_id)
            raise InvalidRequest(
                "host fact facts.harness_versions.raw[0] is not allowed here",
                field="facts.harness_versions.raw[0]",
            )
        return real(facts, op_id, **kw)

    api.register_host = strict
    again = make_worker(_raw(tmp_path))
    host = again.start()
    assert host is not None and len(refused) == 1
    assert api.last("register_host")["facts"].harness_versions is None
    assert "raw" not in json.loads((tmp_path / "work" / DESCRIBED_FILE).read_text())
    again.close()


def test_a_registration_refused_for_another_field_still_stops_the_worker(api, make_worker, tmp_path) -> None:
    def strict(facts, op_id, **kw):
        raise InvalidRequest("host fact facts.os is not allowed", field="facts.os")

    api.register_host = strict
    worker = make_worker(_raw(tmp_path))
    with pytest.raises(InvalidRequest):
        worker.register()


# ----------------------------------------------------------------------------------------- C07
def _free_ports(n: int) -> list[int]:
    from nacra.worker.ports import port_free

    for start in range(43000, 60000, 89):
        if all(port_free(p) for p in range(start, start + n)):
            return list(range(start, start + n))
    pytest.skip("no free loopback port range")


@pytest.mark.parametrize("how", ["chmod", "symlink"])
def test_a_port_whose_lock_file_cannot_be_opened_is_not_handed_out(tmp_path, caplog, how) -> None:
    """Round 10 (C07): _claim returned True when the lock file could not be opened, so two workers
    sharing the lock dir handed the same port to two live trials."""
    import os

    from nacra.worker.ports import LoopbackPorts

    if how == "chmod" and os.geteuid() == 0:
        pytest.skip("root opens a mode-000 file")
    ports = _free_ports(2)
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    bad = lock_dir / f"port-{ports[0]}.lock"
    if how == "chmod":
        bad.touch(mode=0o000)
        os.chmod(bad, 0o000)
    else:
        bad.symlink_to(tmp_path / "elsewhere")
    good = lock_dir / f"port-{ports[1]}.lock"
    good.touch(mode=0o600)
    os.utime(good, times=(0, 0))  # left by an earlier run: past the fresh-file grace
    pool = LoopbackPorts(ports, lock_dir=lock_dir)
    with caplog.at_level(logging.WARNING, logger="nacra.worker.ports"):
        assert pool._claim(ports[0]) is False
        assert pool.acquire(1) == [ports[1]]
        assert pool.acquire(1) is None  # the unusable port is never handed out
    assert caplog.text.count(f"not handing out port {ports[0]}") == 1  # once per port
    census = pool.census()
    assert (census.held_here, census.lock_unusable, census.free) == (1, 1, 0)
    assert "lock file unusable 1" in census.describe()


# ------------------------------------------------------------------------------- C09 and C29
# describe answers; prepare fails with env-start after printing to stderr (a release bundle)
FAILING_PREPARE = """\
import json, sys
print("starting the environment server", file=sys.stderr, flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "describe":
        reply = {"result": {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"}}
    elif msg["method"] == "prepare":
        error = {"code": -32010, "message": "server did not start", "data": {"reason": "env-start"}}
        reply = {"error": error}
    else:
        reply = {"result": None}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}) + "\\n")
    sys.stdout.flush()
    if msg["method"] == "shutdown":
        break
"""


class _GrowingBundler:
    """Builds with ``inner``, then appends to ``output/late.bin`` in the spool, as a process the
    trial left behind would (round 10, C29)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def build(self, trial, src_dir, out_dir, **kw):
        built = self.inner.build(trial, src_dir, out_dir, **kw)
        (src_dir / "output").mkdir(exist_ok=True)
        with open(src_dir / "output" / "late.bin", "ab") as fh:
            fh.write(b"x" * 64)
        return built


def test_a_release_bundle_over_the_output_bound_notes_why_the_logs_are_missing(
    api, builders, make_worker
) -> None:
    """Round 10 (C09): the release said nothing of the logs it did not keep for the bound."""
    worker = make_worker([PY, "-c", FAILING_PREPARE], output_max_bytes=10)
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    release = api.last("release_trial")
    assert "bundle" not in release
    detail = release["detail"]
    assert detail.startswith("server did not start")
    assert "logs not kept: output " in detail and "bytes over worker.output_max_bytes (10)" in detail


def test_a_release_bundle_whose_upload_fails_notes_the_error_code(api, builders, make_worker) -> None:
    from nacra.core.errors import Unavailable

    def down(target, data):
        raise Unavailable("blobs", "the store is down")

    api.put_upload = down
    worker = make_worker([PY, "-c", FAILING_PREPARE])
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    release = api.last("release_trial")
    assert "bundle" not in release
    assert release["detail"].endswith("; logs not kept: unavailable")
    assert "the store is down" not in release["detail"]


def test_output_that_grows_after_the_check_is_released_as_output_changed(
    api, builders, bundler, make_worker, tmp_path, caplog
) -> None:
    """Round 10 (C29): a file that grew after the size check ended as infra/worker-error with an
    ERROR traceback (the upload refused as more bytes than announced), or was committed unscanned."""
    worker = make_worker(_raw(tmp_path))
    worker.bundler = _GrowingBundler(bundler)
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING):
        report = worker.run_once()
    assert report.status == "released"
    assert report.classification.reason == "output-changed" and report.classification.retryable
    assert "commit_trial" not in api.names() and "upload_targets" not in api.names()
    detail = api.last("release_trial")["detail"]
    assert "output changed after it was checked" in detail and "output/late.bin" in detail
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_an_upload_refused_after_the_output_grew_is_released_as_output_changed(
    api, builders, make_worker, tmp_path, caplog
) -> None:
    real = api.put_upload
    grown = []

    def growing(target, data):
        if not grown:
            spool = next((tmp_path / "work").rglob("spool"))
            (spool / "output").mkdir(exist_ok=True)
            (spool / "output" / "late.bin").write_bytes(b"y" * 10)
            grown.append(1)
            raise InvalidRequest("more bytes than the announced size", expected_size=1, size=2)
        return real(target, data)

    api.put_upload = growing
    worker = make_worker(_raw(tmp_path))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING):
        report = worker.run_once()
    assert report.status == "released" and report.classification.reason == "output-changed"
    assert "commit_trial" not in api.names()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_release_bundle_of_output_that_changed_is_not_kept(api, builders, bundler, make_worker) -> None:
    worker = make_worker([PY, "-c", FAILING_PREPARE])
    worker.bundler = _GrowingBundler(bundler)
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    release = api.last("release_trial")
    assert release["classification"].reason == "env-start"
    assert "bundle" not in release and release["logs"] == "not_kept"
    assert release["detail"].endswith("; logs not kept: output changed after it was checked")


# ----------------------------------------------------------------------------------------- C31
# collect answers argv[2] (JSON) after the run wrote output/trajectory.json; argv[1] unused
TAGGING = """\
import json, pathlib, sys
collect = json.loads(sys.argv[1])
out = None
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method, result = msg["method"], None
    if method == "describe":
        result = {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"}
    elif method == "prepare":
        out = pathlib.Path(msg["params"]["output_dir"])
        result = {}
    elif method == "run":
        out.mkdir(parents=True, exist_ok=True)
        (out / "trajectory.json").write_text("[]")
        (out / "sub").mkdir(exist_ok=True)
        result = {"exit_code": 0, "duration_s": 0.1}
    elif method == "collect":
        result = collect
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\\n")
    sys.stdout.flush()
    if method == "shutdown":
        break
"""

TAG = {"trajectory_format": "openai-messages", "trajectory_format_version": "1"}


def _tagging(collect: dict) -> list[str]:
    outcome = {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}
    return [PY, "-c", TAGGING, json.dumps({**outcome, **TAG, **collect})]


@pytest.mark.parametrize("path", ["../trial.json", "/etc/hostname", "sub", "missing.json"])
def test_a_trajectory_format_tag_of_an_unusable_path_is_dropped_with_a_warning(
    api, builders, make_worker, caplog, path
) -> None:
    """Round 10 (C31): the tag was dropped silently."""
    worker = make_worker(_tagging({"trajectory": path}))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        assert worker.run_once().status == "committed"
    ref = api.last("commit_trial")["bundle"]
    assert ref.trajectory_format is None
    assert "trajectory_format tag openai-messages/1 was dropped" in caplog.text
    assert "is not a regular file in output/" in caplog.text


def test_a_trajectory_format_tag_without_a_path_tags_the_default_trajectory(
    api, builders, make_worker, caplog
) -> None:
    from nacra.store.builder import SeekableBundleBuilder

    worker = make_worker(_tagging({}))
    worker.bundler = SeekableBundleBuilder()  # the fake builder probes no default trajectory
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        assert worker.run_once().status == "committed"
    ref = api.last("commit_trial")["bundle"]
    assert (ref.trajectory_format, ref.trajectory_format_version) == ("openai-messages", "1")
    assert "was dropped" not in caplog.text
