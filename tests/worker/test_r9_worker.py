"""Round 9 worker fixes: release bundles with scrub hits or refused by the control plane, the
exact-versions check, adapter reason hygiene (clusters C05, C06, C09, C25)."""

from __future__ import annotations

import json
import stat
import subprocess
import sys

import pytest

from nacra.core.errors import Conflict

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

# describe answers; every other call answers the error in argv[2] (JSON) when its method is
# argv[3], else null; prints argv[1] to stderr first
FAILING = """\
import json, sys
print("starting the environment server", file=sys.stderr, flush=True)
error, method = json.loads(sys.argv[2]), sys.argv[3]
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "describe":
        reply = {"result": {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"}}
    elif msg["method"] == method:
        print("LEAK=%s" % sys.argv[1], file=sys.stderr, flush=True)
        reply = {"error": error}
    elif msg["method"] == "prepare":
        reply = {"result": {}}
    elif msg["method"] == "run":
        reply = {"result": {"exit_code": 0, "duration_s": 0.1}}
    else:
        reply = {"result": None}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}) + "\\n")
    sys.stdout.flush()
    if msg["method"] == "shutdown":
        break
"""

ENV_START = {"code": -32010, "message": "server did not start", "data": {"reason": "env-start"}}


def failing(printed: str, error: dict = ENV_START, method: str = "prepare") -> list[str]:
    return [PY, "-c", FAILING, printed, json.dumps(error), method]


@pytest.fixture
def make_worker(tmp_path, api, scrubber, bundler, worker_environ):
    from nacra.adapters.factory import DefaultAdapterFactory
    from nacra.adapters.process import ContainerReaper
    from nacra.core.api import FEATURES, Features
    from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

    api.features = lambda: Features(features=list(FEATURES))

    def make(program: list[str]):
        def runner(argv, **_):
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        options = WorkerOptions(
            work_dir=tmp_path / "work",
            name="test-host",
            poll_timeout_s=0.05,
            probe_samples=1,
            retry_window_s=1.0,
            keep_spool=False,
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


# ----------------------------------------------------------------------------------------- C05
def test_a_scrub_hit_in_a_release_bundle_is_kept_locally_and_named_in_the_detail(
    api, builders, make_worker, tmp_path
) -> None:
    """Round 9 (C05): a credential in a failed prepare's logs dropped the bundle silently: no local
    copy, and the release detail did not say why the logs were missing."""
    worker = make_worker(failing("sk-test-FAKE-leaked-0123456789"))
    worker.start()
    trial = builders["trial"](kind="raw")
    api.queue.append(builders["assignment"](trial))
    report = worker.run_once()
    assert report.status == "released"
    release = api.last("release_trial")
    assert "bundle" not in release
    assert release["classification"].reason == "env-start" and release["classification"].retryable
    detail = release["detail"]
    assert detail.startswith("server did not start")
    assert "logs withheld: the scrubber found regex:fake-token" in detail
    assert release["logs"] == "withheld"  # the structured record of the note (round 11 review)
    assert "sk-test-FAKE" not in detail and "leaked" not in detail
    kept = tmp_path / "work" / "quarantine" / trial.id / "a1"
    assert kept.is_dir() and stat.S_IMODE(kept.stat().st_mode) == 0o700
    assert b"sk-test-FAKE-leaked" in (kept / "adapter" / "stderr.log").read_bytes()
    assert "quarantine_trial" not in api.names()  # the safe default: the attempt is released as before


def test_a_long_detail_keeps_the_withheld_note() -> None:
    from nacra.worker.loop import RELEASE_DETAIL_MAX, _with_note

    note = "logs withheld: the scrubber found regex:x"
    out = _with_note("y" * 2000, note)
    assert len(out) <= RELEASE_DETAIL_MAX and out.endswith(note)
    assert _with_note("", note) == note and _with_note("short", note) == f"short; {note}"


# ----------------------------------------------------------------------------------------- C06
def _refusing(api, refusals: list[Exception]):
    calls: list[dict] = []
    original = api.release_trial

    def release_trial(trial, lease_id, epoch, classification, op_id, detail=None, **logs):
        calls.append({"op_id": op_id, "detail": detail, **logs})
        if logs.get("bundle") is not None and refusals:
            raise refusals.pop(0)
        return original(trial, lease_id, epoch, classification, op_id, detail, **logs)

    api.release_trial = release_trial
    return calls


def test_a_cas_refusal_of_a_release_bundle_uploads_it_again(api, builders, make_worker) -> None:
    """Round 9 (C06): a refused release bundle failed the whole release and the attempt expired as
    lease_lost. A corrupt CAS blob is uploaded again and the release sent again with the bundle."""
    worker = make_worker(failing("nothing-secret-here"))
    worker.start()
    calls = _refusing(
        api, [Conflict("CAS blob does not match its digest", reason="cas_mismatch", digest="x")]
    )
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    puts_before = api.names().count("put_upload")
    report = worker.run_once()
    assert report.status == "released" and report.classification.reason == "env-start"
    assert len(calls) == 2 and all(c.get("bundle") is not None for c in calls)
    assert calls[0]["op_id"] == calls[1]["op_id"]
    assert api.names().count("upload_targets") == 2 and api.names().count("put_upload") > puts_before


@pytest.mark.parametrize(
    "refusals",
    [
        [Conflict("frame too large", reason="frame_too_large")],
        [Conflict("CAS blob missing", reason="cas_missing", digest="x")] * 2,  # the repair is refused too
    ],
)
def test_a_refused_release_bundle_is_released_without_it(api, builders, make_worker, refusals) -> None:
    worker = make_worker(failing("nothing-secret-here"))
    worker.start()
    calls = _refusing(api, list(refusals))
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    report = worker.run_once()
    assert report.status == "released"
    release = api.last("release_trial")
    assert "bundle" not in release
    assert release["classification"].reason == "env-start" and release["classification"].retryable
    assert release["detail"].startswith("server did not start")
    assert f"(logs not kept: conflict: {refusals[0].message})" in release["detail"]
    assert calls[-1]["op_id"] != calls[0]["op_id"]  # a release of its own, without the bundle
    assert len(calls) == len(refusals) + 1


# ----------------------------------------------------------------------------------------- C09
def _pinned(builders, version: str):
    trial = builders["trial"](kind="raw")
    harness = trial.spec.harness.model_copy(update={"version": version})
    return trial.model_copy(update={"spec": trial.spec.model_copy(update={"harness": harness})})


EXACT = {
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


@pytest.mark.parametrize("version", ["3.0", "2.0"])
def test_an_exact_versions_adapter_does_not_run_an_unlisted_version(
    api, builders, make_worker, tmp_path, version
) -> None:
    """Round 9 (C09): a trial pinned to 3.0 leased by a host whose exact-versions adapter lists only
    2.0 (its facts did not say so yet: they are learned from the first describe) ran and committed."""
    from nacra.core.adapter_rpc import HOST_LOCAL_RELEASE_REASONS

    canned = tmp_path / "answers.json"
    canned.write_text(json.dumps(EXACT))
    worker = make_worker([PY, "-c", RAW_ADAPTER, str(canned)])
    worker.start()
    api.queue.append(builders["assignment"](_pinned(builders, version)))
    report = worker.run_once()
    if version == "2.0":
        assert report.status == "committed"
        return
    assert report.status == "released"
    release = api.last("release_trial")
    assert release["classification"].reason == "harness-version-unavailable"
    assert release["classification"].reason in HOST_LOCAL_RELEASE_REASONS
    assert '"3.0"' in release["detail"] and '"2.0"' in release["detail"]
    transcript = "".join(p.read_text() for p in (tmp_path / "work").rglob("rpc.jsonl"))
    assert '"run"' not in transcript and '"prepare"' not in transcript
    assert "commit_trial" not in api.names()


def test_a_restarted_worker_reports_the_versions_it_learned(api, builders, make_worker, tmp_path) -> None:
    """Round 9 (C09): the describe answers were kept in memory only, so a restarted worker's facts
    lost harness_versions and placement could not keep pinned trials away until a trial ran."""
    canned = tmp_path / "answers.json"
    canned.write_text(json.dumps(EXACT))
    worker = make_worker([PY, "-c", RAW_ADAPTER, str(canned)])
    worker.start()
    api.queue.append(builders["assignment"](_pinned(builders, "2.0")))
    assert worker.run_once().status == "committed"
    worker.close()
    again = make_worker([PY, "-c", RAW_ADAPTER, str(canned)])
    again.start()
    facts = api.last("register_host")["facts"]
    assert facts.harness_versions == {"raw": ["2.0"]}
    assert facts.adapter_capabilities == {"raw": ["exact-versions"]}
    again.close()


def test_a_bad_described_file_is_ignored(api, make_worker, tmp_path) -> None:
    (tmp_path / "work").mkdir(mode=0o700)
    (tmp_path / "work" / "described.json").write_text(
        '{"raw": {"harness_versions": [1], "capabilities": []}}'
    )
    worker = make_worker([PY, "-c", RAW_ADAPTER, str(tmp_path / "none.json")])
    worker.start()
    assert api.last("register_host")["facts"].harness_versions is None
    worker.close()


# ----------------------------------------------------------------------------------------- C25
@pytest.mark.parametrize(
    ("given", "recorded"),
    [
        ("bad\u202ereason\nline2", ""),
        ("work-dir-full\u200b", ""),
        ("\u200bhost-local:x", ""),
        ("tab\there", ""),
        ("line\u2028sep", ""),
        (" work-dir-full ", "adapter:work-dir-full"),
        (" env-start\n", "env-start"),
        ("host-local:x", "adapter:host-local:x"),
        ("pod-crashed", "pod-crashed"),
        ("café-down", "café-down"),
    ],
)
def test_adapter_reasons_with_hidden_characters_fall_back_to_the_default(given, recorded) -> None:
    from nacra.core.adapter_rpc import adapter_reason

    assert adapter_reason(given) == recorded


def test_a_prepare_reason_with_bidi_and_newlines_is_recorded_as_the_default(
    api, builders, make_worker
) -> None:
    """Round 9 (C25): such reasons were stored as given (and shown in trials get and the proposal)."""
    error = {"code": -32010, "message": "no server", "data": {"reason": "bad\u202ereason\nline2"}}
    worker = make_worker(failing("nothing-secret-here", error))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    assert api.last("release_trial")["classification"].reason == "prepare-failed"


def test_a_host_local_run_error_is_not_recorded_under_the_reserved_prefix(api, builders, make_worker) -> None:
    """Round 9 (C25): a run error flagged host_local was committed as 'host-local:<reason>' (and
    counted), a reason only an uncounted prepare or describe release may carry."""
    error = {"code": -32010, "message": "no gpu", "data": {"reason": "no-gpu", "host_local": True}}
    worker = make_worker(failing("nothing-secret-here", error, method="run"))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    report = worker.run_once()
    assert report.status == "committed"
    classification = api.last("commit_trial")["classification"]
    assert classification.reason == "no-gpu" and not classification.reason.startswith("host-local:")


def test_a_host_local_prepare_error_keeps_the_prefix(api, builders, make_worker) -> None:
    error = {"code": -32010, "message": "no gpu", "data": {"reason": "no-gpu", "host_local": True}}
    worker = make_worker(failing("nothing-secret-here", error))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    assert api.last("release_trial")["classification"].reason == "host-local:no-gpu"


def test_a_persisted_describe_is_dropped_when_the_adapter_changed(
    api, builders, make_worker, tmp_path
) -> None:
    """Round 9 review: described.json was trusted without checking the adapter, so after an adapter
    upgrade that added harness 3.0 the restarted host still advertised only 2.0, placement kept
    every 3.0 trial away, and describe (which runs only in a leased trial) never ran again."""
    canned = tmp_path / "answers.json"
    canned.write_text(json.dumps(EXACT))
    argv = [PY, "-c", RAW_ADAPTER, str(canned)]

    def registered_versions(program: list[str]) -> object:
        worker = make_worker(program)
        worker.start()
        worker.close()
        return api.last("register_host")["facts"].harness_versions

    worker = make_worker(argv)
    worker.start()
    api.queue.append(builders["assignment"](_pinned(builders, "2.0")))
    assert worker.run_once().status == "committed"
    worker.close()
    assert registered_versions([PY, "-c", RAW_ADAPTER + "\n", str(canned)]) is None  # another argv
    assert registered_versions(argv) == {"raw": ["2.0"]}  # unchanged: kept
    upgraded = {**EXACT, "describe": {**EXACT["describe"], "harness_versions": ["2.0", "3.0"]}}
    canned.write_text(json.dumps(upgraded) + " ")  # a file the adapter runs from changed
    assert registered_versions(argv) is None  # not the stale ['2.0']
