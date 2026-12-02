"""Round 10 (C01): an injected key echoed percent-encoded in an adapter's prepare error reached the
release detail (and so Trial.history and events): CanaryScrubber.redact missed the pct form the
bundle scanner reports."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse

from nacra.store.scrub import CanaryScrubber

PY = sys.executable
FAKE_KEY = "sk-test-FAKE-worker-0123456789"  # conftest.FAKE_KEY: TEST_SOURCE_KEY in worker_environ

# describe answers (or answers argv[1] when argv[2] is "describe"); prepare answers argv[1] (JSON:
# a JSON-RPC error when it has "code", else a result); everything else answers null
ADAPTER = """\
import json, sys
error = json.loads(sys.argv[1])
failing = sys.argv[2] if len(sys.argv) > 2 else "prepare"
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "describe" and failing == "describe":
        reply = {"error": error}
    elif msg["method"] == "describe":
        reply = {"result": {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"}}
    elif msg["method"] == "prepare":
        reply = {"error": error} if "code" in error else {"result": error}
    else:
        reply = {"result": None}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}) + "\\n")
    sys.stdout.flush()
    if msg["method"] == "shutdown":
        break
"""


def _worker(tmp_path, api, bundler, worker_environ, program: list[str]):
    from nacra.adapters.factory import DefaultAdapterFactory
    from nacra.adapters.process import ContainerReaper
    from nacra.core.api import FEATURES, Features
    from nacra.worker import LocalCredentialBroker, LocalHostProbe, Worker, WorkerOptions

    api.features = lambda: Features(features=list(FEATURES))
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
        scrubber=CanaryScrubber(),
        bundler=bundler,
        reaper=ContainerReaper(
            ["docker"], runner=lambda argv, **_: subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        ),
    )


def test_a_percent_encoded_key_in_a_prepare_error_is_redacted_in_the_release_detail(
    tmp_path, api, builders, bundler, worker_environ
) -> None:
    encoded = urllib.parse.quote(FAKE_KEY).replace("-", "%2D")
    error = {
        "code": -32010,
        "message": f"GET https://x.invalid/v1/models?key={encoded} returned 401",
        "data": {"reason": "env-start"},
    }
    worker = _worker(tmp_path, api, bundler, worker_environ, [PY, "-c", ADAPTER, json.dumps(error)])
    worker.start()
    trial = builders["trial"](kind="raw")
    api.queue.append(builders["assignment"](trial, credentials=[builders["credential_lease"]()]))
    assert worker.run_once().status == "released"
    detail = api.last("release_trial")["detail"]
    assert detail.startswith("GET https://x.invalid/v1/models?key=[REDACTED:account:")
    assert encoded not in detail and FAKE_KEY not in urllib.parse.unquote(detail)


def test_a_key_in_not_ready_prepare_notes_is_redacted_in_the_release_detail(
    tmp_path, api, builders, bundler, worker_environ
) -> None:
    """The notes of a prepare that answered ready=false were sent as the release detail unredacted
    (only the worker's own extra canaries were applied), so a key echoed there in any form leaked."""
    encoded = urllib.parse.quote(FAKE_KEY).replace("-", "%2D")
    result = {"ready": False, "notes": [f"token {FAKE_KEY} refused", f"retry with key={encoded}"]}
    worker = _worker(tmp_path, api, bundler, worker_environ, [PY, "-c", ADAPTER, json.dumps(result)])
    worker.start()
    trial = builders["trial"](kind="raw")
    api.queue.append(builders["assignment"](trial, credentials=[builders["credential_lease"]()]))
    assert worker.run_once().status == "released"
    release = api.last("release_trial")
    assert release["classification"].reason == "prepare-failed"
    detail = release["detail"]
    assert detail.startswith("token [REDACTED:account:") and "retry with key=[REDACTED:account:" in detail
    assert FAKE_KEY not in urllib.parse.unquote(detail)


def test_a_key_in_a_describe_error_is_redacted_in_the_release_detail(
    tmp_path, api, builders, bundler, worker_environ
) -> None:
    """describe runs with the injected keys in the adapter's environment; its error message was sent
    as the release detail as given."""
    error = {"code": -32010, "message": f"bad key {FAKE_KEY}", "data": {"reason": "env-start"}}
    program = [PY, "-c", ADAPTER, json.dumps(error), "describe"]
    worker = _worker(tmp_path, api, bundler, worker_environ, program)
    worker.start()
    trial = builders["trial"](kind="raw")
    api.queue.append(builders["assignment"](trial, credentials=[builders["credential_lease"]()]))
    assert worker.run_once().status == "released"
    detail = api.last("release_trial")["detail"]
    assert detail.startswith("bad key [REDACTED:account:") and FAKE_KEY not in detail
