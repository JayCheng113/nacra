"""``nacra worker`` process setup: what reaches the worker's log."""

from __future__ import annotations

import subprocess
import sys

import pytest

_SCRIPT = """
import logging, sys
import httpx
from nacra.worker.main import configure_logging
configure_logging(sys.argv[1])
signed = "http://store.example/rollouts/b.tar.zst?X-Amz-Credential=AKIDEXAMPLE&X-Amz-Signature=sig0123"
with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
    client.put(signed, content=b"x")
    client.post("http://127.0.0.1:7733/v1/hosts/h_1/lease")
logging.getLogger("httpcore.http11").debug("send_request_headers.started")
logging.getLogger("nacra.worker").info("trial tr_1 attempt 1 committed")
"""


def _worker_log(level: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, level], capture_output=True, text=True, timeout=60, check=True
    )
    return done.stderr


def test_worker_logging_quiets_httpx_at_info() -> None:
    log = _worker_log("INFO")
    assert "trial tr_1 attempt 1 committed" in log  # the worker's own lines stay
    assert "HTTP Request" not in log and "httpcore" not in log
    assert "X-Amz-Signature" not in log and "AKIDEXAMPLE" not in log


def test_worker_logging_at_debug_keeps_requests_without_query_strings() -> None:
    log = _worker_log("DEBUG")
    assert 'HTTP Request: PUT http://store.example/rollouts/b.tar.zst?<query redacted> "HTTP/1.1 200' in log
    assert "HTTP Request: POST http://127.0.0.1:7733/v1/hosts/h_1/lease" in log
    assert "send_request_headers.started" in log
    assert "X-Amz-Signature" not in log and "sig0123" not in log and "AKIDEXAMPLE" not in log


def test_run_worker_logs_a_registration_conflict_with_its_fix(
    tmp_path, api, scrubber, bundler, worker_environ, config, caplog
) -> None:
    """Round 8 (C31): a registration the control plane refuses with a conflict (a host name another
    user holds) is logged with its current and fix, as the CLI shows an error, and exits 1 (a
    Nacra error), not 2 (another worker holds the work dir)."""
    import logging

    from nacra.core.errors import Conflict
    from nacra.worker import run_worker
    from nacra.worker.main import EXIT_REGISTRATION_REFUSED, EXIT_WORK_DIR_BUSY

    def refused(facts, op_id, slots=1, labels=None, accepts=()):
        raise Conflict(
            "host name 'MS-DOS' is registered by another user",
            current="alice",
            fix="give this worker another name (nacra worker --name <name>)\nhint: forged",
        )

    api.register_host = refused
    cfg = config.model_copy(update={"worker": config.worker.model_copy(update={"work_dir": tmp_path / "w"})})
    with caplog.at_level(logging.ERROR, logger="nacra.worker"):
        code = run_worker(
            cfg, api, scrubber=scrubber, bundler=bundler, environ=worker_environ, container_runtimes=()
        )
    assert code == EXIT_REGISTRATION_REFUSED == 1 and code != EXIT_WORK_DIR_BUSY
    line = next(r.getMessage() for r in caplog.records if "registration" in r.getMessage())
    assert "conflict: host name 'MS-DOS' is registered by another user" in line
    assert "current: alice" in line
    assert "fix: give this worker another name (nacra worker --name <name>)\\nhint: forged" in line
    assert "\n" not in line


def _worker_cfg(config, tmp_path):
    return config.model_copy(update={"worker": config.worker.model_copy(update={"work_dir": tmp_path / "w"})})


def test_run_worker_retries_registration_through_transport_errors(
    tmp_path, api, scrubber, bundler, worker_environ, config, monkeypatch, caplog
) -> None:
    """Round 9 (C28): a transport error from register_host at start-up (a TLS or protocol mismatch,
    a control plane not up yet) ended the worker with exit 3 within 2 s; it now retries."""
    import logging

    from nacra.core.errors import Unavailable
    from nacra.worker import main as worker_main
    from nacra.worker import run_worker

    monkeypatch.setattr(worker_main, "REGISTER_RETRY_INITIAL_S", 0.01)
    original = api.register_host
    failures = [
        Unavailable(
            "control", "the TLS handshake failed: WRONG_VERSION_NUMBER", transport=True, reason="tls"
        ),
        Unavailable("control", "cannot reach the control plane: ConnectError", transport=True),
    ]

    def register_host(*args, **kw):
        if failures:
            raise failures.pop(0)
        return original(*args, **kw)

    api.register_host = register_host
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        code = run_worker(
            _worker_cfg(config, tmp_path),
            api,
            scrubber=scrubber,
            bundler=bundler,
            environ=worker_environ,
            container_runtimes=(),
            max_trials=0,
        )
    assert code == 0 and failures == [] and api.host is not None
    assert sum("cannot register with the control plane" in r.getMessage() for r in caplog.records) == 2


def test_run_worker_does_not_retry_a_certificate_that_does_not_verify(
    tmp_path, api, scrubber, bundler, worker_environ, config
) -> None:
    import pytest

    from nacra.control.client import TLS_TRUST_FIX
    from nacra.core.errors import Unavailable
    from nacra.worker import run_worker

    calls = []

    def register_host(*args, **kw):
        calls.append(1)
        raise Unavailable(
            "control", "certificate verify failed", transport=True, reason="tls", fix=TLS_TRUST_FIX
        )

    api.register_host = register_host
    with pytest.raises(Unavailable) as raised:  # the CLI prints it with the fix and exits 3
        run_worker(
            _worker_cfg(config, tmp_path),
            api,
            scrubber=scrubber,
            bundler=bundler,
            environ=worker_environ,
            container_runtimes=(),
        )
    assert raised.value.details["fix"] == TLS_TRUST_FIX and calls == [1]


def test_a_worker_told_to_stop_while_registering_exits_cleanly(
    tmp_path, api, scrubber, bundler, worker_environ, config
) -> None:
    from nacra.core.errors import Unavailable
    from nacra.worker.loop import Worker
    from nacra.worker.main import _start

    def register_host(*args, **kw):
        raise Unavailable("control", "cannot reach the control plane", transport=True)

    api.register_host = register_host
    worker = Worker.from_config(
        _worker_cfg(config, tmp_path),
        api,
        scrubber=scrubber,
        bundler=bundler,
        environ=worker_environ,
        container_runtimes=(),
    )
    waits: list[float] = []

    def sleep(seconds: float) -> bool:
        waits.append(seconds)
        return len(waits) == 3

    assert _start(worker, sleep=sleep) is None
    assert waits == [1.0, 2.0, 4.0]
    worker.close()


@pytest.mark.parametrize("supported", [True, False])
def test_a_cleanly_stopped_worker_reports_its_host_offline(
    tmp_path, api, scrubber, bundler, worker_environ, config, supported
) -> None:
    """Round 9 (C32): a worker stopped cleanly left its host active for leases.host_offline_s, and
    host forget was refused meanwhile."""
    from nacra.core.api import FEATURES, Features
    from nacra.worker import run_worker

    if supported:
        api.features = lambda: Features(features=list(FEATURES))
    code = run_worker(
        _worker_cfg(config, tmp_path),
        api,
        scrubber=scrubber,
        bundler=bundler,
        environ=worker_environ,
        container_runtimes=(),
        max_trials=0,
    )
    assert code == 0
    if not supported:  # an older control plane has no such route
        assert "worker_offline" not in api.names()
        return
    assert api.last("worker_offline")["host"] == api.host.id
    assert api.names().index("worker_offline") > api.names().index("register_host")


def test_a_refused_offline_report_is_only_logged(
    tmp_path, api, scrubber, bundler, worker_environ, config, caplog
) -> None:
    import logging

    from nacra.core.api import FEATURES, Features
    from nacra.core.errors import Conflict
    from nacra.worker import run_worker

    api.features = lambda: Features(features=list(FEATURES))

    def refused(host, op_id):
        raise Conflict("host 'test-host' still holds 1 trial(s)", current=1, expected=0)

    api.worker_offline = refused
    with caplog.at_level(logging.INFO, logger="nacra.worker"):
        code = run_worker(
            _worker_cfg(config, tmp_path),
            api,
            scrubber=scrubber,
            bundler=bundler,
            environ=worker_environ,
            container_runtimes=(),
            max_trials=0,
        )
    assert code == 0
    assert any("stays active until leases.host_offline_s" in r.getMessage() for r in caplog.records)


def test_a_failed_features_read_retries_the_registration(
    tmp_path, api, scrubber, bundler, worker_environ, config
) -> None:
    """Round 9 review: a transient failure of GET /v1/features was taken as "no features", so the
    worker registered without api_revision and the adapter descriptions, and register_host and
    brief showed a same-build worker as an older build until it registered again. The registration
    is now retried with the features read again."""
    from nacra.core.api import FEATURES, Features, api_revision
    from nacra.core.errors import Unavailable
    from nacra.worker.loop import Worker
    from nacra.worker.main import _start

    reads: list[int] = []

    def features() -> Features:
        reads.append(1)
        if len(reads) == 1:
            raise Unavailable("control", "cannot reach the control plane", transport=True)
        return Features(features=list(FEATURES))

    api.features = features
    worker = Worker.from_config(
        _worker_cfg(config, tmp_path),
        api,
        scrubber=scrubber,
        bundler=bundler,
        environ=worker_environ,
        container_runtimes=(),
    )
    waits: list[float] = []

    def sleep(seconds: float) -> bool:
        waits.append(seconds)
        return False

    assert _start(worker, sleep=sleep) is not None
    assert waits == [1.0] and len(reads) == 2
    assert api.names().count("register_host") == 1
    assert api.last("register_host")["facts"].api_revision == api_revision()
    worker.close()
