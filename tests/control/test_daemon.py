"""nacrad: serve on a free local port, pid file, sweeper, wiring without the other modules."""

from __future__ import annotations

import socket
import time

import pytest
from control_fakes import (
    WORKER,
    FakeBlobStore,
    FakeBundleReader,
    FakeCatalog,
    FakePolicyEngine,
    FakeTaskStore,
    host_facts,
)

from nacra.control.client import HttpControlClient
from nacra.control.daemon import Daemon, main
from nacra.control.db import Database
from nacra.control.plane import Components
from nacra.control.wiring import FACTORIES, build_components
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.errors import Unauthorized
from nacra.core.models import LeaseKind, Role


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_daemon_serves_http_and_sweeps(config: NacraConfig) -> None:
    cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
    blobs = FakeBlobStore()
    components = Components(
        tasks=FakeTaskStore(FakeClock()),
        policy=FakePolicyEngine(),
        blobs=blobs,
        bundles=FakeBundleReader(blobs, FakeClock()),
        catalog=FakeCatalog(),
    )
    daemon = Daemon(cfg, components, sweep_interval_s=0.05, mounts={})
    token = daemon.plane.bootstrap("alice").token
    daemon.start_background()
    try:
        assert daemon.pid_file.read_text().strip().isdigit()
        with HttpControlClient(daemon.url, token) as owner:
            assert owner.whoami().user == "alice"
            assert owner.health().ok
            worker_token = owner.token_create(Role.WORKER, "token.create:w").result.token
            short = owner.token_create(Role.VIEWER, "token.create:short", ttl_s=0.1).result.token
        with HttpControlClient(daemon.url, worker_token) as worker:
            host = worker.register_host(host_facts("h1"), "host.register:h1").result
            assert worker.lease_trial(host.id, timeout_s=0.2) is None
        lease = daemon.plane.leases.acquire(LeaseKind.WORK_ITEM, "work:x", WORKER, 0.1)
        deadline = time.monotonic() + 5
        while daemon.plane.leases.state(lease.id) == "active" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert daemon.plane.leases.state(lease.id) == "expired"  # the sweeper ran
        time.sleep(0.15)
        with HttpControlClient(daemon.url, short) as viewer, pytest.raises(Unauthorized):
            viewer.health()
    finally:
        daemon.shutdown()
    assert not daemon.pid_file.exists()


def test_wiring_tolerates_missing_factories(config: NacraConfig) -> None:
    components = build_components(config)
    assert isinstance(components, Components)
    assert set(FACTORIES) >= {"tasks", "policy", "verdicts", "blobs", "bundles", "catalog", "mcp"}


def test_main_version_flag(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "nacrad" in capsys.readouterr().out


def test_shutdown_answers_open_long_polls(config: NacraConfig) -> None:
    import signal
    import threading

    cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
    token = daemon.plane.bootstrap("alice").token
    daemon.start_background()
    pages = []
    try:
        client = HttpControlClient(daemon.url, token)
        head = client.health().seq
        waiter = threading.Thread(target=lambda: pages.append(client.events_wait(head, timeout_s=50)))
        waiter.start()
        time.sleep(0.3)  # the long-poll is open
        started = time.monotonic()
        daemon._server.handle_exit(signal.SIGTERM, None)  # what SIGTERM does
        waiter.join(timeout=10)
        assert not waiter.is_alive() and time.monotonic() - started < 5
        assert pages and pages[0].timed_out and pages[0].events == []
    finally:
        daemon.shutdown()
        # sse-starlette (an MCP SDK dependency) turns uvicorn's exit handler into a process-wide "stop
        # every SSE stream" flag; a real SIGTERM ends the process, here the other tests go on.
        from sse_starlette.sse import AppStatus

        AppStatus.should_exit = False
    assert daemon._thread is not None and not daemon._thread.is_alive()


def test_main_refuses_an_address_in_use(config: NacraConfig, monkeypatch, caplog) -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        monkeypatch.setenv("NACRA_HOME", str(config.home))
        code = main(["--port", str(port)])
    assert code == 5
    assert any("already in use" in r.getMessage() for r in caplog.records)
    assert not (config.run_dir / "nacrad.pid").exists()


_KEEP: list[str] = []


def _allocate_a_lot() -> None:
    _KEEP.extend("x" * 2000 + str(i) for i in range(3000))  # about 6 MB from this line


def test_debug_memory_logs_top_allocations(caplog) -> None:
    """r5-soak-5 / C11: the opt-in heap diagnostics name the allocation site that grew, next to the
    process, gc, allocator and the caller's own figures, and stop tracing again afterwards."""
    import tracemalloc

    from nacra.control.memory import MemoryDiagnostics

    if tracemalloc.is_tracing():  # pragma: no cover - a run under -X tracemalloc
        pytest.skip("tracemalloc already traces this process")
    clock = [100.0]
    diagnostics = MemoryDiagnostics(
        60, extra=lambda: {"db read pool": {"size": 4}}, frames=8, top=5, monotonic=lambda: clock[0]
    )
    diagnostics.start()
    try:
        assert tracemalloc.is_tracing() and tracemalloc.get_traceback_limit() == 8
        _allocate_a_lot()
        clock[0] += 60
        text = diagnostics.report()
    finally:
        diagnostics.stop()
        _KEEP.clear()
    assert not tracemalloc.is_tracing()
    summary, *sites = text.splitlines()
    assert summary.startswith("memory report 1 (every 60 s, 60 s since start)")
    assert "traced since tracing began" in summary and "since the last report" in summary
    assert "gc counts" in summary
    assert "db read pool {'size': 4}" in summary
    assert sites[0].startswith("top ") and "test_daemon.py:" in sites[1] and "MB" in sites[1]
    assert any("most common call chain" in line for line in sites)
    assert any(r.levelname == "WARNING" and r.getMessage() == text for r in caplog.records)


def test_debug_memory_is_off_unless_the_environment_asks(monkeypatch, caplog) -> None:
    from nacra.control.memory import DEBUG_MEMORY_ENV, debug_memory_interval

    assert debug_memory_interval({}) is None
    assert debug_memory_interval({DEBUG_MEMORY_ENV: ""}) is None
    assert debug_memory_interval({DEBUG_MEMORY_ENV: "0"}) is None
    assert debug_memory_interval({DEBUG_MEMORY_ENV: " 300 "}) == 300
    for bad in ("soon", "-5", "nan", "inf"):
        assert debug_memory_interval({DEBUG_MEMORY_ENV: bad}) is None
    assert sum("is not a number of seconds" in r.getMessage() for r in caplog.records) == 4
    monkeypatch.delenv(DEBUG_MEMORY_ENV, raising=False)
    assert debug_memory_interval() is None


def test_the_daemon_runs_the_memory_diagnostics_when_asked(config: NacraConfig, monkeypatch) -> None:
    import tracemalloc

    from nacra.control.memory import DEBUG_MEMORY_ENV

    if tracemalloc.is_tracing():  # pragma: no cover - a run under -X tracemalloc
        pytest.skip("tracemalloc already traces this process")
    monkeypatch.delenv(DEBUG_MEMORY_ENV, raising=False)
    cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
    off = Daemon(cfg, Components(policy=FakePolicyEngine()), mounts={})
    assert off.debug_memory_s is None
    off.plane.close()
    monkeypatch.setenv(DEBUG_MEMORY_ENV, "0.05")
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
    assert daemon.debug_memory_s == 0.05
    daemon.start_background()
    try:
        deadline = time.monotonic() + 10
        while (daemon.memory is None or daemon.memory.reports < 2) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert daemon.memory is not None and daemon.memory.reports >= 2
        figures = daemon._memory_figures()
        assert figures["db read pool"]["size"] == cfg.server.db_read_connections
    finally:
        daemon.shutdown()
    assert daemon.memory is None and not tracemalloc.is_tracing()


def test_a_memory_report_includes_the_catalogs_duckdb_memory(config: NacraConfig, tmp_path) -> None:
    """DuckDB's allocations are not Python's: the report reads its buffer manager once a catalog
    query built the query database (never building it only for the report)."""
    from nacra.store.catalog import ParquetCatalog

    catalog = ParquetCatalog(tmp_path / "catalog")
    daemon = Daemon(config, Components(policy=FakePolicyEngine(), catalog=catalog), mounts={})
    try:
        assert "catalog duckdb" not in daemon._memory_figures() and catalog.sandboxes_built == 0
        catalog.query("select 1")
        assert daemon._memory_figures()["catalog duckdb"].endswith("MB spilled to disk)")
    finally:
        daemon.plane.close()


def _disk_error_on_connect(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """SQLite cannot create or grow the database's -shm or WAL file (a full disk, a file-size limit)."""
    import sqlite3

    def connect(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite3, "connect", connect)


@pytest.mark.parametrize("existing", [True, False])
def test_a_disk_error_at_start_is_unavailable_not_a_traceback(
    config: NacraConfig, monkeypatch, caplog, existing: bool
) -> None:
    """R5-CH-7: nacrad that cannot open its database for a disk error says so in one line, with
    the fix, and exits 3 (unavailable), on an existing home (check_home_format) and on a new one."""
    from nacra.control.db import Database, check_home_format
    from nacra.core.errors import Unavailable

    if existing:
        Database(config.db_path).close()
    _disk_error_on_connect(monkeypatch)
    monkeypatch.setenv("NACRA_HOME", str(config.home))
    code = main(["--port", str(_free_port())])
    assert code == 3
    (record,) = [r for r in caplog.records if r.levelname == "ERROR"]
    message = record.getMessage()
    assert "cannot open the database" in message and "disk I/O error" in message
    assert "fix: free disk space" in message and record.exc_info is None
    with pytest.raises(Unavailable) as err:
        check_home_format(config.db_path) if existing else Database(config.db_path)
    assert err.value.details["component"] == "database" and err.value.details["reason"] == "disk"


def test_the_sweeper_gives_free_allocator_memory_back(config: NacraConfig, monkeypatch) -> None:
    """r4-soak-2: nacrad's resident memory was mostly free memory glibc kept in its per-thread
    arenas; the sweeper returns it every memory.TRIM_EVERY_S (a no-op without glibc)."""
    from nacra.control import daemon as daemon_module
    from nacra.control.memory import malloc_trim

    assert malloc_trim() in (True, False, None)  # never raises, whatever the C library
    calls: list[float] = []
    monkeypatch.setattr(daemon_module, "TRIM_EVERY_S", 0.0)
    monkeypatch.setattr(daemon_module, "malloc_trim", lambda: calls.append(time.monotonic()) or True)
    cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.02, mounts={})
    daemon.start_background()
    try:
        deadline = time.monotonic() + 5
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        daemon.shutdown()
    assert len(calls) >= 2


def test_an_oversized_v1_body_gets_its_413_over_a_real_socket(config: NacraConfig) -> None:
    """R6 C02: nacrad answers a body over limits.request_max_bytes before reading it; over a real
    connection the client still reads the 413 and its fix (the server discards the rest of the
    body), not a reset connection, and the connection then serves the next request."""
    import httpx

    cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
    token = daemon.plane.bootstrap("alice").token
    daemon.start_background()
    try:
        limit = cfg.limits.request_max_bytes
        body = b'{"text":"x","op_id":"bb:1","extra":"' + b"x" * (2 * limit) + b'"}'
        auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        with httpx.Client(base_url=daemon.url, timeout=30) as http:
            declared = http.post("/v1/journal", content=body, headers=auth)
            assert declared.status_code == 413 and declared.json()["error"]["max_bytes"] == limit
            chunked = http.post(
                "/v1/journal",
                content=iter([body[i : i + 65536] for i in range(0, len(body), 65536)]),
                headers=auth,
            )
            assert chunked.status_code == 413 and "limits.request_max_bytes" in chunked.json()["error"]["fix"]
            assert http.get("/v1/whoami", headers=auth).json()["user"] == "alice"
    finally:
        daemon.shutdown()


def test_a_stalled_v1_body_gets_408_over_a_real_socket(config: NacraConfig) -> None:
    """R7-RT-4 / R7 C06: over a real connection, a body that stops coming mid-way is answered 408
    (code timeout) after limits.request_body_timeout_s, and nacrad closes the connection (the rest
    of the body was never read) instead of holding it open."""
    limits = config.limits.model_copy(update={"request_body_timeout_s": 0.5})
    cfg = config.model_copy(
        update={"server": config.server.model_copy(update={"port": _free_port()}), "limits": limits}
    )
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
    token = daemon.plane.bootstrap("alice").token
    daemon.start_background()
    try:
        with socket.create_connection((cfg.server.host, cfg.server.port), timeout=10) as conn:
            head = (
                f"POST /v1/journal HTTP/1.1\r\nHost: {cfg.server.host}\r\nAuthorization: Bearer {token}\r\n"
                "Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n"
            )
            conn.sendall(head.encode() + b'{"text": "never finished')
            started = time.monotonic()
            answer = b""
            while chunk := conn.recv(65536):  # until nacrad closes the connection
                answer += chunk
            took = time.monotonic() - started
        status, _, rest = answer.partition(b"\r\n")
        assert status.startswith(b"HTTP/1.1 408"), answer[:200]
        assert b"connection: close" in rest.lower() and b'"code":"timeout"' in rest
        assert 0.4 <= took < 5, took
    finally:
        daemon.shutdown()


def test_limit_concurrency_is_passed_when_set(config: NacraConfig) -> None:
    """R7 C06: server.limit_concurrency (unset by default: no cap, an owner default) is passed to
    uvicorn's limit_concurrency."""
    from pydantic import ValidationError

    from nacra.core.config import ServerConfig

    assert ServerConfig().limit_concurrency is None
    with pytest.raises(ValidationError):
        ServerConfig(limit_concurrency=0)
    daemon = Daemon(config, Components(policy=FakePolicyEngine()), mounts={})
    try:
        assert daemon._build_server().config.limit_concurrency is None
    finally:
        daemon.plane.close()
    cfg = config.model_copy(update={"server": config.server.model_copy(update={"limit_concurrency": 300})})
    daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), mounts={})
    try:
        assert daemon._build_server().config.limit_concurrency == 300
    finally:
        daemon.plane.close()


def test_nacrad_warns_at_start_when_its_tmpdir_cannot_take_a_spool(
    config: NacraConfig, monkeypatch, caplog, tmp_path
) -> None:
    """R6-ST-7 / R6 C30: the proxied-upload spool directory (TMPDIR) is checked once at start, and
    one that cannot take a file is named in a warning (each such upload then fails naming it)."""
    import logging

    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("")
    daemon = Daemon(config, Components(policy=FakePolicyEngine()), mounts={})
    try:
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        with caplog.at_level(logging.WARNING, logger="nacra.control.daemon"):
            daemon._build_server()
        assert not [r for r in caplog.records if "spool" in r.getMessage()]
        monkeypatch.setenv("TMPDIR", str(not_a_dir))
        with caplog.at_level(logging.WARNING, logger="nacra.control.daemon"):
            daemon._build_server()
        (warning,) = [r for r in caplog.records if "spool" in r.getMessage()]
        assert warning.levelname == "WARNING" and str(not_a_dir) in warning.getMessage()
        assert "spool_failed" in warning.getMessage() and "TMPDIR" in warning.getMessage()
    finally:
        daemon.plane.close()


def test_memory_diagnostics_start_after_the_app_is_built(config: NacraConfig, monkeypatch) -> None:
    """r6-soak-1 / R6 C10: tracing starts once the app (and its MCP tools) is built, not before, and
    with the frames NACRA_DEBUG_MEMORY_FRAMES asks for (1 when unset)."""
    import tracemalloc

    from nacra.control import daemon as daemon_module
    from nacra.control.memory import DEBUG_MEMORY_ENV, DEBUG_MEMORY_FRAMES_ENV

    if tracemalloc.is_tracing():  # pragma: no cover - a run under -X tracemalloc
        pytest.skip("tracemalloc already traces this process")
    order: list[str] = []
    started: list[int] = []
    real_build = Daemon._build_server
    real_start = daemon_module.MemoryDiagnostics.start

    def build(self):  # type: ignore[no-untyped-def]
        order.append("app built" if not tracemalloc.is_tracing() else "app built while tracing")
        return real_build(self)

    def start(self):  # type: ignore[no-untyped-def]
        order.append("tracing")
        started.append(self.frames)
        return real_start(self)

    monkeypatch.setattr(Daemon, "_build_server", build)
    monkeypatch.setattr(daemon_module.MemoryDiagnostics, "start", start)
    monkeypatch.setenv(DEBUG_MEMORY_ENV, "60")
    for env_frames, expected in ((None, 1), ("6", 6)):
        if env_frames is None:
            monkeypatch.delenv(DEBUG_MEMORY_FRAMES_ENV, raising=False)
        else:
            monkeypatch.setenv(DEBUG_MEMORY_FRAMES_ENV, env_frames)
        cfg = config.model_copy(update={"server": config.server.model_copy(update={"port": _free_port()})})
        daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
        daemon._prepare()
        try:
            assert tracemalloc.get_traceback_limit() == expected
        finally:
            daemon.shutdown()
    assert order == ["app built", "tracing"] * 2 and started == [1, 6]
    assert not tracemalloc.is_tracing()


def test_malloc_arena_max_setting_calls_mallopt_once_before_serving(
    config: NacraConfig, monkeypatch, caplog
) -> None:
    """r6-soak-3 / R6 C09: server.malloc_arena_max (unset by default: no allocator change) caps
    glibc's arenas with one mallopt(M_ARENA_MAX) call when nacrad starts, before anything else
    (and so before its threads); MALLOC_ARENA_MAX in the environment wins, and without glibc the
    setting is ignored with a warning."""
    import logging

    from nacra.control import daemon as daemon_module
    from nacra.control import memory

    order: list[object] = []

    def mallopt(param: int, value: int) -> int:
        order.append(("mallopt", param, value))
        return 1

    real_check = daemon_module.check_home_format
    monkeypatch.setattr(memory, "_mallopt_function", lambda: mallopt)
    monkeypatch.setattr(
        daemon_module, "check_home_format", lambda path: order.append("home") or real_check(path)
    )
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    assert config.server.malloc_arena_max is None
    Daemon(config, Components(policy=FakePolicyEngine()), mounts={}).plane.close()
    assert order == ["home"]  # unset: nacrad changes nothing
    order.clear()
    port = _free_port()
    cfg = config.model_copy(
        update={"server": config.server.model_copy(update={"malloc_arena_max": 2, "port": port})}
    )
    with caplog.at_level(logging.INFO, logger="nacra.control"):
        daemon = Daemon(cfg, Components(policy=FakePolicyEngine()), sweep_interval_s=0.05, mounts={})
    daemon._prepare()
    daemon.shutdown()
    assert order == [("mallopt", -8, 2), "home"]  # once, first; serving calls it no more
    assert any("arenas capped at 2" in r.getMessage() for r in caplog.records)
    order.clear()
    assert memory.set_arena_max(2, {"MALLOC_ARENA_MAX": "4"}) == "environment" and order == []
    assert memory.set_arena_max(2, {"GLIBC_TUNABLES": "glibc.malloc.arena_max=4"}) == "environment"
    assert memory.set_arena_max(3, {}) == "set" and order == [("mallopt", -8, 3)]
    monkeypatch.setattr(memory, "_mallopt_function", lambda: None)
    caplog.clear()
    assert memory.set_arena_max(2, {}) == "unsupported"
    assert any(r.levelname == "WARNING" and "ignored" in r.getMessage() for r in caplog.records)


def test_malloc_arena_max_is_validated() -> None:
    from pydantic import ValidationError

    from nacra.core.config import ServerConfig

    assert ServerConfig().malloc_arena_max is None and ServerConfig(malloc_arena_max=2).malloc_arena_max == 2
    with pytest.raises(ValidationError):
        ServerConfig(malloc_arena_max=0)


def test_a_clean_shutdown_records_the_stop_as_the_last_liveness_tick(config: NacraConfig) -> None:
    """R7-CH-2: Daemon.shutdown records the stop (``meta`` ``stopped_at``, with ``alive_at``) once
    nothing else writes, so the next restart credits long leases the exact outage."""
    daemon = Daemon(config, Components(policy=FakePolicyEngine()), mounts={})
    daemon.plane.start()
    daemon.shutdown()
    daemon.shutdown()  # a second shutdown records nothing more and does not fail
    db = Database(config.db_path)
    try:
        stopped = db.meta("stopped_at")
        assert stopped is not None and db.meta("alive_at") == stopped
    finally:
        db.close()
