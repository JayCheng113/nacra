"""``nacrad``: the control-plane daemon (console script; ``nacra serve`` calls :func:`main`).

It opens ``<home>/nacra.db``, records ``system.started`` (granting active leases their restart
grace, docs/INTERFACES.md section 4), serves the HTTP API (and the MCP server at ``/mcp`` when available) on
``server.host:server.port``, writes ``run/nacrad.pid``, and runs a sweeper thread that expires leases,
marks hosts offline that stopped calling (``leases.host_offline_s``), prunes the op ledger, packs
the task repository's loose objects (hourly, past ``gc.auto``) and removes partial writes a crash left
in the fs tiers (hourly). A watchdog thread ticks every second
(:meth:`ControlPlane.note_alive`): after the process was frozen (SIGSTOP, a paused VM), leases expire
the length of the freeze later, before anything expires. With ``server.malloc_arena_max`` set (unset
by default) it caps glibc's malloc arenas first, before any of its threads start
(:func:`~nacra.control.memory.set_arena_max`; a positive ``MALLOC_ARENA_MAX`` in the environment
wins).
With ``NACRA_DEBUG_MEMORY=<seconds>`` in its environment (off by default) a memory thread logs a
heap report that often
(:class:`~nacra.control.memory.MemoryDiagnostics`; ``NACRA_DEBUG_MEMORY_FRAMES``, default 1, sets
the frames traced per allocation), traced from once the app is built.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import uvicorn

from nacra import __version__
from nacra.control.app import SPOOL_MEMORY_BYTES, check_spool_dir, create_app, upload_spool_dir
from nacra.control.db import check_home_format
from nacra.control.memory import (
    TRIM_EVERY_S,
    MemoryDiagnostics,
    debug_memory_frames,
    debug_memory_interval,
    malloc_trim,
    set_arena_max,
)
from nacra.control.plane import ALIVE_TICK_S, Components, ControlPlane
from nacra.control.ports import EXIT_ADDRESS_IN_USE, address_in_use
from nacra.control.wiring import (
    build_components,
    build_mounts,
    committed_attempt_of,
    committed_ref_of,
    trial_context_of,
)
from nacra.core.config import InvalidConfig, NacraConfig, ensure_home, load_config
from nacra.core.errors import NacraError, Unavailable

__all__ = ["EXIT_ADDRESS_IN_USE", "EXIT_UNAVAILABLE", "Daemon", "address_in_use", "main"]

EXIT_UNAVAILABLE = 3
"""nacrad's exit code when something it needs is unavailable at start, such as a database it
cannot open for a disk error (the CLI's code for ``unavailable`` too)."""

log = logging.getLogger("nacra.control.daemon")

PRUNE_EVERY_S = 3600.0
CATALOG_CATCHUP_S = 30.0  # how often the sweeper writes catalog rows that are still queued
WATCHDOG_TICK_S = ALIVE_TICK_S  # liveness ticks (see ControlPlane.note_alive)


class _Server(uvicorn.Server):
    """uvicorn re-raises a caught SIGINT/SIGTERM once it has shut down, which would end the process
    before the daemon's own cleanup (pid file, database). Here the signal only stops the server, and
    :meth:`Daemon.run` returns normally (exit code 0). It also wakes the open long-polls
    (``events_wait``, ``lease_trial``) so they answer at once instead of holding the shutdown."""

    on_exit: Any = None

    def handle_exit(self, sig: int, frame: Any) -> None:
        if self.on_exit is not None:
            self.on_exit()
        super().handle_exit(sig, frame)

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        original = {sig: signal.signal(sig, self.handle_exit) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            for sig, handler in original.items():
                signal.signal(sig, handler)


class Daemon:
    """One running control plane: HTTP server, sweeper thread and pid file."""

    def __init__(
        self,
        config: NacraConfig,
        components: Components | None = None,
        *,
        sweep_interval_s: float = 1.0,
        mounts: dict[str, Any] | None = None,
        debug_memory_s: float | None = None,
        debug_memory_frames: int | None = None,
    ) -> None:
        """``debug_memory_s``: seconds between two heap reports (:class:`MemoryDiagnostics`);
        ``None`` reads ``NACRA_DEBUG_MEMORY`` from the environment (unset: off).
        ``debug_memory_frames``: frames traced per allocation; ``None`` reads
        ``NACRA_DEBUG_MEMORY_FRAMES`` (unset: 1)."""
        self.config = config
        if config.server.malloc_arena_max is not None:  # before the components start their threads
            set_arena_max(config.server.malloc_arena_max)
        check_home_format(config.db_path)  # before anything opens or creates files in the home
        ensure_home(config)
        if components is None:
            plane_ref = lambda: getattr(self, "plane", None)  # noqa: E731 (late-bound: built below)
            components = build_components(
                config,
                committed_attempt=committed_attempt_of(plane_ref),
                trial_context=trial_context_of(plane_ref),
                committed_ref=committed_ref_of(plane_ref),
            )
        self.plane: ControlPlane = ControlPlane(config, components)
        self.sweep_interval_s = sweep_interval_s
        self._mounts = mounts
        self._stop = threading.Event()
        self._sweeper: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.debug_memory_s = debug_memory_s if debug_memory_s is not None else debug_memory_interval()
        self.debug_memory_frames = debug_memory_frames  # None: NACRA_DEBUG_MEMORY_FRAMES at start
        self.memory: MemoryDiagnostics | None = None  # while the memory thread runs
        self._memory_thread: threading.Thread | None = None

    @property
    def pid_file(self) -> Path:
        return self.config.run_dir / "nacrad.pid"

    @property
    def url(self) -> str:
        return f"http://{self.config.server.host}:{self.config.server.port}"

    # ------------------------------------------------------------------------------ pieces

    def _check_pid_file(self) -> None:
        if not self.pid_file.exists():
            return
        try:
            pid = int(self.pid_file.read_text().strip())
        except ValueError:
            return
        if pid == os.getpid():
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        raise RuntimeError(f"nacrad already runs with pid {pid} ({self.pid_file})")

    def _sweep_loop(self) -> None:
        last_prune = last_catalog = last_trim = time.monotonic()
        while not self._stop.wait(self.sweep_interval_s):
            try:
                self.plane.sweep()
                now = time.monotonic()
                if now - last_trim >= TRIM_EVERY_S:  # free allocator memory back to the system
                    last_trim = now
                    malloc_trim()
                if now - last_prune >= PRUNE_EVERY_S:
                    self.plane.prune_ops()
                    self.plane.maintain_tasks()  # git gc of tasks.git past its gc.auto limits
                    self.plane.maintain_store()  # partial writes a crash left in fs tiers
                    last_prune = now
                if now - last_catalog >= CATALOG_CATCHUP_S:
                    last_catalog = now
                    if self.plane.catalog_backlog():
                        self.plane.flush_catalog()
            except Unavailable as exc:  # the database refuses writes (a full disk): no traceback each second
                log.warning("sweep failed: %s", exc.message)
            except Exception:
                log.exception("sweep failed")

    def _watch_loop(self) -> None:
        """Liveness ticks only (never slow work), so a gap between ticks means the process was frozen."""
        self.plane.note_alive()
        while not self._stop.wait(WATCHDOG_TICK_S):
            try:
                self.plane.note_alive()
            except Exception:
                log.exception("liveness tick failed")

    def _memory_figures(self) -> dict[str, Any]:
        """The daemon's own figures in a memory report: its database read pool, its threads and, once
        a catalog query built the catalog's DuckDB database, what DuckDB's buffer manager holds
        (its allocations are not Python's, so ``tracemalloc`` does not see them)."""
        figures: dict[str, Any] = {
            "db read pool": self.plane.db.read_pool,
            "python threads": threading.active_count(),
        }
        catalog = self.plane.components.catalog
        if catalog is not None and getattr(catalog, "sandboxes_built", 0):
            try:
                rows = catalog.query(
                    "select sum(memory_usage_bytes), sum(temporary_storage_bytes) from duckdb_memory()",
                    max_rows=1,
                    timeout_s=5,
                ).rows
                used, spilled = (float(v or 0) / (1 << 20) for v in rows[0])
                figures["catalog duckdb"] = f"{used:.1f} MB ({spilled:.1f} MB spilled to disk)"
            except Exception as exc:  # another catalog, or one that refuses the query: left out
                figures["catalog duckdb"] = f"not readable ({type(exc).__name__})"
        return figures

    def _start_memory_diagnostics(self) -> None:
        if not self.debug_memory_s or self.debug_memory_s <= 0:
            return
        frames = self.debug_memory_frames or debug_memory_frames()
        self.memory = MemoryDiagnostics(self.debug_memory_s, extra=self._memory_figures, frames=frames)
        self.memory.start()
        self._memory_thread = threading.Thread(
            target=self.memory.run, args=(self._stop,), name="nacrad-memory", daemon=True
        )
        self._memory_thread.start()

    def _spool_dir(self) -> str:
        """Where proxied uploads spool (``TMPDIR``), checked once at start: one that cannot take a
        file is named in a warning now, as each such upload's ``spool_failed`` refusal names it."""
        spool_dir = upload_spool_dir()
        error = check_spool_dir(spool_dir)
        if error is not None:
            log.warning(
                "proxied uploads cannot spool in %s (nacrad's TMPDIR): %s; uploads over %d MiB through "
                "nacrad will fail (unavailable, spool_failed) until it is a directory nacrad's user can "
                "write, or TMPDIR names one",
                spool_dir,
                error.strerror or type(error).__name__,
                SPOOL_MEMORY_BYTES >> 20,
            )
        return spool_dir

    def _build_server(self) -> uvicorn.Server:
        """The HTTP server: plain HTTP on ``server.host:server.port`` (nacrad serves no TLS; remote
        workers and agents reach it through a TLS reverse proxy, README: Security notes), with
        uvicorn's ``limit_concurrency`` from ``server.limit_concurrency`` (unset: no cap)."""
        mounts = self._mounts if self._mounts is not None else build_mounts(self.plane)
        app = create_app(self.plane, mounts=mounts, spool_dir=self._spool_dir())
        server_cfg = uvicorn.Config(
            app,
            host=self.config.server.host,
            port=self.config.server.port,
            log_level=self.config.log_level.lower(),
            lifespan="on",
            access_log=False,
            timeout_graceful_shutdown=self.config.server.shutdown_timeout_s,
            limit_concurrency=self.config.server.limit_concurrency,
        )
        server = _Server(server_cfg)
        server.on_exit = self.plane.db.begin_shutdown
        return server

    # ------------------------------------------------------------------------------ lifecycle

    def _prepare(self) -> uvicorn.Server:
        self._check_pid_file()
        self.plane.start()
        self.pid_file.write_text(f"{os.getpid()}\n")
        self._stop.clear()
        self._watchdog = threading.Thread(target=self._watch_loop, name="nacrad-watchdog", daemon=True)
        self._watchdog.start()
        self._sweeper = threading.Thread(target=self._sweep_loop, name="nacrad-sweeper", daemon=True)
        self._sweeper.start()
        self._server = self._build_server()
        # Tracing starts once the app is built, so building it (the MCP tool registration) is not
        # traced (at 25 frames a soak saw nacrad take 16-17 s to start, against about 3 s).
        self._start_memory_diagnostics()
        return self._server

    def run(self) -> None:
        """Serve in the calling thread until interrupted."""
        server = self._prepare()
        try:
            server.run()
        finally:
            self.shutdown()

    def start_background(self, timeout_s: float = 10.0) -> None:
        """Serve in a background thread (tests, embedded use); returns once the server listens."""
        server = self._prepare()
        self._thread = threading.Thread(target=server.run, name="nacrad-http", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not server.started and time.monotonic() < deadline and self._thread.is_alive():
            time.sleep(0.02)
        if not server.started:
            self.shutdown()
            raise RuntimeError("nacrad did not start listening in time")

    def shutdown(self) -> None:
        self._stop.set()
        self.plane.db.begin_shutdown()  # open long-polls answer now
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10)
        if self._sweeper is not None:
            self._sweeper.join(timeout=5)
        if self._watchdog is not None:
            self._watchdog.join(timeout=5)
        if self._memory_thread is not None:
            self._memory_thread.join(timeout=30)  # a report in progress takes its snapshot first
            self._memory_thread = None
        if self.memory is not None:
            self.memory.stop()
            self.memory = None
        try:
            if self.pid_file.exists() and self.pid_file.read_text().strip() == str(os.getpid()):
                self.pid_file.unlink()
        except OSError:
            pass
        self.plane.record_stopped()  # last: the next restart knows this outage exactly
        self.plane.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nacrad", description="Nacra control plane daemon")
    parser.add_argument("--home", help="Nacra home directory (default: $NACRA_HOME or ~/.nacra)")
    parser.add_argument("--host", help="bind address (default: server.host, 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default: server.port, 7733)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--version", action="version", version=f"nacrad {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run nacrad in the foreground. Returns the process exit code."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        cfg = load_config(args.home)
    except InvalidConfig as exc:  # one line per problem, no traceback (round 10, C35)
        first, _, rest = exc.message.partition("\n")
        sys.stderr.write(
            "".join([f"nacrad: error: {first}\n", *(f"  {line}\n" for line in rest.splitlines())])
        )
        return 2
    overrides = {k: v for k, v in {"host": args.host, "port": args.port}.items() if v is not None}
    cfg = cfg.model_copy(
        update={
            "server": cfg.server.model_copy(update=overrides),
            "log_level": args.log_level or cfg.log_level,
        }
    )
    logging.basicConfig(
        level=getattr(logging, cfg.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log.info("nacrad %s on %s:%s (home %s)", __version__, cfg.server.host, cfg.server.port, cfg.home)
    if address_in_use(cfg.server.host, cfg.server.port):
        log.error(
            "%s:%s is already in use (another nacrad?); stop it or choose another --port",
            cfg.server.host,
            cfg.server.port,
        )
        return EXIT_ADDRESS_IN_USE
    try:
        Daemon(cfg).run()
    except NacraError as exc:  # a disk error opening the database at start, among others: one line
        fix = exc.details.get("fix")
        log.error("%s%s", exc.message, f"; fix: {fix}" if fix else "")
        return EXIT_UNAVAILABLE if isinstance(exc, Unavailable) else 1
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive stop
        return 0
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
