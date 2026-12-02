"""``nacra worker`` entry point: :func:`run_worker` (called by the CLI with a ``WorkerAPI`` client).

The store's scrubber and bundle builder are looked up by name on the ``nacra.store`` package
(``create_scrubber(cfg)``, ``create_bundle_builder(cfg)``), so the worker never imports the store's
internals. The worker's own API token, when configured, is added as a scrubber canary: if it ever
showed up in a trial's output, that bundle would be quarantined instead of uploaded.

Trials run as the worker's OS user, so the worker protects its own token from them:

* the process is made non-dumpable (:func:`harden_process`, Linux ``PR_SET_DUMPABLE``), so a program
  it starts cannot read its memory or ``/proc/<pid>/environ`` even though it runs as the same user;
* ``NACRA_TOKEN`` is removed from the process environment once read (pass the token with
  ``nacra worker --token-file`` instead, a 0600 file).

That does not stop a trial from reading files the worker's user can read (token files, credential
sources) or the environment of another trial's program (an injected account credential): run
command trials under ``worker.command_sandbox`` or give the worker its own OS user. The worker scrubs
each bundle for the credentials of every trial it ran meanwhile too
(:meth:`~nacra.worker.credentials.LocalCredentialBroker.canaries_all`).

Trial processes must not outlive their trial (:mod:`nacra.adapters.process`): each trial leader runs
in its own session, as a subreaper with a parent-death ``SIGKILL``; the worker process itself
becomes a child subreaper (:func:`~nacra.adapters.process.become_subreaper`), so what survives a
leader is re-parented to the worker and killed when its attempt ends; and every attempt records
its processes in ``<work_dir>/trials/<trial>/a<n>/procs.json``, which the next worker on the work dir
uses to kill what a crash left running.
"""

from __future__ import annotations

import importlib
import logging
import os
import stat
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import SecretStr

from nacra.adapters.process import become_subreaper
from nacra.core.config import NacraConfig
from nacra.core.errors import Conflict, InvalidRequest, NacraError, Unavailable
from nacra.core.interfaces import BundleBuilder, Scrubber, WorkerAPI
from nacra.core.secrets import Canary
from nacra.core.text import escape_unsafe
from nacra.worker.loop import WORK_DIR_BUSY, Worker

__all__ = ["configure_logging", "harden_process", "run_worker"]

log = logging.getLogger("nacra.worker")

EXIT_OK = 0
EXIT_TOKEN_REFUSED = 1  # the worker stopped by itself: its token was refused, or it cannot read assignments
EXIT_WORK_DIR_BUSY = 2
# the control plane refused the registration with a conflict (a host name another user holds): the
# CLI's code for a Nacra error, as for every other refusal the worker meets
EXIT_REGISTRATION_REFUSED = 1
# The CLI's exit code for an ``unavailable`` error: the worker could not register because its TLS
# setup refuses the control plane's certificate (a configuration error, not retried; the error and its
# fix are printed). A service manager should not restart on it without a fix (systemd:
# RestartPreventExitStatus=3, or Restart=on-failure with a long RestartSec).
EXIT_UNAVAILABLE = 3
_PR_SET_DUMPABLE = 4
REGISTER_RETRY_INITIAL_S = 1.0
REGISTER_RETRY_MAX_S = 30.0
"""Backoff of the start-up registration while the control plane cannot be reached (doubling)."""


def _refusal_text(what: str, exc: NacraError) -> str:
    """One log line for a refusal: ``what``, the error's code and message, then its details as the
    CLI's ``echo_error`` shows them (``current``, ``expected``, ..., the ``fix`` last), each escaped
    onto the line (a detail can quote a name another principal chose)."""
    details = [(k, v) for k, v in exc.details.items() if k != "fix" and v not in (None, [], {}, "")]
    if exc.details.get("fix"):
        details.append(("fix", exc.details["fix"]))
    parts = [f"{what}: {exc.code}: {exc.message}", *(f"{key}: {value}" for key, value in details)]
    return escape_unsafe("; ".join(parts), allow="")


def _certificate_refused(exc: Unavailable) -> bool:
    """Whether ``exc`` is a TLS handshake that failed because the control plane's certificate did not
    verify: a configuration error of this host (trust its CA), which waiting does not fix."""
    from nacra.control.client import TLS_TRUST_FIX

    return exc.details.get("reason") == "tls" and exc.details.get("fix") == TLS_TRUST_FIX


def _start(worker: Worker, *, sleep: Callable[[float], bool]) -> Any:
    """``worker.start()``: ``worker.prepare()`` once, then ``worker.register()``, retried with a
    capped backoff while the control plane cannot be reached or answers ``unavailable`` (a transport
    error, a TLS or protocol mismatch at a proxy, nacrad restarting). A certificate that does not
    verify is raised at once (the CLI prints it with the fix, exit code 3). ``sleep(s)`` waits and
    returns True when the worker was told to stop meanwhile; the host is then ``None``. Before
    (round 9, C28) the first such error ended the worker within seconds."""
    delay = REGISTER_RETRY_INITIAL_S
    worker.prepare()
    while True:
        try:
            return worker.register()
        except Unavailable as exc:
            if _certificate_refused(exc):
                raise
            log.warning(
                "cannot register with the control plane (%s); retrying in %.0fs",
                escape_unsafe(f"{exc.code}: {exc.message}", allow=""),
                delay,
            )
        if sleep(delay):
            return None
        delay = min(delay * 2, REGISTER_RETRY_MAX_S)


def harden_process() -> bool:
    """Make this process non-dumpable (Linux ``prctl(PR_SET_DUMPABLE, 0)``): processes of the same
    OS user, such as the trials this worker starts, can then no longer read its memory or its
    ``/proc/<pid>/environ``. Returns whether it took effect (``False`` off Linux)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return int(libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)) == 0
    except (OSError, AttributeError):
        return False


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str) -> None:
    """Log to stderr with timestamps at ``level`` (``config.yaml`` ``log_level``), as nacrad does.
    A process that configured logging already keeps its handlers; only the level is applied. The
    HTTP stack (httpx, httpcore) logs only warnings unless ``level`` is DEBUG, and never a URL's
    query string: every lease poll and heartbeat would be a line, and presigned upload URLs carry
    their signature (:func:`nacra.control.client.quiet_http_logging`)."""
    from nacra.control.client import quiet_http_logging

    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=getattr(logging, level, logging.INFO), format=LOG_FORMAT)
    else:
        root.setLevel(getattr(logging, level, logging.INFO))
    quiet_http_logging(level)


def _store_factory(name: str) -> Callable[[NacraConfig], Any]:
    try:
        factory = getattr(importlib.import_module("nacra.store"), name)
    except (ImportError, AttributeError) as exc:
        raise InvalidRequest(
            f"nacra.store.{name} is not available; the worker needs the store module"
        ) from exc
    if not callable(factory):
        raise InvalidRequest(f"nacra.store.{name} is not callable")
    return factory


def _token_canaries(cfg: NacraConfig, environ: Mapping[str, str] | None) -> list[Canary]:
    token: SecretStr | None = cfg.client.read_token(environ)
    if token is None or len(token.get_secret_value()) < 8:
        return []
    return [Canary(name="worker:api-token", value=token)]


def _protect_token(cfg: NacraConfig) -> None:
    """Drop ``NACRA_TOKEN`` from this process's environment and warn about a loose token file."""
    if os.environ.pop("NACRA_TOKEN", None) is not None:
        log.warning(
            "the worker token came from NACRA_TOKEN; prefer `nacra worker --token-file <0600 file>` "
            "so it never sits in an environment"
        )
    path = cfg.client.token_file
    try:
        mode = path.stat().st_mode if path is not None else None
    except OSError:
        mode = None
    if mode is not None and mode & (stat.S_IRWXG | stat.S_IRWXO):
        log.warning("token file %s is readable by other users; chmod 600 it", path)


def run_worker(
    cfg: NacraConfig,
    api: WorkerAPI,
    *,
    scrubber: Scrubber | None = None,
    bundler: BundleBuilder | None = None,
    environ: Mapping[str, str] | None = None,
    max_trials: int | None = None,
    harbor_executable: str | None = None,
    container_runtimes: Sequence[str] | None = None,
    harden: bool = True,
    setup_logging: bool | None = None,
    adopt_orphans: bool | None = None,
) -> int:
    """Run the worker in the foreground until SIGINT/SIGTERM (first signal drains, second cancels)
    or until ``max_trials`` trials were processed. Returns the process exit code.

    ``environ`` stands in for the process environment (tests); without it the worker runs as the
    process itself: it drops ``NACRA_TOKEN`` from ``os.environ`` and (unless ``setup_logging`` or
    ``adopt_orphans`` say otherwise) logs to stderr with timestamps at ``cfg.log_level`` and becomes
    a child subreaper for the trial processes it starts. ``harden`` makes the process non-dumpable
    first."""
    as_process = environ is None
    if setup_logging if setup_logging is not None else as_process:
        configure_logging(cfg.log_level)
    adopt = adopt_orphans if adopt_orphans is not None else as_process
    if adopt and not become_subreaper() and sys.platform.startswith("linux"):
        log.warning("could not become a child subreaper; processes that outlive a trial leader may survive")
    if harden and not harden_process() and sys.platform.startswith("linux"):
        log.warning("could not make the worker non-dumpable; trials may read its memory")
    scrubber = scrubber if scrubber is not None else _store_factory("create_scrubber")(cfg)
    bundler = bundler if bundler is not None else _store_factory("create_bundle_builder")(cfg)
    canaries = _token_canaries(cfg, environ)
    if environ is None:
        _protect_token(cfg)
    worker = Worker.from_config(
        cfg,
        api,
        scrubber=scrubber,
        bundler=bundler,
        harbor_executable=harbor_executable,
        environ=environ,
        extra_canaries=canaries,
        container_runtimes=container_runtimes,
    )
    restore = (
        worker.install_signal_handlers() if threading.current_thread() is threading.main_thread() else None
    )
    try:
        try:
            host = _start(worker, sleep=worker.wait_stop)
        except Conflict as exc:
            if exc.details.get("reason") == WORK_DIR_BUSY:
                log.error("%s", exc.message)
                return EXIT_WORK_DIR_BUSY
            log.error("%s", _refusal_text("the control plane refused this host's registration", exc))
            return EXIT_REGISTRATION_REFUSED
        if host is None:
            log.info("the worker stopped before it registered")
            return EXIT_OK
        log.info(
            "worker %s joined %s as host %s: %d slot(s), work dir %s, adapters %s, command_allow %s",
            host.name,
            cfg.url,
            host.id,
            worker.options.slots,
            worker.work_dir,
            ", ".join(worker.adapters.kinds()),
            list(cfg.worker.command_allow) or "empty (command trials are refused)",
        )
        worker.run(max_trials=max_trials)
        if worker.fatal is None:
            worker.report_offline()  # a clean stop: the host is offline now, not after host_offline_s
    finally:
        worker.close()
        if restore is not None:
            restore()
    return EXIT_TOKEN_REFUSED if worker.fatal is not None else EXIT_OK
