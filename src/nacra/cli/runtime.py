"""Process wiring of the CLI: where a ``ControlAPI``/``WorkerAPI``, the daemon and the worker loop come from.

The CLI talks to the control plane only through ``ControlAPI``/``WorkerAPI``. :class:`DefaultRuntime`
resolves the concrete pieces lazily from the modules that own them, so ``nacra --help`` and the MCP
shim stay fast and the CLI can be tested with a fake runtime:

=====================  =====================================================================
``control()``          ``nacra.control.client.HttpControlClient(url, token, session, harness, home_id)``
                       (``resend_fix``: the CLI's advice; the MCP shim sets the agents' one;
                       ``log_mutation_notes=False``: a mutation's warnings are printed, not logged)
``worker_api()``       the same client (it implements ``WorkerAPI``) with the worker token
``serve()``            ``nacra.control.daemon.main(argv)`` (the ``nacrad`` entry point)
``run_worker()``       ``nacra.worker.run_worker(cfg, api) -> int`` (the worker loop)
``bootstrap()``        ``nacra.control.plane.ControlPlane(cfg).bootstrap(user, display_name)``
``recover_owner()``    ``nacra.control.plane.ControlPlane(cfg).recover_owner(user)``
``revoke_token()``     ``ControlPlane(cfg).api(holder).token_revoke(id, force=True)`` (an owner
                       token ``init`` minted but could not write to its ``--token-file``)
=====================  =====================================================================

:func:`check_home` (``nacra.control.db.check_home_format``) runs before ``init`` and ``up`` create
anything in the home.

The API token is read only through ``ClientConfig.read_token`` (``NACRA_TOKEN`` or
``client.token_file``) and is never printed or logged. A ``NACRA_TOKEN`` that is set but empty raises
``EmptyTokenVariable`` there, and one with whitespace or a control character inside, or an empty
token file, ``TokenSourceError``, before any client exists; the root group turns both into exit code 2.
"""

from __future__ import annotations

import importlib
import os
import socket
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from nacra.core.api import TokenIssued
from nacra.core.config import NacraConfig
from nacra.core.errors import Conflict, Unauthorized
from nacra.core.ids import make_op_id
from nacra.core.interfaces import ControlAPI, WorkerAPI
from nacra.core.models import Principal, TokenInfo

__all__ = ["DefaultRuntime", "MissingComponent", "Runtime", "check_home"]


class MissingComponent(RuntimeError):
    """A module this command needs does not provide its entry point (yet)."""


class Runtime(Protocol):
    def control(
        self, cfg: NacraConfig, *, session: str | None = None, harness: str | None = None
    ) -> ControlAPI: ...

    def worker_api(self, cfg: NacraConfig) -> WorkerAPI: ...

    def serve(self, cfg: NacraConfig) -> int:
        """Run nacrad in the foreground with ``cfg`` (home, host, port); returns the exit code."""
        ...

    def run_worker(self, cfg: NacraConfig, api: WorkerAPI) -> int:
        """Run the worker loop in the foreground until interrupted; returns the exit code."""
        ...

    def bootstrap(self, cfg: NacraConfig, *, user: str, display_name: str) -> TokenIssued:
        """Create the database, the first (owner) user and its first token on a fresh home."""
        ...

    def recover_owner(self, cfg: NacraConfig, *, user: str) -> TokenIssued:
        """Mint a new owner token for an existing owner user (in-process on the control host)."""
        ...

    def revoke_token(self, cfg: NacraConfig, *, token: TokenInfo) -> None:
        """Revoke a token that was just minted in-process and could not be saved (on the control
        host, like ``bootstrap``), so no owner token whose value nobody has stays active."""
        ...


def _resolve(module: str, attr: str) -> Callable[..., Any]:
    try:
        target = getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as exc:
        raise MissingComponent(f"{module}.{attr} is not available in this installation") from exc
    if not callable(target):
        raise MissingComponent(f"{module}.{attr} is not callable")
    return target


def _home_format_conflict(exc: RuntimeError) -> Conflict | None:
    """``nacra.control.db.HomeFormatError`` (it carries the format it found and the one this
    version reads) as the CLI's ``conflict`` error with ``reason: home_format``."""
    found = getattr(exc, "found", None)
    if not isinstance(found, int):
        return None
    expected = getattr(exc, "expected", None)
    if isinstance(expected, int) and found > expected:
        fix = "run the Nacra version that created this home, or upgrade this installation"
    else:
        fix = (
            "export what you need with the version that created the home, then move the home aside (or "
            "point --home / NACRA_HOME at a new directory) and run `nacra init`"
        )
    return Conflict(str(exc), reason="home_format", current=found, expected=expected, fix=fix)


def check_home(cfg: NacraConfig) -> None:
    """Refuse a home of another format before ``init``/``up`` create anything in it, and before
    ``serve`` prints the hookup (reads only)."""
    check = _resolve("nacra.control.db", "check_home_format")
    try:
        check(cfg.db_path)
    except RuntimeError as exc:
        conflict = _home_format_conflict(exc)
        if conflict is None:
            raise
        raise conflict from None


def _open_plane(cfg: NacraConfig) -> Any:
    """An in-process control plane on this home; a home of another format is a ``conflict`` error
    (``reason: home_format``) that says what to do, not a traceback."""
    plane_cls = _resolve("nacra.control.plane", "ControlPlane")
    try:
        return plane_cls(cfg)
    except RuntimeError as exc:
        conflict = _home_format_conflict(exc)
        if conflict is None:
            raise
        raise conflict from None


_LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")
STARTING_WAIT_S = 5.0  # a local nacrad that may be starting (`nacra serve &` just ran)
STARTED_WAIT_S = 20.0  # this home's nacrad is alive (pid file) but not listening yet


def _nacrad_alive(cfg: NacraConfig) -> bool:
    try:
        pid = int((cfg.run_dir / "nacrad.pid").read_text().strip())
    except (OSError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_local_server(
    cfg: NacraConfig,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Commands typed right after ``nacra serve &`` (the README quick start) wait for the local
    nacrad to accept connections instead of failing: a few seconds when it may be starting, longer
    while this home's nacrad is alive (``run/nacrad.pid``) but not listening yet. A remote URL, or a
    local server that is not starting, fails as usual."""
    parts = urlsplit(cfg.url)
    host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
    if host is None or host not in _LOOPBACK:
        return
    start = clock()
    noted = False
    while True:
        try:
            socket.create_connection((host, port), timeout=1).close()
            return
        except OSError:
            pass
        waited = clock() - start
        if waited >= (STARTED_WAIT_S if _nacrad_alive(cfg) else STARTING_WAIT_S):
            return  # the request reports the connection error itself
        if not noted and waited >= 0.5:
            print(f"waiting for nacrad at {host}:{port} ...", file=sys.stderr, flush=True)
            noted = True
        sleep(0.2)


def config_token_line(cfg: NacraConfig, token_file: Path) -> str:
    """The ``config.yaml`` line that points the CLI at ``token_file``: relative to the home when it
    lies there (relative paths in config.yaml are), else absolute."""
    path = token_file.expanduser().absolute()
    try:
        shown = str(path.relative_to(cfg.home))
    except ValueError:
        shown = str(path)
    return f"client: {{token_file: {shown}}}"


def no_token_fix(cfg: NacraConfig) -> str:
    """The CLI's fix for a command run without a token (never the HTTP wording of the server's
    ``unauthorized``): a ``client.token_file`` that names a missing file says so; a token file in
    the home named ``owner.token`` (what the quick start's ``init --token-file`` writes) gets the
    config line to paste; otherwise the two places a token can come from, and how to get a token:
    on a home that has users already (its database exists), which ``nacra init`` refuses, an owner
    without one mints a new one with ``init --recover-owner``; else ``init`` writes the first."""
    config = cfg.home / "config.yaml"
    named = cfg.client.token_file
    if named is not None and not named.is_file():
        return (
            f"client.token_file in {config} names {named}, which does not exist: point it at the file "
            "that holds your token, or set NACRA_TOKEN"
        )
    owner = cfg.home / "owner.token"  # the quick start's file (a worker.token there is not yours)
    if owner.is_file():
        return f"add `{config_token_line(cfg, owner)}` to {config}, or set NACRA_TOKEN to the token"
    where = (
        f"set NACRA_TOKEN to your token, or name the file that holds it in {config} "
        "(`client: {token_file: <file>}`)"
    )
    if has_users(cfg):
        return (
            f"{where}; this home has users already, so `nacra init` makes no first token: an owner who "
            "lost theirs mints a new one on this host with `nacra init --recover-owner <owner> "
            "--token-file <new file>`, anyone else asks an owner (`nacra token create`)"
        )
    return f"{where}; `nacra init --token-file <file>` writes the first one"


def has_users(cfg: NacraConfig) -> bool:
    """Whether this home was initialized (``nacra init`` made its database and first user), which
    ``init`` then refuses: the CLI's token advice names ``init --recover-owner`` instead."""
    return cfg.db_path.is_file()


def _home_id(cfg: NacraConfig) -> str | None:
    """The id of this home (``meta.home_id`` of its database), when the database is on this host
    and readable; ``None`` otherwise (a CLI on another host than its home, a home not initialized)."""
    try:
        read = _resolve("nacra.control.db", "read_home_id")
    except MissingComponent:
        return None
    home_id = read(cfg.db_path)
    return home_id if isinstance(home_id, str) else None


class DefaultRuntime:
    """Wiring to the real control plane, daemon and worker."""

    def _client(self, cfg: NacraConfig, session: str | None, harness: str | None, **options: Any) -> Any:
        token = cfg.client.read_token()
        if token is None:
            first = "" if has_users(cfg) else " (`nacra init` issues the first token)"
            raise Unauthorized(
                f"no API token: set NACRA_TOKEN or client.token_file in config.yaml{first}",
                fix=no_token_fix(cfg),
            )
        client_cls = _resolve("nacra.control.client", "HttpControlClient")
        wait_for_local_server(cfg)
        home_id = _home_id(cfg)
        if home_id is not None:  # a 401 from the nacrad of another home says so
            options = {**options, "home_id": home_id}
        return client_cls(cfg.url, token.get_secret_value(), session=session, harness=harness, **options)

    def control(
        self, cfg: NacraConfig, *, session: str | None = None, harness: str | None = None
    ) -> ControlAPI:
        # a mutation sent without an answer: check brief, or run the same command again (the MCP
        # shim gives agents its own wording)
        try:
            fix = getattr(importlib.import_module("nacra.control.client"), "CLI_RESEND_FIX", None)
        except ImportError:  # reported as a missing component by _client
            fix = None
        # the CLI and the MCP shim show a mutation's warnings: a note there is not logged as well
        options: dict[str, Any] = {"log_mutation_notes": False}
        if isinstance(fix, str):
            options["resend_fix"] = fix
        client: ControlAPI = self._client(cfg, session, harness, **options)
        return client

    def worker_api(self, cfg: NacraConfig) -> WorkerAPI:
        # no resend advice: the worker retries with the same op_id itself
        client: WorkerAPI = self._client(cfg, None, None, upload_stall_s=cfg.worker.upload_stall_s)
        return client

    def serve(self, cfg: NacraConfig) -> int:
        daemon_main = _resolve("nacra.control.daemon", "main")
        # nacrad reads its configuration itself; hand it ours through the documented overrides.
        os.environ["NACRA_HOME"] = str(cfg.home)
        os.environ["NACRA_HOST"] = cfg.server.host
        os.environ["NACRA_PORT"] = str(cfg.server.port)
        return int(daemon_main([]))

    def run_worker(self, cfg: NacraConfig, api: WorkerAPI) -> int:
        return int(_resolve("nacra.worker", "run_worker")(cfg, api))

    def bootstrap(self, cfg: NacraConfig, *, user: str, display_name: str) -> TokenIssued:
        # In-process on a fresh home: there is no token yet to authenticate an HTTP call with.
        plane = _open_plane(cfg)
        try:
            issued: TokenIssued = plane.bootstrap(user, display_name)
        finally:
            plane.close()
        return issued

    def recover_owner(self, cfg: NacraConfig, *, user: str) -> TokenIssued:
        # In-process like bootstrap: file access to the home is the root of trust, no token is needed.
        plane = _open_plane(cfg)
        try:
            issued: TokenIssued = plane.recover_owner(user)
        finally:
            plane.close()
        return issued

    def revoke_token(self, cfg: NacraConfig, *, token: TokenInfo) -> None:
        # In-process like bootstrap: the holder of the token revokes it (recorded as token.revoked).
        plane = _open_plane(cfg)
        try:
            holder = Principal(user=token.user, role=token.role, token_id=token.id)
            op_id = make_op_id("token.revoke", token.id, "unsaved")
            plane.api(holder).token_revoke(token.id, op_id=op_id, force=True)
        finally:
            plane.close()
