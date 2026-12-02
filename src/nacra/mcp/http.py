"""The MCP endpoint served by ``nacrad`` at ``/mcp`` (streamable HTTP, bearer token).

The control plane builds it with :func:`create_http_app` (looked up by ``nacra.control.wiring``) and
mounts it at ``/mcp``. It also works as a route (``app.router.routes.extend(mcp.routes())``) or
standalone (``uvicorn.run(mcp.starlette_app())``, used by the tests).

Every HTTP request (POST, the GET event stream and DELETE) must carry ``Authorization: Bearer
<token>``; the token is validated through the provider (``whoami``) before the request reaches the MCP
transport, so a bad token is an HTTP 401 with the Nacra error body (and the reason in
``WWW-Authenticate: Bearer error_description=...``) rather than a protocol error. Other refusals
there (a malformed ``X-Nacra-Session`` or ``X-Nacra-Harness`` header, a session of another token,
a human token where ``control.mcp_require_sub_token`` is set) answer the request's JSON-RPC id with the
Nacra error wire form, as an oversized request is answered below, since MCP clients show a JSON-RPC
error but not an HTTP error body; a request without a readable id gets the HTTP status (422, 403).
Each tool call then resolves its own ``ControlAPI`` from the same headers (see :mod:`nacra.mcp.caller`).

A request whose ``Mcp-Session-Id`` the SDK's session manager does not know (sessions live in memory,
so a nacrad restart ends all of them) still gets the SDK's HTTP 404, which MCP clients answer by
opening a new session; its JSON-RPC error says why and how to reconnect (:data:`STALE_SESSION_FIX`,
also as the Nacra wire form under ``data``), instead of a bare "Session not found".

A request body larger than ``limits.request_max_bytes`` (the same setting as ``/v1``'s; 4 MiB by
default, :data:`MCP_REQUEST_MAX_BYTES`, the SDK's own default) is answered here, not by the SDK
(whose plain-text 413 clients report as an opaque JSON-RPC error): a ``tools/call`` gets a tool
error (the Nacra ``invalid`` wire form, naming the limit and the setting, with a ``fix``), another
method a JSON-RPC error carrying the same wire form, and a body whose JSON-RPC id is not in its first
64 KiB, before ``params``, a 413 with the wire form. A body that stops coming is answered the same
way with the ``timeout`` wire form (HTTP 408 without a readable id, and ``Connection: close``): no
bytes for ``limits.request_body_timeout_s`` (30 s), or not complete after
``limits.request_body_total_s`` (120 s), as on ``/v1``. The SDK parses the JSON-RPC message on the
event loop (``/v1`` parses in a worker thread), so a large in-limit body holds every other request
while it is parsed: lower ``limits.request_max_bytes`` on a small or shared control host.

Sessions are bounded (round 8, resource bounds with safe defaults, all in ``limits``): one token
keeps at most ``limits.mcp_sessions_per_token`` (16) sessions; when it opens one more, its least
recently used session is ended, and a later request with that id gets the reconnect answer above,
saying why. Other tokens' sessions are never touched by that bound. At most
``limits.mcp_sessions_max`` (1000) sessions are open in all. Past it, a caller whose user holds at
least as many sessions as any other user ends that user's own least recently used one; otherwise
the least recently used session of the user holding the most (over all their tokens) is ended. A
new session is refused with 503 (the ``unavailable`` wire form, saying how many the caller's user
holds) only when no room can be made (sessions being opened, not yet answered, cannot be ended).
Admission is decided at once, before any ``await``, so parallel initializes cannot all take the last
place; the SDK's own ``max_sessions`` is a backstop above the bound and never answers. A session with
a request in flight (a long ``events_wait``) is in use: the least recently used idle session is
ended before it, and when it must end anyway its request still gets its own answer before the
transport is closed. A session with no request for ``limits.mcp_session_idle_s`` (30 min) ends; one
that had no request after its initialize ends once it is ``limits.mcp_session_unused_s`` (120 s)
old, checked whenever a session is opened.

A session answers only the token that opened it: a request with another token's ``Mcp-Session-Id``
gets the same 404 as an unknown session and does not count as a use of it. The SDK's session
loggers are set to WARNING (unless the host configured them), since they log session ids at INFO.

The SDK's session manager must run for the lifetime of the server. A host should enter
:meth:`McpHttpApp.lifespan` in its own lifespan; when nothing does (``Mount`` does not forward lifespan
events to sub-apps), the endpoint starts it on the first request in a background task of the server's
event loop, which ends when the loop shuts down.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

import anyio
import anyio.to_thread
from mcp.server.mcpserver import MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE, TransportSecuritySettings
from pydantic import SecretStr
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute, Route
from starlette.types import Message, Receive, Scope, Send

from nacra.core.api import Mutation
from nacra.core.config import LimitConfig, NacraConfig, ServerConfig
from nacra.core.errors import (
    InvalidRequest,
    NacraError,
    PolicyDenied,
    RequestTimeout,
    Unauthorized,
    Unavailable,
)
from nacra.core.ids import default_session_id
from nacra.core.interfaces import ControlAPI
from nacra.core.models import Principal
from nacra.mcp.caller import REQUEST_BINDING, ApiProvider, Binding, Caller, caller_from_headers
from nacra.mcp.hookup import MCP_PATH
from nacra.mcp.results import error_result
from nacra.mcp.server import build_server

__all__ = [
    "HUMAN_TOKEN_WARNING",
    "MCP_PATH",
    "MCP_REQUEST_MAX_BYTES",
    "STALE_SESSION_FIX",
    "SUB_TOKEN_RULE",
    "McpHttpApp",
    "PrincipalBinder",
    "create_http_app",
    "plane_provider",
    "transport_security_for",
]

logger = logging.getLogger("nacra.mcp")

MCP_REQUEST_MAX_BYTES: int = DEFAULT_MAX_REQUEST_BODY_SIZE
"""Largest MCP request body accepted at ``/mcp`` when no limits are given (4 MiB, the SDK's default,
also the default of ``limits.request_max_bytes``, which nacrad's ``/mcp`` follows)."""

STALE_SESSION_FIX = (
    "reconnect: open a new MCP session (initialize without Mcp-Session-Id) with the same token; your "
    "agent session, leases, workspaces and op_id replays stay; a harness that does not reconnect by "
    "itself can use the stdio shim (nacra mcp), which survives a nacrad restart"
)
"""The ``fix`` of the answer to a request whose ``Mcp-Session-Id`` the server does not know."""

_STALE_SESSION_MESSAGE = (
    "Session not found: this MCP session is unknown to nacrad (it restarted, or the session ended)"
)

_HEAD_BYTES = 64 << 10  # an oversized body is read this far to find its JSON-RPC id and method
_DRAIN_MAX_FACTOR = 4  # and read on (not kept) up to this many times the limit before answering
_RPC_ID = re.compile(r'"id"\s*:\s*(-?\d{1,18}|"(?:[^"\\]|\\.){0,200}")')
_RPC_METHOD = re.compile(r'"method"\s*:\s*"([^"\\]{1,100})"')
_RPC_PARAMS = re.compile(r'"params"\s*:')

_LOOPBACK = ("127.0.0.1", "localhost", "::1")
_WILDCARD = ("0.0.0.0", "::", "")  # noqa: S104 (bind addresses we recognise, not ones we bind)


def _host_patterns(host: str, scheme: str = "http") -> tuple[list[str], list[str]]:
    bracketed = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return [bracketed, f"{bracketed}:*"], [f"{scheme}://{bracketed}", f"{scheme}://{bracketed}:*"]


def transport_security_for(server: ServerConfig) -> TransportSecuritySettings:
    """DNS-rebinding protection for the configured bind address and public URL.

    Loopback names are always allowed. A wildcard bind (``0.0.0.0`` / ``::``) without a
    ``public_url`` cannot know its Host names, so Host/Origin checks are off in that case (bearer
    authentication still applies to every request).
    """
    hosts: list[str] = []
    origins: list[str] = []
    for name in _LOOPBACK:
        h, o = _host_patterns(name)
        hosts += h
        origins += o
    if server.host not in _LOOPBACK and server.host not in _WILDCARD:
        h, o = _host_patterns(server.host)
        hosts += h
        origins += o
    if server.public_url:
        parts = urlsplit(server.public_url)
        if parts.hostname:
            h, o = _host_patterns(parts.hostname, parts.scheme or "https")
            hosts += [*h, parts.netloc]
            origins += [*o, f"{parts.scheme}://{parts.netloc}"]
    elif server.host in _WILDCARD:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(dict.fromkeys(hosts)),
        allowed_origins=list(dict.fromkeys(origins)),
    )


class McpHttpApp:
    """ASGI endpoint for MCP over streamable HTTP with bearer-token authentication (path-agnostic)."""

    def __init__(
        self,
        provider: ApiProvider,
        *,
        limits: LimitConfig | None = None,
        security: TransportSecuritySettings | None = None,
        path: str = MCP_PATH,
        json_response: bool = False,
        stateless: bool = False,
        log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "WARNING",
        max_request_bytes: int | None = None,
    ) -> None:
        """``max_request_bytes``: the largest request body read (default: ``limits.request_max_bytes``,
        or :data:`MCP_REQUEST_MAX_BYTES` without ``limits``); ``limits`` also gives the body's time
        bounds (``request_body_timeout_s``, ``request_body_total_s``)."""
        bounds = limits or LimitConfig()
        self.limits = bounds
        if max_request_bytes is None:
            max_request_bytes = limits.request_max_bytes if limits is not None else MCP_REQUEST_MAX_BYTES
        self.path = path
        self.max_request_bytes = max_request_bytes
        self.body_timeout_s = bounds.request_body_timeout_s
        self.body_total_s = bounds.request_body_total_s
        self._provider = provider
        self.server: MCPServer = build_server(provider, limits=limits, log_level=log_level)
        # Creates the SDK's session manager; we serve its ASGI handler behind our own auth check.
        self.server.streamable_http_app(
            streamable_http_path=path,
            json_response=json_response,
            stateless_http=stateless,
            transport_security=security or transport_security_for(ServerConfig()),
            max_request_body_size=max_request_bytes,
            session_idle_timeout=bounds.mcp_session_idle_s,
            # Nacra admits sessions itself (``_open_session``); the SDK's own bound is only a
            # backstop above it, so its raw 503 is never the answer.
            max_sessions=bounds.mcp_sessions_max + _SDK_SESSIONS_HEADROOM,
        )
        _quiet_sdk_session_logs()
        self._stateless = stateless
        self._sessions = _SessionBook(bounds.mcp_sessions_per_token, bounds.mcp_session_unused_s)
        self._endpoint = StreamableHTTPASGIApp(self.server.session_manager)
        self._ending: dict[str, Any] = {}  # ended sessions whose transport waits for a request in flight
        self._running = False
        self._start_lock = asyncio.Lock()
        self._background: asyncio.Task[None] | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            raise RuntimeError(f"McpHttpApp handles HTTP requests only, not {scope['type']!r}")
        headers = Headers(scope=scope)
        refused, owner, binding = await self._authenticate(headers)
        if refused is not None or binding is None:
            response = await self._refusal(refused or NacraError("internal error"), scope, receive)
            await response(scope, receive, send)
            return
        scope[REQUEST_BINDING] = binding  # the role gate and the tool call reuse it (r10 C06)
        head = b""
        if scope.get("method") == "POST":
            bounded = await self._bounded_body(scope, receive, send)
            if bounded is None:
                return
            receive, head = bounded
        await self._ensure_running()
        session_id = headers.get("mcp-session-id")
        if self._stateless:
            await self._endpoint(scope, receive, send)
        elif session_id is not None:
            await self._serve_session(session_id, owner, scope, receive, send)
        elif scope.get("method") == "POST":
            await self._open_session(owner, head, headers, scope, receive, send)
        else:
            await self._endpoint(scope, receive, send)

    # ---------------------------------------------------------------------------- session bounds

    def _live_sessions(self) -> dict[str, Any]:
        """The SDK's open sessions (id -> transport)."""
        live = getattr(self.server.session_manager, "_server_instances", None)
        return live if isinstance(live, dict) else {}

    async def _serve_session(
        self, session_id: str, owner: _Owner, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Serve a request on an open session. A session another token opened is answered as an
        unknown one (404), and is not touched. A POST counts as in flight on the session while it
        is served, so the session is not the one ended to make room while a long-poll waits."""
        opener = self._sessions.owner(session_id)
        if opener is not None and opener != owner.token:
            await _unknown_session()(scope, receive, send)
            return
        self._sessions.touch(session_id)
        send = _stale_session_hint(send, self._sessions.ended_why(session_id, owner.token))
        counted = opener is not None and scope.get("method") == "POST"
        if counted:
            self._sessions.begin(session_id)
        try:
            await self._endpoint(scope, receive, send)
        finally:
            if counted and not self._sessions.finish(session_id):
                self._sessions.touch(session_id)
                transport = self._ending.pop(session_id, None)
                if transport is not None:
                    await self._terminate(transport)

    async def _end_sessions(self, session_ids: Sequence[str]) -> None:
        """End open sessions as the SDK does when a client deletes one (the SDK has no public call
        for it): each is forgotten at once, so its id answers 404, and its transport terminated;
        with a request in flight, once that request is answered (so it gets its own answer, not an
        empty stream). Every one is dropped from the SDK's tables before the first transport is
        terminated, so no id the session book already forgot is still served while another's
        termination is awaited (round 9 review, C12)."""
        transports = [t for t in (self._forget_session(s) for s in session_ids) if t is not None]
        for transport in transports:
            await self._terminate(transport)

    def _forget_session(self, session_id: str) -> Any | None:
        """Drop ``session_id`` from the SDK's tables without awaiting: its transport, to terminate
        now, or ``None`` (not open, or a request in flight terminates it when answered)."""
        transport = self._live_sessions().pop(session_id, None)
        if transport is None:
            return None
        owners = getattr(self.server.session_manager, "_session_owners", None)
        if isinstance(owners, dict):
            owners.pop(session_id, None)
        if self._sessions.busy(session_id):
            self._ending[session_id] = transport
            return None
        return transport

    @staticmethod
    async def _terminate(transport: Any) -> None:
        if not transport.is_terminated:
            with anyio.CancelScope(shield=True):
                await transport.terminate()

    async def _open_session(
        self, owner: _Owner, head: bytes, headers: Headers, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Serve a request that opens a session within ``limits.mcp_sessions_per_token`` and
        ``limits.mcp_sessions_max``. Admission is decided at once, before any ``await`` (see
        :meth:`_SessionBook.admit`): a token at its bound ends its own least recently used session; at
        the total bound the caller's user ends its own least recently used one when it holds the
        most, else the user holding the most loses its least recently used one (tokens are free to
        mint, so a per-token bound alone does not stop one user from filling the total); a caller
        whose user holds fewer than the heaviest but no room can be made for is refused."""
        live = self._live_sessions()
        limit = self.limits.mcp_sessions_max
        stale = self._sessions.sweep(live.keys(), time.monotonic())
        ended, admitted = self._sessions.admit(owner.token, owner.user, limit)
        await self._end_sessions([*stale, *ended])
        if not admitted:
            held = self._sessions.held(owner.user)
            error = Unavailable(
                "mcp_sessions",
                f"{len(self._live_sessions())} MCP sessions are open, limits.mcp_sessions_max ({limit}), "
                f"and your user holds {held} of them: no new one can be opened until one ends",
                max_sessions=limit,
                held=held,
                fix="retry later (idle sessions end after limits.mcp_session_idle_s), close sessions "
                "you no longer use, or ask the control host's owner to raise limits.mcp_sessions_max",
            )
            await _answer(error, head, headers)(scope, receive, send)
            return
        released = False
        evicted: list[str] = []

        async def watch(message: Message) -> None:
            nonlocal released
            if message["type"] == "http.response.start" and not released:
                released = True
                self._sessions.release(owner.token, owner.user)
                if message.get("status", 500) < 400:
                    for key, value in message.get("headers", []):
                        session_id = value.decode("latin-1")
                        if key.lower() == b"mcp-session-id" and session_id in self._live_sessions():
                            evicted.extend(
                                self._sessions.add(owner.token, session_id, time.monotonic(), user=owner.user)
                            )
            await send(message)

        try:
            await self._endpoint(scope, receive, watch)
        finally:
            if not released:
                self._sessions.release(owner.token, owner.user)
            await self._end_sessions(evicted)

    async def _bounded_body(self, scope: Scope, receive: Receive, send: Send) -> tuple[Receive, bytes] | None:
        """The request body, read whole when it is at most ``max_request_bytes`` (then replayed to the
        SDK; with its first :data:`_HEAD_BYTES`); else ``None`` after answering the oversized request,
        or the one whose body stopped coming within the body time bounds (see the module docstring)."""
        limit = self.max_request_bytes
        declared = Headers(scope=scope).get("content-length")
        over = declared is not None and declared.isdigit() and int(declared) > limit
        body = bytearray()
        drained = received = 0
        trailing: list[Message] = []
        clock = _BodyClock(self.body_timeout_s, self.body_total_s)
        while True:
            try:
                message = await clock.next(receive)
            except _BodyTimedOut as late:  # the rest of the body is not read: the connection ends
                head = bytes(body[:_HEAD_BYTES])
                if over:
                    response = self._oversized(head, Headers(scope=scope), close=True)
                else:
                    response = _answer(clock.error(late, received), head, Headers(scope=scope), close=True)
                await response(scope, receive, send)
                return None
            if message["type"] != "http.request":
                trailing.append(message)
                break
            chunk = message.get("body", b"")
            received += len(chunk)
            more = bool(message.get("more_body", False))
            if not over and len(body) + len(chunk) > limit:
                over = True
            if over:  # keep the head; read the rest without keeping it, so the client sees the answer
                body.extend(chunk[: max(0, _HEAD_BYTES - len(body))])
                drained += len(chunk)
                if not more or drained > _DRAIN_MAX_FACTOR * limit:
                    break
                continue
            body.extend(chunk)
            if not more:
                break
        if over:
            response = self._oversized(bytes(body[:_HEAD_BYTES]), Headers(scope=scope))
            await response(scope, receive, send)
            return None
        replay: deque[Message] = deque(
            [{"type": "http.request", "body": bytes(body), "more_body": False}, *trailing]
        )

        async def replayed() -> Message:
            return replay.popleft() if replay else await receive()

        return replayed, bytes(body[:_HEAD_BYTES])

    def _oversized(self, head: bytes, headers: Headers, *, close: bool = False) -> JSONResponse:
        error = InvalidRequest(
            f"the MCP request body is larger than limits.request_max_bytes ({self.max_request_bytes} bytes)",
            max_bytes=self.max_request_bytes,
            fix="send less in one call: keep large data in task files and refer to it, and split long "
            "id lists over several calls; or ask the control host's owner to raise "
            "limits.request_max_bytes",
        )
        return _answer(error, head, headers, status=413, close=close)

    async def _authenticate(self, headers: Headers) -> tuple[NacraError | None, _Owner, Binding | None]:
        """Why the request is refused before it reaches the transport, if it is; whom its sessions
        are counted under: the token (its id, else a digest of the token) and the user; and the
        :class:`Binding` the rest of the request reuses (one authentication per request)."""
        try:
            caller = caller_from_headers(headers)  # also validates the session/harness headers
            token = caller.token
            if token is None:
                raise Unauthorized("missing 'Authorization: Bearer <token>' header")

            def bind() -> Binding:
                api = self._provider(caller)
                return Binding(caller, api, api.whoami())

            binding = await anyio.to_thread.run_sync(bind)
            principal = binding.principal
        except NacraError as exc:
            return exc, _Owner("", ""), None
        except Exception:
            logger.exception("MCP authentication failed unexpectedly")
            return NacraError("internal error"), _Owner("", ""), None
        token_id = getattr(principal, "token_id", None)
        if not (isinstance(token_id, str) and token_id):
            token_id = hashlib.sha256(token.get_secret_value().encode()).hexdigest()
        user = getattr(principal, "user", None)
        return (
            None,
            _Owner(token_id, user if isinstance(user, str) and user else f"token:{token_id}"),
            binding,
        )

    async def _refusal(self, error: NacraError, scope: Scope, receive: Receive) -> JSONResponse:
        """The answer to a refused request. A bad or missing token is a 401 with ``WWW-Authenticate``
        (what MCP clients act on). Any other refusal of a JSON-RPC request (a foreign or malformed
        ``X-Nacra-Session``, a human token where ``control.mcp_require_sub_token`` is set) answers its
        id, as an oversized request is answered: a ``tools/call`` gets a tool error, another method a
        JSON-RPC error with the wire form as ``data``, so the client shows the ``rule`` and ``fix``;
        without a readable id it stays an HTTP error with the wire form."""
        headers = Headers(scope=scope)
        status = error.http_status
        if isinstance(error, Unauthorized) or status >= 500 or scope.get("method") != "POST":
            extra = {"WWW-Authenticate": error.challenge()} if isinstance(error, Unauthorized) else None
            return JSONResponse({"error": error.to_dict()}, status_code=status, headers=extra)
        clock = _BodyClock(self.body_timeout_s, self.body_total_s)
        rpc_id, method = _rpc_head(await _body_head(receive, self.max_request_bytes, clock))
        extra = {"mcp-session-id": headers["mcp-session-id"]} if "mcp-session-id" in headers else None
        if rpc_id is None:
            return JSONResponse({"error": error.to_dict()}, status_code=status, headers=extra)
        if method == "tools/call":
            result = error_result(error).model_dump(mode="json", by_alias=True, exclude_none=True)
            return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": result}, headers=extra)
        failure = {"code": -32600, "message": error.message, "data": {"error": error.to_dict()}}
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "error": failure}, headers=extra)

    # ------------------------------------------------------------------------- session manager

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Runs the MCP session manager; enter it once in the hosting app's lifespan."""
        async with self.server.session_manager.run():
            self._running = True
            try:
                yield
            finally:
                self._running = False

    async def _ensure_running(self) -> None:
        if self._running:
            return
        async with self._start_lock:
            if self._running:
                return
            started = asyncio.Event()
            task = asyncio.get_running_loop().create_task(self._serve_sessions(started))
            waiter = asyncio.ensure_future(started.wait())
            done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                waiter.cancel()
                task.result()  # re-raises why the session manager could not start
            self._background = task

    async def _serve_sessions(self, started: asyncio.Event) -> None:
        async with self.lifespan():
            started.set()
            await asyncio.Event().wait()  # until the event loop shuts down and cancels us

    # --------------------------------------------------------------------------------- hosting

    def routes(self) -> list[BaseRoute]:
        """Routes to add to the hosting Starlette/FastAPI app (all HTTP methods at ``path``)."""
        return [Route(self.path, endpoint=self)]

    def starlette_app(self, extra_routes: Sequence[BaseRoute] = ()) -> Starlette:
        """A standalone app serving only the MCP endpoint (plus ``extra_routes``)."""

        @asynccontextmanager
        async def lifespan(_: Starlette) -> AsyncIterator[None]:
            async with self.lifespan():
                yield

        return Starlette(routes=[*self.routes(), *extra_routes], lifespan=lifespan)


@dataclass(frozen=True)
class _Owner:
    """Whom a request's sessions are counted under: its token (id, else a digest) and its user."""

    token: str
    user: str


class _SessionBook:
    """Which token opened each live MCP session, least recently used first, and the sessions that
    had no request since their initialize (with when they opened); the requests in flight on each
    session; and the sessions being opened (admitted, not yet answered). Entries of sessions the SDK
    ended by itself (idle timeout, DELETE) are dropped by :meth:`sweep`.

    Every decision (:meth:`sweep`, :meth:`admit`, :meth:`add`) runs without an ``await``, so on the
    event loop it is atomic: two initializes cannot both take the last place."""

    _ENDED_KEPT = 4096  # ids of ended sessions remembered, to say why they ended

    def __init__(self, per_token: int, unused_s: float) -> None:
        self.per_token, self.unused_s = per_token, unused_s
        self._owner: dict[str, str] = {}
        self._by_owner: dict[str, OrderedDict[str, None]] = {}
        self._user: dict[str, str] = {}  # session -> the user whose token opened it
        self._by_user: dict[str, OrderedDict[str, None]] = {}
        self._unused: dict[str, float] = {}
        self._busy: dict[str, int] = {}  # session -> POST requests in flight
        self._opening: dict[str, int] = {}  # token -> sessions admitted and not yet answered
        self._opening_user: dict[str, int] = {}  # the same by user
        self._opening_total = 0
        self._ended: OrderedDict[str, tuple[str, str | None]] = OrderedDict()  # -> (why, owner token)

    def owner(self, session_id: str) -> str | None:
        """The token that opened a session nacrad keeps, if it does."""
        return self._owner.get(session_id)

    def held(self, user: str) -> int:
        return len(self._by_user.get(user, ()))

    # --------------------------------------------------------------------------------- admission

    def admit(self, token: str, user: str, limit: int) -> tuple[list[str], bool]:
        """Room for one more session of ``token`` (of ``user``) within ``per_token`` and ``limit``
        (``limits.mcp_sessions_max``): the sessions to end for it, and whether it may be opened.

        A token at its per-token bound ends its own least recently used session (the total does not
        change). At the total bound, the caller's user ends its own least recently used session when
        it holds at least as many as any other user; otherwise the least recently used session of
        the user holding the most is ended, when that user holds more than the caller's. A session
        with a request in flight is chosen only when its holder has no idle one. Admitted, the
        session counts as opening until :meth:`add` or :meth:`release`."""
        ended: list[str] = []
        mine = self._by_owner.get(token)
        if mine and len(mine) + self._opening.get(token, 0) >= self.per_token:
            ended.append(self._end_lru(mine, self._per_token_why()))
        while len(self._owner) + self._opening_total >= limit:
            victim = self._room(user, limit)
            if victim is None:
                return ended, False
            ended.append(victim)
        self._opening[token] = self._opening.get(token, 0) + 1
        self._opening_user[user] = self._opening_user.get(user, 0) + 1
        self._opening_total += 1
        return ended, True

    def release(self, token: str, user: str) -> None:
        """A session admitted for ``token`` (of ``user``) was answered (opened or not)."""
        for counts, key in ((self._opening, token), (self._opening_user, user)):
            left = counts.get(key, 0) - 1
            if left > 0:
                counts[key] = left
            else:
                counts.pop(key, None)
        self._opening_total = max(0, self._opening_total - 1)

    def add(self, owner: str, session_id: str, now: float, *, user: str | None = None) -> list[str]:
        """Record a new session; the owner's sessions to end (least recently used past the bound,
        when several of its initializes were admitted at once)."""
        self._owner[session_id] = owner
        self._unused[session_id] = now
        mine = self._by_owner.setdefault(owner, OrderedDict())
        mine[session_id] = None
        user = owner if user is None else user
        self._user[session_id] = user
        self._by_user.setdefault(user, OrderedDict())[session_id] = None
        evicted: list[str] = []
        while len(mine) > self.per_token:
            evicted.append(self._end_lru(mine, self._per_token_why(), keep=session_id))
        return evicted

    def _per_token_why(self) -> str:
        return (
            f"its token opened more than limits.mcp_sessions_per_token ({self.per_token}) sessions, "
            "and this one was its least recently used"
        )

    def _room(self, user: str, limit: int) -> str | None:
        """At the total bound: the session to end so that ``user`` can open one (see :meth:`admit`),
        else ``None`` (the caller is refused). Users are compared by the sessions they hold plus those
        being opened for them, so parallel initializes of one user cannot all take others' places."""

        def count(u: str) -> int:
            return len(self._by_user.get(u, ())) + self._opening_user.get(u, 0)

        own = count(user)
        others = [u for u in self._by_user if u != user]
        heaviest = max(others, key=count, default=None)
        if heaviest is None or count(heaviest) <= own:  # the caller's user holds the most
            mine = self._by_user.get(user)
            if not mine:
                return None
            return self._end_lru(
                mine,
                f"limits.mcp_sessions_max ({limit}) sessions were open, its user held the most "
                f"({own}), and this one was that user's least recently used, ended so that the same "
                "user could open another",
            )
        return self._end_lru(
            self._by_user[heaviest],
            f"limits.mcp_sessions_max ({limit}) sessions were open, and this one was the least recently "
            f"used of the user holding the most ({count(heaviest)}), ended so that another user could "
            "open one",
        )

    def _end_lru(self, sessions: OrderedDict[str, None], why: str, *, keep: str | None = None) -> str:
        """Forget the least recently used of ``sessions`` with no request in flight (the least
        recently used one when every one has a request in flight), saying why; its id."""
        candidates = [s for s in sessions if s != keep]
        victim = next((s for s in candidates if not self._busy.get(s)), candidates[0])
        owner = self._owner.get(victim)
        self._forget(victim)
        self._remember(victim, why, owner)
        return victim

    # ------------------------------------------------------------------------------------ usage

    def touch(self, session_id: str) -> None:
        owner = self._owner.get(session_id)
        if owner is None:
            return
        self._unused.pop(session_id, None)
        self._by_owner[owner].move_to_end(session_id)
        self._by_user[self._user[session_id]].move_to_end(session_id)

    def begin(self, session_id: str) -> None:
        """A request on the session started (it is in use until :meth:`finish`)."""
        self._busy[session_id] = self._busy.get(session_id, 0) + 1

    def finish(self, session_id: str) -> int:
        """A request on the session ended; how many are still in flight on it."""
        left = self._busy.get(session_id, 0) - 1
        if left > 0:
            self._busy[session_id] = left
            return left
        self._busy.pop(session_id, None)
        return 0

    def busy(self, session_id: str) -> bool:
        return bool(self._busy.get(session_id))

    def sweep(self, live: Any, now: float) -> list[str]:
        """Forget sessions that are no longer live; the unused ones to end (older than
        ``unused_s`` with no request after their initialize)."""
        live_ids = set(live)
        for session_id in [s for s in self._owner if s not in live_ids]:
            self._forget(session_id)
        unused = [s for s, born in self._unused.items() if now - born >= self.unused_s]
        for session_id in unused:
            owner = self._owner.get(session_id)
            self._forget(session_id)
            self._remember(
                session_id,
                f"it had no request after its initialize for limits.mcp_session_unused_s "
                f"({self.unused_s:g} s)",
                owner,
            )
        return unused

    def ended_why(self, session_id: str, token: str | None = None) -> str | None:
        """Why nacrad ended the session, told only to the token that opened it."""
        ended = self._ended.get(session_id)
        if ended is None:
            return None
        why, owner = ended
        return why if owner is None or token is None or owner == token else None

    def _forget(self, session_id: str) -> None:
        owner = self._owner.pop(session_id, None)
        self._unused.pop(session_id, None)
        user = self._user.pop(session_id, None)
        if user is not None:
            theirs = self._by_user.get(user)
            if theirs is not None:
                theirs.pop(session_id, None)
                if not theirs:
                    del self._by_user[user]
        if owner is not None:
            mine = self._by_owner.get(owner)
            if mine is not None:
                mine.pop(session_id, None)
                if not mine:
                    del self._by_owner[owner]

    def _remember(self, session_id: str, why: str, owner: str | None = None) -> None:
        self._ended[session_id] = (why, owner)
        while len(self._ended) > self._ENDED_KEPT:
            self._ended.popitem(last=False)


_SDK_SESSIONS_HEADROOM = 64
"""How far above ``limits.mcp_sessions_max`` the SDK's own ``max_sessions`` (a backstop) is set."""

_SDK_SESSION_LOGGERS = ("mcp.server.streamable_http_manager", "mcp.server.streamable_http")


def _quiet_sdk_session_logs() -> None:
    """The SDK logs MCP session ids (bearer-like: whoever holds one may use the session with its
    token) at INFO; raise its session loggers to WARNING unless the host configured them."""
    for name in _SDK_SESSION_LOGGERS:
        sdk = logging.getLogger(name)
        if sdk.level == logging.NOTSET:
            sdk.setLevel(logging.WARNING)


def _unknown_session() -> Response:
    """The answer to a request whose ``Mcp-Session-Id`` is not one of the caller's: the SDK's 404
    for an unknown session, with the reconnect hint, so it says nothing about others' sessions."""
    sdk = b'{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Session not found"}}'
    return Response(_session_hint_body(sdk), status_code=404, media_type="application/json")


def _stale_session_hint(send: Send, ended_why: str | None = None) -> Send:
    """``send`` with a 404 answer (the SDK's "Session not found" for an unknown ``Mcp-Session-Id``)
    rewritten to say why and how to reconnect (``ended_why``: nacrad ended it, and why); the status
    stays 404, so clients open a new session. Any other answer passes through unchanged."""
    held: dict[str, Any] = {}

    async def wrapped(message: Message) -> None:
        if message["type"] == "http.response.start" and message.get("status") == 404:
            held.update(start=message, body=b"")
            return
        if "start" not in held or message["type"] != "http.response.body":
            await send(message)
            return
        held["body"] += message.get("body", b"")
        if message.get("more_body", False):
            return
        start, body = held.pop("start"), _session_hint_body(held.pop("body"), ended_why)
        headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    return wrapped


def _session_hint_body(body: bytes, ended_why: str | None = None) -> bytes:
    """The SDK's JSON-RPC "Session not found" error with Nacra's message and wire form; any other
    body unchanged."""
    try:
        answer = json.loads(body)
    except ValueError:
        return body
    error = answer.get("error") if isinstance(answer, dict) else None
    if not isinstance(error, dict) or error.get("message") != "Session not found":
        return body
    message = _STALE_SESSION_MESSAGE
    if ended_why is not None:
        message = f"Session not found: nacrad ended this MCP session because {ended_why}"
    wire = {
        "code": "not_found",
        "message": message,
        "kind": "mcp_session",
        "fix": STALE_SESSION_FIX,
    }
    error = {**error, "message": f"{message}; {STALE_SESSION_FIX}", "data": {"error": wire}}
    return json.dumps({**answer, "error": error}, separators=(",", ":")).encode()


class _BodyTimedOut(Exception):
    """A request body stopped coming (``idle``: no message for the idle bound) or took too long."""

    def __init__(self, idle: bool) -> None:
        super().__init__("idle" if idle else "total")
        self.idle = idle


class _BodyClock:
    """The time bounds of reading one request body, as on ``/v1``: each ASGI message within
    ``idle_s`` (``limits.request_body_timeout_s``), all of them within ``total_s``
    (``limits.request_body_total_s``)."""

    def __init__(self, idle_s: float, total_s: float) -> None:
        self.idle_s, self.total_s = idle_s, total_s
        self._deadline = anyio.current_time() + total_s

    async def next(self, receive: Receive) -> Message:
        wait = min(self.idle_s, self._deadline - anyio.current_time())
        try:
            with anyio.fail_after(max(0.0, wait)):
                return await receive()
        except TimeoutError:
            raise _BodyTimedOut(wait >= self.idle_s) from None

    def error(self, late: _BodyTimedOut, received: int) -> RequestTimeout:
        if late.idle:
            return RequestTimeout(
                f"no bytes of the MCP request body came for {self.idle_s:g} s "
                f"(limits.request_body_timeout_s); {received} bytes were read",
                limit="limits.request_body_timeout_s",
                idle_s=self.idle_s,
                received=received,
            )
        return RequestTimeout(
            f"the MCP request body was not complete after {self.total_s:g} s "
            f"(limits.request_body_total_s); {received} bytes were read",
            limit="limits.request_body_total_s",
            total_s=self.total_s,
            received=received,
        )


def _answer(
    error: NacraError, head: bytes, headers: Headers, *, status: int | None = None, close: bool = False
) -> JSONResponse:
    """A refusal of a request before it reaches the SDK, as MCP clients show it: a ``tools/call``
    whose JSON-RPC id is in ``head`` gets a tool error, another method a JSON-RPC error with the wire
    form as ``data``, and a request without a readable id the HTTP ``status`` (the error's own by
    default) with the wire form. ``close``: the rest of the body was not read, the connection ends."""
    extra = {"mcp-session-id": headers["mcp-session-id"]} if "mcp-session-id" in headers else {}
    if close:
        extra["Connection"] = "close"
    rpc_id, method = _rpc_head(head)
    if rpc_id is None:
        return JSONResponse(
            {"error": error.to_dict()}, status_code=status or error.http_status, headers=extra
        )
    if method == "tools/call":
        result = error_result(error).model_dump(mode="json", by_alias=True, exclude_none=True)
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": result}, headers=extra)
    failure = {"code": -32600, "message": error.message, "data": {"error": error.to_dict()}}
    return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "error": failure}, headers=extra)


async def _body_head(receive: Receive, limit: int, clock: _BodyClock) -> bytes:
    """The first :data:`_HEAD_BYTES` of a request body; the rest is read without keeping it (up to
    :data:`_DRAIN_MAX_FACTOR` times ``limit``, and within ``clock``'s bounds) so the client sees
    the answer."""
    head = bytearray()
    read = 0
    while True:
        try:
            message = await clock.next(receive)
        except _BodyTimedOut:
            break
        if message["type"] != "http.request":
            break
        chunk = message.get("body", b"")
        head.extend(chunk[: max(0, _HEAD_BYTES - len(head))])
        read += len(chunk)
        if not message.get("more_body", False) or read > _DRAIN_MAX_FACTOR * limit:
            break
    return bytes(head)


def _rpc_head(head: bytes) -> tuple[int | str | None, str | None]:
    """The JSON-RPC id and method of a request object from the start of its body, if both come
    before ``params`` (so neither can be a value inside the arguments)."""
    text = head.decode("utf-8", errors="ignore").lstrip()
    if not text.startswith("{"):
        return None, None
    params = _RPC_PARAMS.search(text)
    text = text[: params.start()] if params else text
    found_id, found_method = _RPC_ID.search(text), _RPC_METHOD.search(text)
    if found_id is None:
        return None, None
    try:
        rpc_id = json.loads(found_id.group(1))
    except ValueError:
        return None, None
    return rpc_id, found_method.group(1) if found_method else None


class PrincipalBinder(Protocol):
    """What the control plane offers the MCP endpoint (its ``ControlPlane`` has both methods)."""

    def authenticate(
        self, token: str | SecretStr | None, *, session: str | None = None, harness: str | None = None
    ) -> Principal:
        """The principal of a bearer token; ``Unauthorized`` when missing, unknown or revoked."""
        ...

    def api(self, principal: Principal) -> ControlAPI:
        """A ``ControlAPI`` bound to ``principal``."""
        ...


SUB_TOKEN_RULE = "core.mcp.sub_token"  # noqa: S105 (a rule name, not a secret)

_MINT = (
    "nacra token create --role controller --agent <name> --harness <harness> --token-file <file>; see "
    "nacra hookup"
)
HUMAN_TOKEN_WARNING = (
    "this call used {token}, a human's own token, not an agent sub-token: an agent holding it can act "
    "as {user} outside MCP; give the agent its own sub-token (" + _MINT + ") and connect with it"
)
"""Added to every mutation a human token makes over ``/mcp`` (``control.mcp_require_sub_token`` off)."""


class _HumanTokenApi:
    """The ``ControlAPI`` of a call made over ``/mcp`` with a human's own token: every
    :class:`~nacra.core.api.Mutation` it returns carries :data:`HUMAN_TOKEN_WARNING`."""

    def __init__(self, api: ControlAPI, warning: str) -> None:
        self._api, self._warning = api, warning

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._api, name)
        if not callable(attr):
            return attr

        def call(*args: object, **kwargs: object) -> object:
            result = attr(*args, **kwargs)
            if isinstance(result, Mutation):
                return result.model_copy(update={"warnings": [*result.warnings, self._warning]})
            return result

        return call


def plane_provider(plane: PrincipalBinder) -> ApiProvider:
    """An :class:`ApiProvider` that authenticates each caller with the in-process control plane.

    A call over MCP is always an agent session: a human token without ``X-Nacra-Session`` acts as its
    own default session (``ses_<ULID of the token id>``), never as the human. A human token (one that
    is no agent sub-token) is refused when ``control.mcp_require_sub_token`` is set (``policy_denied``,
    rule ``core.mcp.sub_token``); otherwise each mutation it makes carries a warning."""

    def provide(caller: Caller) -> ControlAPI:
        own = plane.authenticate(caller.token, harness=caller.harness)  # the token, without a session
        human = own.is_human and own.token_id is not None
        if human and _require_sub_token(plane):
            raise PolicyDenied(
                SUB_TOKEN_RULE,
                f"mint the agent its own sub-token ({_MINT}) and connect /mcp with it; an owner may set "
                "control.mcp_require_sub_token: false to accept human tokens with a warning",
                f"/mcp was called with {own.token_id}, which is not an agent sub-token: an agent holding it "
                f"could act as {own.user} outside MCP (control.mcp_require_sub_token)",
            )
        session = caller.session
        if session is None and human and own.token_id is not None:
            session = default_session_id(own.token_id)
        principal = own
        if session is not None:
            principal = plane.authenticate(caller.token, session=session, harness=caller.harness)
        api = plane.api(principal)
        if not human:
            return api
        warning = HUMAN_TOKEN_WARNING.format(token=own.token_id, user=own.user)
        return _HumanTokenApi(api, warning)  # type: ignore[return-value]

    return provide


def _require_sub_token(plane: PrincipalBinder) -> bool:
    cfg = getattr(plane, "config", None)
    return isinstance(cfg, NacraConfig) and cfg.control.mcp_require_sub_token


def create_http_app(plane: PrincipalBinder) -> McpHttpApp:
    """The ``/mcp`` endpoint for nacrad (``nacra.control.wiring`` calls this with its plane).

    Limits (``limits.request_max_bytes`` and the body time bounds, as on ``/v1``) and DNS-rebinding
    settings come from ``plane.config`` when it is a ``NacraConfig``.
    """
    cfg = getattr(plane, "config", None)
    if isinstance(cfg, NacraConfig):  # one limits.request_max_bytes bounds /v1 and /mcp
        return McpHttpApp(
            plane_provider(plane), limits=cfg.limits, security=transport_security_for(cfg.server)
        )
    return McpHttpApp(plane_provider(plane))
