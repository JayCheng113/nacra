"""The HTTP API of ``nacrad``: a FastAPI app serving :data:`nacra.core.api.ROUTES` under ``/v1``.

Routes are generated from the route table, so the table, the protocols and the server cannot drift.
Each request: bearer token (plus optional ``X-Nacra-Session`` / ``X-Nacra-Harness``) ->
:meth:`ControlPlane.authenticate` -> a :class:`~nacra.control.service.ControlService` bound to that
principal -> the protocol method, run in a worker thread (``anyio.to_thread``) so long-polls never block
the event loop. Path parameters, the JSON body model's fields and query parameters become the method's
keyword arguments; the result is serialized with the method's declared return type.

Before any byte of a request body is read, the route's role gate runs
(:func:`~nacra.control.auth.check_gate`, the check the service makes again), so a token whose role
may not call the route is refused (403) without its body being read, and the body is bounded by
``limits.request_max_bytes`` (4 MiB by default): a larger ``Content-Length`` is refused with 413
(:class:`~nacra.core.errors.RequestTooLarge`) before a byte is read, and a chunked body at the first
chunk past the limit. Reading a body is bounded in time too: no bytes for
``limits.request_body_timeout_s`` (30 s), or a JSON body not complete after
``limits.request_body_total_s`` (120 s), is answered with 408
(:class:`~nacra.core.errors.RequestTimeout`, ``Connection: close``); an upload ``PUT`` has only the
first bound, so a large upload may be slow as long as it keeps sending. A JSON body is parsed in a
worker thread, never on the event loop, and one larger than :data:`LARGE_BODY_BYTES` waits for the
one large-body slot (:data:`LARGE_BODY_PARSES`). Bundle reads (:data:`READ_ROUTES`) run in their own
:data:`READ_THREADS` threads, so reads that wait for the reader's decompression budget never take
the threads heartbeats, lease polls and commits need.

``/openapi.json`` (the schema of ``/v1``) needs a valid token of any role, like every ``/v1`` route;
``/healthz`` stays open (it reads no data).

Errors use the wire form ``{"error": {"code", "message", ...details}}`` with the status of the error
class. ``GET /v1/tasks/{task}/archive`` returns ``application/x-tar``; ``POST /v1/workers/{host}/lease``
returns 204 when no trial was assigned; ``PUT /v1/uploads/{token}`` streams the raw body (at most
the size announced to ``upload_targets``, read only after the token and lease checks).
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import tempfile
import typing
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Any

import anyio
import anyio.to_thread
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from nacra import __version__
from nacra.control.auth import check_gate
from nacra.control.plane import ControlPlane
from nacra.control.service import ControlService, upload_mismatch, upload_spool_error
from nacra.core import api
from nacra.core.api import API_PREFIX, ROUTES, Route, api_revision
from nacra.core.config import REQUEST_BODY_TIMEOUT_S, REQUEST_BODY_TOTAL_S
from nacra.core.errors import (
    InvalidRequest,
    NacraError,
    NotFound,
    RequestTimeout,
    RequestTooLarge,
    Unauthorized,
)
from nacra.core.interfaces import ControlAPI, WorkerAPI
from nacra.core.models import HostFacts, Principal

__all__ = [
    "HARNESS_HEADER",
    "LARGE_BODY_BYTES",
    "LARGE_BODY_PARSES",
    "SESSION_HEADER",
    "SPOOL_MEMORY_BYTES",
    "check_spool_dir",
    "create_app",
    "route_signature",
    "upload_spool_dir",
]

log = logging.getLogger("nacra.control.http")

SESSION_HEADER = "X-Nacra-Session"
HARNESS_HEADER = "X-Nacra-Harness"
_PATH_PARAM = re.compile(r"{(\w+)}")

SPOOL_MEMORY_BYTES = 8 << 20
"""A proxied upload's body is spooled in memory up to this size, then in :func:`upload_spool_dir`."""

LARGE_BODY_BYTES = 64 << 10
"""A ``/v1`` JSON body larger than this is parsed in the large-body slot (:data:`LARGE_BODY_PARSES`);
a smaller one (heartbeats, lease polls, most commits) in the request thread pool."""

READ_ROUTES = frozenset({"rollout_read", "rollout_list", "store_verify"})
"""Handlers that read bundles from the store. A read may wait for the bundle reader's budget of
bytes being decompressed at once, holding its thread while it waits; these run under their own
limiter of ``read_threads`` (:data:`READ_THREADS`) instead of the request pool of ``max_threads``,
so a burst of large reads queues there and never starves heartbeats, lease polls and commits."""

READ_THREADS = 32
"""Default bound on bundle reads (:data:`READ_ROUTES`) running at once; more wait as tasks, without a
thread. A resource bound, not a policy: ``create_app(read_threads=...)`` changes it."""

LARGE_BODY_PARSES = 1
"""How many large JSON bodies are parsed at once. Parsing a body of small values takes about 30-45
times its size at its peak (about 180 MB for 4 MiB) and holds the interpreter lock all along (0.1-0.3 s
per 4 MiB), so parsing two at once is no faster. With one slot a flood of large bodies waits as
tasks, not in request threads (each would hold a thread while it waits for the lock), never parses
two at once, and lets other requests run between two parses. It does not make a parse cheaper: only
a lower ``limits.request_max_bytes`` does."""


def upload_spool_dir(environ: Mapping[str, str] | None = None) -> str:
    """The directory proxied upload bodies spool to past :data:`SPOOL_MEMORY_BYTES`: ``TMPDIR`` when
    it is set (even when it is not writable, so a spool error names it, instead of Python's
    :func:`tempfile.gettempdir` falling back to ``/tmp``, ``/var/tmp`` or the working directory
    without a word), else :func:`tempfile.gettempdir`. Resolved once, when the app is built."""
    raw = (os.environ if environ is None else environ).get("TMPDIR", "").strip()
    return os.path.abspath(raw) if raw else tempfile.gettempdir()


def check_spool_dir(path: str) -> OSError | None:
    """Why a spool file cannot be created in ``path`` (nacrad's start-up check), or ``None``."""
    try:
        with tempfile.TemporaryFile(dir=path):
            return None
    except OSError as exc:
        return exc


@dataclass(frozen=True)
class RouteSignature:
    """What the server and the client need to know about one route."""

    route: Route
    params: tuple[str, ...]  # method parameters in order (without self)
    hints: Mapping[str, Any]  # parameter -> type
    returns: Any
    body: type[BaseModel] | None
    path_params: tuple[str, ...]


def route_signature(route: Route) -> RouteSignature:
    owner: type = ControlAPI if hasattr(ControlAPI, route.handler) else WorkerAPI
    func = getattr(owner, route.handler)
    hints = typing.get_type_hints(func)
    returns = hints.pop("return")
    params = tuple(p for p in inspect.signature(func).parameters if p != "self")
    body: type[BaseModel] | None = None
    if route.body == "HostFacts":
        body = HostFacts
    elif route.body is not None:
        body = getattr(api, route.body)
    return RouteSignature(route, params, hints, returns, body, tuple(_PATH_PARAM.findall(route.path)))


def _error_response(err: NacraError) -> JSONResponse:
    headers = {"WWW-Authenticate": err.challenge()} if isinstance(err, Unauthorized) else None
    if isinstance(err, RequestTimeout):  # the rest of the body was not read: the connection ends
        headers = {"Connection": "close"}
    return JSONResponse(status_code=err.http_status, content={"error": err.to_dict()}, headers=headers)


def _check_content_length(request: Request, size: int) -> None:
    """Refuse a proxied upload whose ``Content-Length`` is not the announced size before reading it."""
    header = request.headers.get("content-length")
    if header is None:  # a chunked body: the route counts its bytes as they arrive
        return
    try:
        length = int(header)
    except ValueError:
        raise InvalidRequest(
            "bad Content-Length header",
            fix=f"send Content-Length as the body's size in bytes ({size}, as announced), or send it chunked",
        ) from None
    if length != size:
        raise upload_mismatch(f"the body is {length} bytes but the announced size is {size}", size, length)


def _too_large(limit: int, size: int | None) -> RequestTooLarge:
    body = "the request body" if size is None else f"the request body ({size} bytes)"
    return RequestTooLarge(
        f"{body} is larger than limits.request_max_bytes ({limit} bytes)",
        max_bytes=limit,
        **({"size": size} if size is not None else {}),
        fix="send less in one request (keep large data in task files and refer to it, split long id "
        "lists over several calls), or ask the control host's owner to raise limits.request_max_bytes",
    )


def body_timeout(received: int, *, idle_s: float, total_s: float | None, idle: bool) -> RequestTimeout:
    """The 408 answer to a body that stopped coming (``idle``: no bytes for ``idle_s``), or that took
    longer than ``total_s`` in all."""
    if idle:
        return RequestTimeout(
            f"no bytes of the request body came for {idle_s:g} s (limits.request_body_timeout_s); "
            f"{received} bytes were read",
            limit="limits.request_body_timeout_s",
            idle_s=idle_s,
            received=received,
        )
    return RequestTimeout(
        f"the request body was not complete after {total_s:g} s (limits.request_body_total_s); "
        f"{received} bytes were read",
        limit="limits.request_body_total_s",
        total_s=total_s,
        received=received,
    )


async def timed_chunks(
    request: Request, *, idle_s: float, total_s: float | None = None
) -> AsyncGenerator[bytes, None]:
    """The chunks of ``request``'s body, each awaited for at most ``idle_s`` and all of them within
    ``total_s`` (``None``: no total bound): :class:`RequestTimeout` (408) when either runs out, so
    a client that stops sending mid-body never holds its connection and buffer for good."""
    deadline = None if total_s is None else anyio.current_time() + total_s
    received = 0
    async with aclosing(request.stream()) as stream:
        while True:
            wait = idle_s if deadline is None else min(idle_s, deadline - anyio.current_time())
            try:
                with anyio.fail_after(max(0.0, wait)):
                    chunk = await anext(stream)
            except StopAsyncIteration:
                return
            except TimeoutError:
                raise body_timeout(received, idle_s=idle_s, total_s=total_s, idle=wait >= idle_s) from None
            received += len(chunk)
            yield chunk


async def _bounded_body(
    request: Request,
    limit: int,
    *,
    idle_s: float = REQUEST_BODY_TIMEOUT_S,
    total_s: float = REQUEST_BODY_TOTAL_S,
) -> bytes:
    """The request body, at most ``limit`` bytes (``limits.request_max_bytes``): a ``Content-Length``
    above it is refused before any byte is read, a chunked body at the first chunk past it, and no
    more than ``limit`` bytes are ever kept. A body that stops coming for ``idle_s``
    (``limits.request_body_timeout_s``), or is not complete after ``total_s``
    (``limits.request_body_total_s``), is :class:`RequestTimeout` (408)."""
    header = request.headers.get("content-length")
    if header is not None:
        try:
            declared = int(header)
        except ValueError:
            raise InvalidRequest(
                "bad Content-Length header",
                fix="send Content-Length as the body's size in bytes, or send it chunked",
            ) from None
        if declared > limit:
            raise _too_large(limit, declared)
    body = bytearray()
    async with aclosing(timed_chunks(request, idle_s=idle_s, total_s=total_s)) as chunks:
        async for chunk in chunks:
            if len(body) + len(chunk) > limit:  # stop at once: never keep more than the limit
                raise _too_large(limit, None)
            body.extend(chunk)
    return bytes(body)


def _client_gone(handler: str) -> Response:
    """The client hung up while its request was read (it timed out while nacrad was busy or stopped):
    nothing to answer and nothing went wrong here."""
    log.info("client disconnected before its %s request was read", handler)
    return Response(status_code=400)


def _is_sequence_of_str(hint: Any) -> bool:
    origin = typing.get_origin(hint)
    return origin in (Sequence, list, tuple) and typing.get_args(hint)[:1] == (str,)


def _query_kwargs(sig: RouteSignature, request: Request, skip: set[str]) -> dict[str, Any]:
    query = request.query_params
    out: dict[str, Any] = {}
    for name in sig.params:
        if name in skip:
            continue
        if name == "labels" and "label" in query:
            labels: dict[str, str] = {}
            for item in query.getlist("label"):
                key, sep, value = item.partition("=")
                if not sep or not key:
                    raise InvalidRequest(f"label filters are key=value, got {item!r}", field="label")
                labels[key] = value
            out[name] = labels
            continue
        if name not in query:
            continue
        hint = sig.hints[name]
        if _is_sequence_of_str(hint):
            out[name] = [part for raw in query.getlist(name) for part in raw.split(",") if part]
            continue
        try:
            out[name] = TypeAdapter(hint).validate_python(query[name])
        except ValidationError as exc:
            raise InvalidRequest(f"bad query parameter {name!r}", field=name) from exc
    return out


def _parse_in_thread(model: type[BaseModel], raw: bytes) -> BaseModel | list[dict[str, Any]]:
    """``raw`` as ``model``, or the plain error list of a body that does not match (no input, URL or
    context, so no slice of the body is kept or echoed). Runs in a worker thread and never raises a
    ``ValidationError`` out of it (see ``parse`` in :func:`create_app`)."""
    try:
        return model.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        return _error_list(exc)


def _error_list(exc: ValidationError) -> list[dict[str, Any]]:
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    return [dict(e) for e in errors]


def _validation_error(exc: ValidationError) -> InvalidRequest:
    return InvalidRequest("request does not match the schema", errors=_error_list(exc))


def create_app(
    plane: ControlPlane,
    *,
    mounts: Mapping[str, Any] | None = None,
    max_threads: int = 256,
    read_threads: int = READ_THREADS,
    spool_dir: str | None = None,
) -> FastAPI:
    """The ASGI app of ``nacrad``. ``mounts`` adds sub-apps (the MCP server at ``/mcp``);
    ``spool_dir`` is where proxied upload bodies spool (default: :func:`upload_spool_dir`).
    ``max_threads`` bounds the request thread pool, ``read_threads`` the bundle reads
    (:data:`READ_ROUTES`), which have a pool of their own."""
    sizes = {"limiter": max_threads, "large_body": LARGE_BODY_PARSES, "reads": max(1, read_threads)}
    state: dict[str, anyio.CapacityLimiter] = {}
    limits = plane.config.limits
    body_limit = limits.request_max_bytes
    idle_s, total_s = limits.request_body_timeout_s, limits.request_body_total_s
    spool_in = spool_dir or upload_spool_dir()
    # computed here, once per process (about 0.2 s of schema generation), not by the first /healthz
    # or /v1/health, which would hold every request on the event loop while it ran (round 8 review)
    api_revision()

    sub_apps = dict(mounts or {})

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        for name, size in sizes.items():
            state[name] = anyio.CapacityLimiter(size)
        async with AsyncExitStack() as stack:
            # Mounted apps do not get lifespan events; enter theirs (the MCP session manager) here.
            for sub_app in sub_apps.values():
                enter = getattr(sub_app, "lifespan", None)
                if callable(enter):
                    await stack.enter_async_context(enter())
            yield

    app = FastAPI(
        title="nacrad",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,  # served below, to a valid token only
    )

    def limiter(name: str = "limiter") -> anyio.CapacityLimiter:
        if name not in state:  # app used without its lifespan (some test clients)
            state[name] = anyio.CapacityLimiter(sizes[name])
        return state[name]

    async def run(fn: Callable[[], Any], pool: str = "limiter") -> Any:
        return await anyio.to_thread.run_sync(fn, limiter=limiter(pool))

    async def parse(model: type[BaseModel], raw: bytes) -> BaseModel:
        """``raw`` as ``model``, parsed in a worker thread, never on the event loop; a body over
        :data:`LARGE_BODY_BYTES` waits for the large-body slot. A body that does not match raises
        :class:`InvalidRequest` (422) built on the loop side: the pydantic ``ValidationError`` never
        leaves the worker thread, since its traceback ties the thread's frames (and the raw body
        they hold) into a reference cycle that only a full garbage collection would free."""
        slot = limiter("large_body" if len(raw) > LARGE_BODY_BYTES else "limiter")
        parsed = await anyio.to_thread.run_sync(_parse_in_thread, model, raw, limiter=slot)
        del raw
        if isinstance(parsed, list):
            raise InvalidRequest("request does not match the schema", errors=parsed)
        return parsed

    async def principal_of(request: Request) -> Principal:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        bearer = token.strip() if scheme.lower() == "bearer" and token.strip() else None
        session = request.headers.get(SESSION_HEADER)
        harness = request.headers.get(HARNESS_HEADER)
        return await run(lambda: plane.authenticate(bearer, session=session, harness=harness))

    def endpoint_for(sig: RouteSignature) -> Callable[[Request], Awaitable[Response]]:
        returns = TypeAdapter(sig.returns)

        async def endpoint(request: Request) -> Response:
            try:
                principal = await principal_of(request)
                # The role gate before any byte of the body is read (the service checks it again).
                check_gate(principal, sig.route.handler)
                service = plane.api(principal)
                kwargs: dict[str, Any] = dict(request.path_params)
                if sig.body is not None:
                    raw = await _bounded_body(request, body_limit, idle_s=idle_s, total_s=total_s)
                    if sig.route.handler == "explain_placement" and not raw.strip():
                        kwargs["request"] = None
                    else:
                        model = await parse(sig.body, raw)
                        if sig.route.handler == "report_facts":
                            kwargs["facts"] = model
                        elif sig.route.handler == "explain_placement":
                            kwargs["request"] = model
                        else:
                            for name in type(model).model_fields:
                                if name in sig.params:
                                    kwargs[name] = getattr(model, name)
                kwargs.update(_query_kwargs(sig, request, set(kwargs)))
                handler = getattr(service, sig.route.handler)
                pool = "reads" if sig.route.handler in READ_ROUTES else "limiter"
                result = await run(lambda: handler(**kwargs), pool)
            except NacraError as err:
                return _error_response(err)
            except ClientDisconnect:
                return _client_gone(sig.route.handler)
            except ValidationError as exc:
                return _error_response(_validation_error(exc))
            except TypeError as exc:
                log.debug("bad arguments for %s: %s", sig.route.handler, exc)
                return _error_response(InvalidRequest(f"bad arguments for {sig.route.handler}"))
            if sig.route.handler == "task_archive":
                return Response(content=result, media_type="application/x-tar")
            if result is None and sig.route.handler == "lease_trial":
                return Response(status_code=204)
            if isinstance(result, BaseModel):
                content = result.model_dump(mode="json")
            else:
                content = returns.dump_python(result, mode="json")
            return JSONResponse(content=content)

        endpoint.__name__ = sig.route.handler
        return endpoint

    async def put_upload(request: Request) -> Response:
        try:
            principal = await principal_of(request)
            service: ControlService = plane.api(principal)
            token = request.path_params["token"]
            # The token, its expiry and the caller's hold on the trial's lease are checked before
            # any byte of the body is read, and no more than the announced size is ever read.
            checked = await run(lambda: service.check_upload(token))
            size = checked.size
            _check_content_length(request, size)
            # The body is spooled once (memory up to 8 MiB, then TMPDIR); the service hashes it in
            # place before it is stored, so TMPDIR needs room for the largest proxied object. It may
            # take as long as it needs, but must keep sending (limits.request_body_timeout_s).
            spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_MEMORY_BYTES, dir=spool_in)  # noqa: SIM115
            try:
                try:
                    received = 0
                    async with aclosing(timed_chunks(request, idle_s=idle_s)) as chunks:
                        async for chunk in chunks:
                            received += len(chunk)
                            if received > size:  # stop at once: never spool past the announced size
                                raise upload_mismatch("more bytes than the announced size", size, received)
                            spool.write(chunk)
                    spool.seek(0)
                except OSError as exc:  # TMPDIR full, or a file-size limit (the spool's rollover)
                    error = upload_spool_error(exc, spool_in)
                    log.warning("proxied upload refused: %s (%s)", error, error.details["reason"])
                    raise error from None
                await run(lambda: service.put_upload(checked.target, spool))  # type: ignore[arg-type]
            finally:
                spool.close()
        except NacraError as err:
            return _error_response(err)
        except ClientDisconnect:
            return _client_gone("put_upload")
        return Response(status_code=204)

    for route in ROUTES:
        path = API_PREFIX + route.path
        if route.handler == "put_upload":
            app.add_api_route(path, put_upload, methods=[route.method], include_in_schema=False)
            continue
        app.add_api_route(path, endpoint_for(route_signature(route)), methods=[route.method])

    async def healthz() -> Response:
        failure = plane.db.write_failure  # writes failing now: every change is refused (no I/O here)
        body: dict[str, Any] = {"ok": failure is None, "version": __version__, "api_revision": api_revision()}
        body["home_id"] = plane.db.home_id  # not a secret: tells a client of another home (read at open)
        body["database"] = {"ok": failure is None, **(failure.to_dict() if failure is not None else {})}
        store_health = getattr(plane.components.blobs, "health", None)
        if callable(store_health):  # the outcome of the hot tier's last operation (no I/O here)
            body["store"] = store_health()
        compaction = getattr(plane.components.catalog, "compaction_failure", None)
        if callable(compaction):  # an unresolved catalog compaction failure (no I/O here)
            body["catalog"] = compaction() or {"ok": True}
        return JSONResponse(body, status_code=200 if failure is None else 503)

    app.add_api_route("/healthz", healthz, methods=["GET"], include_in_schema=False)

    async def openapi(request: Request) -> Response:
        """The OpenAPI schema of ``/v1``, for a valid token of any role (it used to be served to
        anyone: the routes, their models and the version)."""
        try:
            await principal_of(request)
        except NacraError as err:
            return _error_response(err)
        return JSONResponse(app.openapi())

    app.add_api_route("/openapi.json", openapi, methods=["GET"], include_in_schema=False)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return _error_response(NotFound("route", "", "no such route"))
        return JSONResponse(
            status_code=exc.status_code, content={"error": {"code": "http", "message": str(exc.detail)}}
        )

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception) -> JSONResponse:
        log.exception("internal error", exc_info=exc)
        return JSONResponse(
            status_code=500, content={"error": {"code": "internal", "message": "internal error"}}
        )

    for prefix, sub_app in sub_apps.items():
        # A sub-app that serves an exact path (the MCP endpoint) gets that route, so ``/mcp`` answers
        # directly instead of redirecting to ``/mcp/``; the mount still serves ``/mcp/...``.
        routes = getattr(sub_app, "routes", None)
        if callable(routes) and getattr(sub_app, "path", None) == prefix:
            app.router.routes.extend(routes())
        app.mount(prefix, sub_app)
    return app
