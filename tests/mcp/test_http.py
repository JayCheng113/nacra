"""The /mcp endpoint over real streamable HTTP (uvicorn on a loopback port)."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager

import httpx
import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from nacra.core.api import MCP_TOOLS
from nacra.core.config import load_config
from nacra.core.errors import Unauthorized
from nacra.core.models import Brief
from nacra.mcp import McpHttpApp, create_http_app

ALICE = "sk-test-FAKE-alice-agent"
SES = "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Z"
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "t", "version": "0"},
    },
}
ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _serve(app) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def server_url(plane) -> Iterator[str]:
    yield from _serve(McpHttpApp(plane.for_token).starlette_app())


def _transport(url: str, **headers: str) -> AbstractAsyncContextManager:
    client = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=60))
    return streamable_http_client(url, http_client=client)


def test_missing_or_unknown_token_is_401(server_url: str) -> None:
    missing = httpx.post(server_url, json=INIT, headers=ACCEPT)
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"].startswith("Bearer")
    assert missing.json()["error"]["code"] == "unauthorized"
    unknown = httpx.post(
        server_url, json=INIT, headers={**ACCEPT, "Authorization": "Bearer sk-test-FAKE-nobody"}
    )
    assert unknown.status_code == 401
    assert "sk-test-FAKE-nobody" not in unknown.text
    malformed = httpx.post(server_url, json=INIT, headers={**ACCEPT, "Authorization": "Basic Zm9vOmJhcg=="})
    assert malformed.status_code == 401


def test_bad_session_header_is_422(server_url: str) -> None:
    headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}", "X-Nacra-Session": "nope"}
    response = httpx.post(server_url, json=INIT, headers=headers)  # a JSON-RPC request: its id answered
    assert response.status_code == 200 and response.json()["id"] == 1
    error = response.json()["error"]
    assert error["code"] == -32600 and error["data"]["error"]["code"] == "invalid"
    assert "X-Nacra-Session" in error["message"]
    stream = httpx.get(server_url, headers=headers)  # no JSON-RPC id: the HTTP status, as on /v1
    assert stream.status_code == 422 and stream.json()["error"]["code"] == "invalid"


def test_foreign_host_header_is_refused(server_url: str) -> None:
    response = httpx.post(
        server_url, json=INIT, headers={**ACCEPT, "Authorization": f"Bearer {ALICE}", "Host": "evil.example"}
    )
    assert response.status_code == 421


async def test_a_stale_session_after_restart_gets_a_reconnect_hint(plane) -> None:
    """R4-MCP-14: sessions live in nacrad's memory, so after a restart a request with the old
    Mcp-Session-Id is still a 404 (clients then open a new session), but its error says why and how
    to reconnect, with the wire form as data; a new connection works at once."""
    from nacra.mcp.http import STALE_SESSION_FIX

    headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}"}
    before = _serve(McpHttpApp(plane.for_token).starlette_app())
    url = next(before)
    opened = httpx.post(url, json=INIT, headers=headers)
    session = opened.headers["mcp-session-id"]
    next(before, None)  # stop the first server: a restart
    after = _serve(McpHttpApp(plane.for_token).starlette_app())
    url = next(after)
    try:
        listed = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        stale = httpx.post(url, json=listed, headers={**headers, "Mcp-Session-Id": session})
        assert stale.status_code == 404
        error = stale.json()["error"]
        assert error["message"].startswith("Session not found: ") and "restarted" in error["message"]
        assert error["data"]["error"]["code"] == "not_found"
        assert error["data"]["error"]["fix"] == STALE_SESSION_FIX and "nacra mcp" in STALE_SESSION_FIX
        async with Client(_transport(url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
            assert not (await client.call_tool("brief", {})).is_error
        fresh = httpx.post(url, json=INIT, headers=headers)  # other answers pass through unchanged
        assert fresh.status_code == 200 and fresh.headers["mcp-session-id"] != session
    finally:
        next(after, None)


async def test_tools_over_http_with_a_token(server_url: str, plane) -> None:
    """Over HTTP, tools/list shows the token's role its own tools (R7 A2): ALICE is a controller
    sub-token, which may not call the workspace tools."""
    from nacra.core.models import Role
    from nacra.mcp.server import tools_for_role

    async with Client(_transport(server_url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
        tools = await client.list_tools()
        names = [t.name for t in tools.tools]
        assert names == tools_for_role(Role.CONTROLLER) and 0 < len(names) < len(MCP_TOOLS)
        assert "campaign_apply" in names and "workspace_open" not in names
        result = await client.call_tool("brief", {"budget_tokens": 1000})
    assert not result.is_error
    assert Brief.model_validate(result.structured_content).cursor == 0
    assert plane.calls_to("brief") == [{"scope": "all", "budget_tokens": 1000}]


def test_one_tools_call_authenticates_once(plane) -> None:
    """r10 C06: a tools/call over /mcp binds the caller's token once per HTTP request; the role gate
    and the tool reuse that binding instead of authenticating again (three provider calls and thread
    hops per call before, each costing CPU that grew with the calls in flight)."""
    calls = 0
    lock = threading.Lock()

    def counting(caller):  # type: ignore[no-untyped-def]
        nonlocal calls
        with lock:
            calls += 1
        return plane.for_token(caller)

    headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}"}
    for url in _serve(McpHttpApp(counting).starlette_app()):
        opened = httpx.post(url, json=INIT, headers=headers)
        session = {**headers, "Mcp-Session-Id": opened.headers["mcp-session-id"]}
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        assert httpx.post(url, json=note, headers=session).status_code == 202
        call = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "brief", "arguments": {"budget_tokens": 1000}},
        }
        before = calls
        answered = httpx.post(url, json=call, headers=session, timeout=30)
        assert answered.status_code == 200 and '"cursor"' in answered.text
        assert calls - before == 1
        listed = {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
        before = calls
        tools = httpx.post(url, json=listed, headers=session, timeout=30)
        assert tools.status_code == 200 and "workspace_open" not in tools.text  # still filtered by role
        assert calls - before == 1
    assert plane.calls_to("brief") == [{"scope": "all", "budget_tokens": 1000}]


async def test_explicit_session_and_harness_headers(server_url: str, plane) -> None:
    transport = _transport(
        server_url, Authorization=f"Bearer {ALICE}", **{"X-Nacra-Session": SES, "X-Nacra-Harness": "codex"}
    )
    async with Client(transport, mode="legacy") as client:
        acquired = await client.call_tool(
            "controller_acquire", {"campaign": "c2", "op_id": "controller.acquire:c2"}
        )
    holder = acquired.structured_content["result"]["holder"]
    assert (holder["agent_session"], holder["harness"]) == (SES, "codex")


async def test_the_callers_token_never_comes_back(server_url: str, plane, fx) -> None:
    plane.brief_factory = lambda principal: Brief(scope=f"echo {ALICE}", cursor=1, generated_at=fx.now)
    async with Client(_transport(server_url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
        result = await client.call_tool("brief", {})
    assert ALICE not in result.content[0].text
    assert result.structured_content["scope"] == "echo [redacted]"


class FakeBinder:
    """Duck-types the control plane's ``authenticate`` + ``api``, which ``create_http_app`` uses."""

    def __init__(self, plane, fx, config) -> None:
        self.plane, self.fx, self.config = plane, fx, config

    def authenticate(self, token, *, session=None, harness=None):
        value = token.get_secret_value() if token is not None else None
        if value in getattr(self.plane, "revoked", set()):
            raise Unauthorized("token revoked")
        principal = self.fx.tokens.get(value)
        if principal is None:
            raise Unauthorized("unknown token")
        return principal.model_copy(
            update={"agent_session": session, "harness": harness or principal.harness}
        )

    def api(self, principal):
        return self.fx.control(self.plane, principal)


@pytest.fixture
def mounted_url(plane, fx, nacra_home) -> Iterator[str]:
    """Like nacrad: a FastAPI app whose own lifespan knows nothing about MCP, with ``app.mount``."""
    from fastapi import FastAPI

    cfg = load_config(nacra_home, env={})
    app = FastAPI()
    app.mount("/mcp", create_http_app(FakeBinder(plane, fx, cfg)))
    yield from _serve(app)


async def test_mounted_in_a_host_app_without_lifespan(mounted_url: str, plane) -> None:
    for url in (mounted_url, mounted_url + "/"):  # "/mcp" is redirected to "/mcp/" by the host router
        async with Client(_transport(url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
            result = await client.call_tool(
                "controller_acquire", {"campaign": "m", "op_id": "controller.acquire:m"}
            )
        holder = result.structured_content["result"]["holder"]
        assert holder["user"] == "alice" and holder["agent_session"].startswith("ses_")
    assert httpx.post(mounted_url + "/", json=INIT, headers=ACCEPT).status_code == 401


async def test_a_reconnect_is_the_same_agent_session(mounted_url: str, plane, fx) -> None:
    """A new MCP connection (new Mcp-Session-Id) with the same token keeps the lease and the op_id."""
    args = {"campaign": "example", "op_id": "controller.acquire:example"}
    async with Client(_transport(mounted_url, Authorization=f"Bearer {ALICE}"), mode="legacy") as first:
        acquired = await first.call_tool("controller_acquire", args)
    async with Client(_transport(mounted_url, Authorization=f"Bearer {ALICE}"), mode="legacy") as second:
        again = await second.call_tool("controller_acquire", args)
        brief = await second.call_tool("brief", {})
    token_id = fx.tokens[ALICE].token_id
    holder = acquired.structured_content["result"]["holder"]
    assert holder["agent_session"] == "ses_" + token_id.removeprefix("tok_")  # the token's own session
    assert again.structured_content["replayed"] is True
    assert [ls["id"] for ls in brief.structured_content["my_leases"]] == [
        acquired.structured_content["result"]["id"]
    ]
    carol = "sk-test-FAKE-carol-agent"  # another controller (an auditor is refused by its role)
    async with Client(_transport(mounted_url, Authorization=f"Bearer {carol}"), mode="legacy") as other:
        refused = await other.call_tool("controller_acquire", {**args, "op_id": "controller.acquire:carol"})
    assert refused.structured_content["error"]["code"] == "campaign_controlled"


def test_revoked_token_reason_is_in_www_authenticate(mounted_url: str, plane) -> None:
    plane.revoked = {"sk-test-FAKE-alice-agent"}
    response = httpx.post(
        mounted_url + "/", json=INIT, headers={**ACCEPT, "Authorization": f"Bearer {ALICE}"}
    )
    assert response.status_code == 401
    challenge = response.headers["www-authenticate"]
    assert 'error="invalid_token"' in challenge and 'error_description="token revoked"' in challenge


async def test_an_oversized_request_gets_a_tool_error(server_url: str, plane) -> None:
    """The SDK alone answers a body over its limit with a plain 413, which clients report as an
    opaque JSON-RPC error; the endpoint answers a tool call with a tool error naming the limit."""
    from nacra.mcp.http import MCP_REQUEST_MAX_BYTES

    huge = "x" * (MCP_REQUEST_MAX_BYTES + 1000)
    async with Client(_transport(server_url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
        result = await client.call_tool("campaign_apply", {"spec": huge, "op_id": "campaign.plan:huge"})
        assert result.is_error
        error = result.structured_content["error"]
        assert error["code"] == "invalid" and error["max_bytes"] == MCP_REQUEST_MAX_BYTES
        assert str(MCP_REQUEST_MAX_BYTES) in error["message"] and "task files" in error["fix"]
        ok = await client.call_tool("brief", {})  # the session goes on
        assert not ok.is_error
    assert plane.calls_to("campaign_apply") == []

    headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}"}
    no_id = httpx.post(
        server_url, content=b'{"params": "' + b"y" * MCP_REQUEST_MAX_BYTES + b'"}', headers=headers
    )
    assert no_id.status_code == 413 and no_id.json()["error"]["max_bytes"] == MCP_REQUEST_MAX_BYTES
    other = {"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {"pad": huge}}
    listed = httpx.post(server_url, json=other, headers=headers)
    assert listed.status_code == 200 and listed.json()["id"] == 7
    assert listed.json()["error"]["data"]["error"]["code"] == "invalid"


class SubTokenBinder(FakeBinder):
    """Like the control plane: an agent sub-token without a session header acts as its own session,
    a human token as no session at all."""

    SUB = "sk-test-FAKE-bob-agent"  # bob's token plays the agent sub-token here

    def authenticate(self, token, *, session=None, harness=None):
        principal = super().authenticate(token, session=session, harness=harness)
        if session is None and token.get_secret_value() == self.SUB:
            return principal.model_copy(update={"agent_session": "ses_" + principal.token_id[4:]})
        return principal


@pytest.fixture
def binder_url(plane, fx, nacra_home) -> Iterator[tuple[str, SubTokenBinder]]:
    from fastapi import FastAPI

    binder = SubTokenBinder(plane, fx, load_config(nacra_home, env={}))
    app = FastAPI()
    app.mount("/mcp", create_http_app(binder))
    for url in _serve(app):
        yield url + "/", binder


async def test_human_token_over_mcp_is_warned(binder_url, plane, fx) -> None:
    url, binder = binder_url
    args = {"campaign": "example", "op_id": "controller.acquire:example"}
    async with Client(_transport(url, Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
        acquired = await client.call_tool("controller_acquire", args)
        read = await client.call_tool("brief", {})
    warnings = acquired.structured_content["warnings"]
    token_id = fx.tokens[ALICE].token_id
    assert any(f"used {token_id}, a human's own token, not an agent sub-token" in w for w in warnings)
    assert "warnings" not in read.structured_content  # reads are left as they are
    sub = SubTokenBinder.SUB
    async with Client(_transport(url, Authorization=f"Bearer {sub}"), mode="legacy") as client:
        other = await client.call_tool("journal_append", {"text": "hi", "op_id": "journal.note:hi"})
    assert not [w for w in other.structured_content["warnings"] if "human's own token" in w]

    binder.config.control.mcp_require_sub_token = True  # the owner's switch: refuse instead
    refused = httpx.post(url, json=INIT, headers={**ACCEPT, "Authorization": f"Bearer {ALICE}"})
    error = refused.json()["error"]
    error = error.get("data", {}).get("error", error)  # a JSON-RPC error carries the wire form in data
    assert error["code"] == "policy_denied" and error["rule"] == "core.mcp.sub_token"
    assert "nacra token create --role controller --agent" in error["fix"]
    async with Client(_transport(url, Authorization=f"Bearer {sub}"), mode="legacy") as client:
        assert not (await client.call_tool("brief", {})).is_error  # a sub-token still works


class ForeignSessionBinder(FakeBinder):
    """Refuses one session as belonging to another token, as the control plane does."""

    FOREIGN = "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Y"

    def authenticate(self, token, *, session=None, harness=None):
        if session == self.FOREIGN:
            from nacra.core.errors import PolicyDenied

            raise PolicyDenied(
                "core.session.token",
                "omit X-Nacra-Session (your token's own session is used), or name a new ses_<ULID>",
                f"agent session {session} belongs to another token",
            )
        return super().authenticate(token, session=session, harness=harness)


async def test_foreign_session_is_a_jsonrpc_error(plane, fx, nacra_home) -> None:
    from fastapi import FastAPI
    from mcp.shared.exceptions import MCPError

    app = FastAPI()
    app.mount("/mcp", create_http_app(ForeignSessionBinder(plane, fx, load_config(nacra_home, env={}))))
    for url in _serve(app):
        headers = {"Authorization": f"Bearer {ALICE}", "X-Nacra-Session": ForeignSessionBinder.FOREIGN}
        raw = httpx.post(url + "/", json=INIT, headers={**ACCEPT, **headers})
        assert raw.status_code == 200
        wire = raw.json()["error"]["data"]["error"]
        assert wire["code"] == "policy_denied" and wire["rule"] == "core.session.token"
        with pytest.raises(BaseException) as caught:  # what an MCP client shows: the reason, not -32603
            async with Client(_transport(url + "/", **headers), mode="legacy") as client:
                await client.list_tools()
        found = _first(caught.value, MCPError)
        assert found is not None and "belongs to another token" in str(found)
        assert found.error.data["error"]["fix"].startswith("omit X-Nacra-Session")


def _first(exc: BaseException, kind: type[BaseException]):  # type: ignore[no-untyped-def]
    """``exc`` or the first exception of ``kind`` inside an exception group."""
    if isinstance(exc, kind):
        return exc
    for inner in getattr(exc, "exceptions", ()):
        found = _first(inner, kind)
        if found is not None:
            return found
    return None


async def test_mcp_body_cap_follows_limits_request_max_bytes(plane, fx, nacra_home) -> None:
    """R7-RT-7 / R7-MCP-4 / R7 C15 (and A4): one setting, limits.request_max_bytes, bounds /v1 and
    /mcp: with 2 MiB set, a 3 MiB tools/call is refused (max_bytes 2097152, naming the setting)
    without reaching the tool, where it used to be read and parsed up to the SDK's fixed 4 MiB."""
    from fastapi import FastAPI

    cfg = load_config(nacra_home, env={})
    cfg = cfg.model_copy(update={"limits": cfg.limits.model_copy(update={"request_max_bytes": 2 << 20})})
    mcp = create_http_app(FakeBinder(plane, fx, cfg))
    assert mcp.max_request_bytes == 2 << 20
    app = FastAPI()
    app.mount("/mcp", mcp)
    for url in _serve(app):
        async with Client(_transport(url + "/", Authorization=f"Bearer {ALICE}"), mode="legacy") as client:
            spec = "x" * (3 << 20)
            result = await client.call_tool("campaign_apply", {"spec": spec, "op_id": "campaign.plan:3m"})
            assert result.is_error
            error = result.structured_content["error"]
            assert error["code"] == "invalid" and error["max_bytes"] == 2 << 20
            assert (
                "limits.request_max_bytes" in error["message"] and "limits.request_max_bytes" in error["fix"]
            )
            assert not (await client.call_tool("brief", {})).is_error  # under the limit: as before
    assert plane.calls_to("campaign_apply") == []
    assert McpHttpApp(plane.for_token).max_request_bytes == 4 << 20  # without limits: the SDK's


def _drive_mcp(app, receive, headers=()):  # type: ignore[no-untyped-def]
    """One POST straight into the MCP endpoint's ASGI app: status, response headers, JSON body."""
    import json

    import anyio

    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", f"Bearer {ALICE}".encode()),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json, text/event-stream"),
            *headers,
        ],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
    }
    anyio.run(app, scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], dict(start.get("headers", [])), json.loads(body)


def _stalling(first: bytes):  # type: ignore[no-untyped-def]
    import anyio

    sent = [False]

    async def receive() -> dict:
        if not sent[0]:
            sent[0] = True
            return {"type": "http.request", "body": first, "more_body": True}
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    return receive


def test_a_stalled_mcp_body_is_answered_with_a_timeout(plane) -> None:
    """R7 C06 on /mcp: a body that stops coming is answered after limits.request_body_timeout_s
    with the timeout wire form (its JSON-RPC id answered when it came first, else HTTP 408) and
    Connection: close, as on /v1, instead of being waited for."""
    import time

    from nacra.core.config import LimitConfig

    app = McpHttpApp(plane.for_token, limits=LimitConfig(request_body_timeout_s=0.3))
    call = b'{"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "brief", "argu'
    started = time.monotonic()
    status, headers, body = _drive_mcp(app, _stalling(call))
    assert 0.25 <= time.monotonic() - started < 5
    assert status == 200 and body["id"] == 9 and headers[b"connection"] == b"close"
    error = body["result"]["structuredContent"]["error"]
    assert error["code"] == "timeout" and error["limit"] == "limits.request_body_timeout_s"
    assert error["received"] == len(call) and error["fix"]
    status, headers, body = _drive_mcp(app, _stalling(b'{"params": {"pad": "'))
    assert status == 408 and body["error"]["code"] == "timeout" and headers[b"connection"] == b"close"
    assert plane.calls_to("brief") == []


BOB = "sk-test-FAKE-bob-agent"
LISTED = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}


def _open(url: str, token: str) -> httpx.Response:
    return httpx.post(url, json=INIT, headers={**ACCEPT, "Authorization": f"Bearer {token}"})


def _use(url: str, token: str, session: str) -> httpx.Response:
    headers = {**ACCEPT, "Authorization": f"Bearer {token}", "Mcp-Session-Id": session}
    return httpx.post(url, json=LISTED, headers=headers)


def test_one_token_keeps_at_most_mcp_sessions_per_token(plane) -> None:
    """R8 C06: each initialize kept a 30-minute session with no per-token bound, so one token could
    hold the SDK's 10,000 and lock every other caller out. A token's least recently used session is
    now ended past limits.mcp_sessions_per_token (its id then gets the reconnect answer, saying why),
    other tokens are untouched, and the SDK gets the idle timeout and total bound."""
    from nacra.core.config import LimitConfig
    from nacra.mcp.http import STALE_SESSION_FIX

    limits = LimitConfig(mcp_sessions_per_token=16, mcp_session_idle_s=600, mcp_sessions_max=100)
    app = McpHttpApp(plane.for_token, limits=limits)
    manager = app.server.session_manager
    assert manager.session_idle_timeout == 600
    assert manager.max_sessions > 100  # a backstop above Nacra's own bound (round 9 C11)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        bob = _open(url, BOB).headers["mcp-session-id"]
        first = _open(url, ALICE).headers["mcp-session-id"]
        ids = []
        for _ in range(39):  # 40 initialize calls in all
            ids.append(_open(url, ALICE).headers["mcp-session-id"])
            assert _use(url, ALICE, first).status_code == 200  # in use: never the least recent
        assert len(app._live_sessions()) == 16 + 1  # ALICE's 16 and BOB's one
        for session in ids[-15:]:
            assert _use(url, ALICE, session).status_code == 200
        ended = _use(url, ALICE, ids[0])
        assert ended.status_code == 404
        error = ended.json()["error"]
        assert "limits.mcp_sessions_per_token (16)" in error["message"]
        assert error["data"]["error"]["fix"] == STALE_SESSION_FIX
        assert _use(url, BOB, bob).status_code == 200  # another token's session is untouched
        assert _open(url, BOB).status_code == 200
    finally:
        next(served, None)


def test_mcp_sessions_max_and_unused_sessions(plane) -> None:
    """R8 C06: past limits.mcp_sessions_max a new session for which no room can be made is refused
    with the unavailable wire form (naming the setting and, round 9 C11, how many the caller's user
    holds); a session with no request after its initialize ends once it is
    limits.mcp_session_unused_s old, which makes room."""
    from nacra.core.config import LimitConfig

    carol = "sk-test-FAKE-carol-agent"
    limits = LimitConfig(mcp_sessions_max=2, mcp_session_unused_s=0.5)
    app = McpHttpApp(plane.for_token, limits=limits)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        used = _open(url, ALICE).headers["mcp-session-id"]
        assert _use(url, ALICE, used).status_code == 200
        unused = _open(url, BOB).headers["mcp-session-id"]
        time.sleep(0.6)
        assert _open(url, carol).status_code == 200  # the unused session was ended to make room
        gone = _use(url, BOB, unused)
        assert gone.status_code == 404 and "limits.mcp_session_unused_s" in gone.json()["error"]["message"]
        assert _use(url, ALICE, used).status_code == 200
        # Room is made only from sessions that are open: two being opened for another user (no
        # answer yet) leave none, and the new one is refused.
        app._sessions.admit("tok_other", "zed", 99)
        app._sessions.admit("tok_other", "zed", 99)
        for session in list(app._live_sessions()):  # uncounted (still open): only zed's two count
            app._sessions._forget(session)
        refused = _open(url, BOB)
        error = refused.json()["error"]
        assert error["data"]["error"]["code"] == "unavailable"
        assert error["data"]["error"]["held"] == 0
        assert "limits.mcp_sessions_max (2)" in error["message"] and "your user holds 0" in error["message"]
    finally:
        next(served, None)


def test_one_user_cannot_fill_mcp_sessions_max_with_many_tokens(plane, monkeypatch) -> None:
    """Round 8 review: sessions were bounded per token, but any user may mint tokens, so one user
    with several tokens could hold limits.mcp_sessions_max and every new initialize, from any
    user, got 503. At the total bound the least recently used session of the user holding the most
    is now ended to make room for a user holding fewer (its id gets the reconnect answer, saying
    why). (Round 9 C11: a caller whose user holds the most now ends its own least recently used
    session instead of being refused; see test_mcp_session_admission_rotates_the_callers_own.)"""
    import sys

    from nacra.core.config import LimitConfig

    tokens = sys.modules[type(plane).__module__].TOKENS  # the fake plane's token table
    for i in range(3):
        monkeypatch.setitem(
            tokens,
            f"sk-test-FAKE-bob-extra-{i}",
            tokens[BOB].model_copy(update={"token_id": f"tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B{i}X"}),
        )
    limits = LimitConfig(mcp_sessions_per_token=2, mcp_sessions_max=6, mcp_session_idle_s=600)
    app = McpHttpApp(plane.for_token, limits=limits)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        bobs = []
        for token in [BOB, *(f"sk-test-FAKE-bob-extra-{i}" for i in range(2))]:
            for _ in range(2):  # two per token, within mcp_sessions_per_token
                opened = _open(url, token)
                if opened.status_code == 200 and "mcp-session-id" in opened.headers:
                    session = opened.headers["mcp-session-id"]
                    assert _use(url, token, session).status_code == 200  # in use, not unused
                    bobs.append((token, session))
        assert len(app._live_sessions()) == 6
        alice = _open(url, ALICE)
        assert alice.status_code == 200 and "mcp-session-id" in alice.headers
        assert len(app._live_sessions()) == 6
        token, oldest = bobs[0]
        gone = _use(url, token, oldest)
        assert gone.status_code == 404 and "limits.mcp_sessions_max (6)" in gone.json()["error"]["message"]
        for token, session in bobs[1:]:
            assert _use(url, token, session).status_code == 200
    finally:
        next(served, None)


def _extra_tokens(plane, monkeypatch, base: str, n: int) -> list[str]:
    """``n`` more tokens of ``base``'s user in the fake plane's token table."""
    import sys

    tokens = sys.modules[type(plane).__module__].TOKENS
    names = []
    for i in range(n):
        name = f"{base}-extra-{i}"
        token_id = f"tok_01JD3Z7K2M8Q4W5X6Y7Z8A{i:02d}{base[-7:-6].upper()}Q"
        monkeypatch.setitem(tokens, name, tokens[base].model_copy(update={"token_id": token_id}))
        names.append(name)
    return names


def test_mcp_session_admission_rotates_the_callers_own(plane, monkeypatch) -> None:
    """Round 9 C11 (R9-SOAK-2, R9-MCP-5): at limits.mcp_sessions_max a token at its per-token bound
    was refused, although opening one more would only end its own least recently used session, and a
    user whose own sessions filled the total could not open one from another token until the idle
    timeout. Now the token rotates its own least recently used session (the total is unchanged), and
    a caller whose user holds the most ends that user's own least recently used one; both ended ids
    get the reconnect 404 saying why. Other users' sessions are untouched."""
    from nacra.core.config import LimitConfig

    other = _extra_tokens(plane, monkeypatch, ALICE, 1)[0]
    limits = LimitConfig(mcp_sessions_per_token=3, mcp_sessions_max=4, mcp_session_idle_s=600)
    app = McpHttpApp(plane.for_token, limits=limits)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        bob = _open(url, BOB).headers["mcp-session-id"]
        assert _use(url, BOB, bob).status_code == 200
        alice = []
        for _ in range(3):
            session = _open(url, ALICE).headers["mcp-session-id"]
            assert _use(url, ALICE, session).status_code == 200
            alice.append(session)
        assert len(app._live_sessions()) == 4  # the total bound, alice's token at its own
        rotated = _open(url, ALICE)
        assert rotated.status_code == 200 and "mcp-session-id" in rotated.headers
        assert len(app._live_sessions()) == 4
        gone = _use(url, ALICE, alice[0])
        assert gone.status_code == 404
        assert "limits.mcp_sessions_per_token (3)" in gone.json()["error"]["message"]
        fresh = _open(url, other)  # another token of alice, who holds the most: her own LRU ends
        assert fresh.status_code == 200 and "mcp-session-id" in fresh.headers
        gone = _use(url, ALICE, alice[1])
        assert gone.status_code == 404
        message = gone.json()["error"]["message"]
        assert "limits.mcp_sessions_max (4)" in message and "same user" in message
        assert _use(url, BOB, bob).status_code == 200  # bob holds fewer: never touched
        assert _use(url, ALICE, alice[2]).status_code == 200
        assert len(app._live_sessions()) == 4
    finally:
        next(served, None)


def test_parallel_initializes_at_the_cap_are_admitted_atomically(plane, monkeypatch) -> None:
    """Round 9 C11 (R9-RT-6): parallel initializes at limits.mcp_sessions_max all passed the check
    before any session opened and then hit the SDK's own max_sessions (a raw 503, JSON-RPC -32603),
    and the caller ended with more sessions than the others. Admission is now decided at once, so
    every initialize gets a session or Nacra's own answer, the total never passes the bound and
    the caller ends with no more than the others held."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from nacra.core.config import LimitConfig

    tokens = sys.modules[type(plane).__module__].TOKENS
    carol = "sk-test-FAKE-carol-agent"
    erin = [f"sk-test-FAKE-erin-{i}" for i in range(30)]
    for i, name in enumerate(erin):
        principal = tokens[carol].model_copy(
            update={"user": "erin", "token_id": f"tok_01JD3Z7K2M8Q4W5X6Y7Z8A{i:02d}EE"}
        )
        monkeypatch.setitem(tokens, name, principal)
    limits = LimitConfig(mcp_sessions_per_token=4, mcp_sessions_max=12, mcp_session_idle_s=600)
    app = McpHttpApp(plane.for_token, limits=limits)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        held = []
        for token in (ALICE, BOB, carol):
            for _ in range(4):
                session = _open(url, token).headers["mcp-session-id"]
                assert _use(url, token, session).status_code == 200
                held.append(session)
        assert len(app._live_sessions()) == 12
        with ThreadPoolExecutor(max_workers=30) as pool:
            answers = list(pool.map(lambda token: _open(url, token), erin))
        for answer in answers:
            assert answer.status_code == 200, answer.text
            error = answer.json().get("error") if "mcp-session-id" not in answer.headers else None
            assert error is None or error["data"]["error"]["code"] == "unavailable", error
        assert len(app._live_sessions()) <= 12
        users = [app._sessions._user.get(s) for s in app._live_sessions()]
        assert users.count("erin") <= max(users.count(u) for u in ("alice", "bob", "carol")) + 1
    finally:
        next(served, None)


def test_a_session_answers_only_the_token_that_opened_it(plane) -> None:
    """Round 9 C12 (R9-RT-3): any valid token could use or DELETE another token's MCP session by its
    id. A request with a session another token opened now gets the same 404 as an unknown session
    (it says nothing about the session), does not touch it, and the owner's next call works."""
    app = McpHttpApp(plane.for_token)
    served = _serve(app.starlette_app())
    url = next(served)
    try:
        mine = _open(url, ALICE).headers["mcp-session-id"]
        assert _use(url, ALICE, mine).status_code == 200
        order = list(app._sessions._by_user["alice"])
        foreign = _use(url, BOB, mine)
        assert foreign.status_code == 404
        unknown = _use(url, BOB, "0" * 32)
        assert foreign.json()["error"] == unknown.json()["error"]
        headers = {**ACCEPT, "Authorization": f"Bearer {BOB}", "Mcp-Session-Id": mine}
        assert httpx.delete(url, headers=headers).status_code == 404
        assert list(app._sessions._by_user["alice"]) == order
        assert app._sessions._unused.get(mine) is None
        assert _use(url, ALICE, mine).status_code == 200
    finally:
        next(served, None)


def test_sdk_session_logs_do_not_carry_session_ids_at_info() -> None:
    """Round 9 C12: the SDK logs each session id at INFO; its session loggers start at WARNING."""
    import logging

    from nacra.core.config import LimitConfig

    for name in ("mcp.server.streamable_http_manager", "mcp.server.streamable_http"):
        logging.getLogger(name).setLevel(logging.NOTSET)
    McpHttpApp(lambda caller: None, limits=LimitConfig())  # type: ignore[arg-type,return-value]
    for name in ("mcp.server.streamable_http_manager", "mcp.server.streamable_http"):
        assert logging.getLogger(name).level == logging.WARNING
    logging.getLogger("mcp.server.streamable_http").setLevel(logging.DEBUG)  # a host's own choice stays
    McpHttpApp(lambda caller: None, limits=LimitConfig())  # type: ignore[arg-type,return-value]
    assert logging.getLogger("mcp.server.streamable_http").level == logging.DEBUG
    logging.getLogger("mcp.server.streamable_http").setLevel(logging.WARNING)


def test_a_session_with_a_call_in_flight_is_not_evicted_first(plane, monkeypatch) -> None:
    """Round 9 C13 (R9-MCP-1): sessions were ordered by when their last request started, so the
    session of a long events_wait was the least recently used one and was ended mid-poll (its call got
    an empty stream). A session with a request in flight now counts as in use: the idle one is ended
    instead, and when every one is in flight the ended session's call still gets its own answer."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from nacra.core.config import LimitConfig

    conftest = sys_modules_of(plane)
    gate = threading.Event()
    real = conftest.FakeControl.events_wait

    def slow(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        gate.wait(10)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(conftest.FakeControl, "events_wait", slow)
    limits = LimitConfig(mcp_sessions_per_token=2, mcp_session_idle_s=600)
    app = McpHttpApp(plane.for_token, limits=limits, json_response=False)
    served = _serve(app.starlette_app())
    url = next(served)
    wait = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "events_wait", "arguments": {"since_seq": 0, "timeout_s": 5}},
    }
    try:
        polling = _open(url, ALICE).headers["mcp-session-id"]
        _notify(url, ALICE, polling)
        headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}", "Mcp-Session-Id": polling}
        with ThreadPoolExecutor(max_workers=1) as pool:
            call = pool.submit(httpx.post, url, json=wait, headers=headers, timeout=30)
            deadline = time.monotonic() + 5
            while not app._sessions.busy(polling) and time.monotonic() < deadline:
                time.sleep(0.02)
            idle = _open(url, ALICE).headers["mcp-session-id"]
            assert _use(url, ALICE, idle).status_code == 200  # used after the poll started
            third = _open(url, ALICE)  # one past the bound: the idle one ends, not the polling one
            assert third.status_code == 200
            assert _use(url, ALICE, idle).status_code == 404
            assert polling in app._live_sessions()
            fourth = _open(url, ALICE).headers["mcp-session-id"]  # all idle but the poll: third ends
            assert _use(url, ALICE, fourth).status_code == 200
            fifth = _open(url, ALICE)  # now only the poll and fourth (just used): fourth is idle
            assert fifth.status_code == 200 and polling in app._live_sessions()
            gate.set()
            answer = call.result(timeout=20)
        assert answer.status_code == 200 and '"id":7' in answer.text and "result" in answer.text
    finally:
        gate.set()
        next(served, None)


def test_an_ended_session_answers_its_call_in_flight(plane, monkeypatch) -> None:
    """Round 9 C13: when the session that must end has a request in flight (every session of the
    token is busy), it is forgotten at once (its id answers the reconnect 404) but its transport
    stays until that request is answered, so the call gets its own result, not an empty stream."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from nacra.core.config import LimitConfig

    conftest = sys_modules_of(plane)
    gate = threading.Event()
    real = conftest.FakeControl.events_wait

    def slow(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        gate.wait(10)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(conftest.FakeControl, "events_wait", slow)
    app = McpHttpApp(plane.for_token, limits=LimitConfig(mcp_sessions_per_token=1, mcp_session_idle_s=600))
    served = _serve(app.starlette_app())
    url = next(served)
    wait = {
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {"name": "events_wait", "arguments": {"since_seq": 0, "timeout_s": 5}},
    }
    try:
        polling = _open(url, ALICE).headers["mcp-session-id"]
        _notify(url, ALICE, polling)
        headers = {**ACCEPT, "Authorization": f"Bearer {ALICE}", "Mcp-Session-Id": polling}
        with ThreadPoolExecutor(max_workers=1) as pool:
            call = pool.submit(httpx.post, url, json=wait, headers=headers, timeout=30)
            deadline = time.monotonic() + 5
            while not app._sessions.busy(polling) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert _open(url, ALICE).status_code == 200  # past the bound of 1: the polling one ends
            assert polling not in app._live_sessions()
            gate.set()
            answer = call.result(timeout=20)
        assert answer.status_code == 200 and '"id":8' in answer.text and "result" in answer.text
        gone = _use(url, ALICE, polling)
        assert gone.status_code == 404 and "limits.mcp_sessions_per_token (1)" in gone.text
        assert app._ending == {}
    finally:
        gate.set()
        next(served, None)


def sys_modules_of(plane):  # type: ignore[no-untyped-def]
    import sys

    return sys.modules[type(plane).__module__]


def _notify(url: str, token: str, session: str) -> None:
    headers = {**ACCEPT, "Authorization": f"Bearer {token}", "Mcp-Session-Id": session}
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert httpx.post(url, json=note, headers=headers).status_code == 202
