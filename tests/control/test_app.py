"""The /v1 app's request bodies: parsed off the event loop (R7 C05), read within time bounds that
answer 408 (R7 C06), and the OpenAPI schema served to a valid token only (R7 A3)."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
import tracemalloc
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

import anyio
import pytest
from control_fakes import ALICE, Env, host_facts, make_env, spec
from starlette.testclient import TestClient

from nacra.control.app import LARGE_BODY_BYTES, create_app
from nacra.control.client import HttpControlClient
from nacra.core import api as core_api
from nacra.core.bundle import UploadKind, UploadObject
from nacra.core.clock import FakeClock
from nacra.core.config import LimitConfig, NacraConfig
from nacra.core.errors import RequestTimeout, error_from_dict
from nacra.core.ids import digest_bytes
from nacra.core.models import Role

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")

Receive = Callable[[], Awaitable[dict[str, Any]]]


def _tokens(env: Env) -> dict[str, str]:
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    issued = {
        "planner": api.token_create(Role.CONTROLLER, env.op(), agent="planner", harness="claude-code").result,
        "worker": api.token_create(Role.WORKER, env.op()).result,
        "viewer": api.token_create(Role.VIEWER, env.op(), user="vic").result,
    }
    return {name: t.token for name, t in issued.items()}


@pytest.fixture
def tokens(env: Env) -> dict[str, str]:
    return _tokens(env)


@pytest.fixture
def quick(config: NacraConfig, clock: FakeClock) -> Iterator[Env]:
    """A control plane whose body time bounds are short: 0.3 s idle, 0.8 s in all."""
    limits = LimitConfig(request_body_timeout_s=0.3, request_body_total_s=0.8)
    environment = make_env(config.model_copy(update={"limits": limits}), clock)
    environment.plane.bootstrap("alice")
    environment.api(ALICE).user_create("vic", [Role.VIEWER], environment.op("user.create"))
    yield environment
    environment.plane.close()


def _drive(
    app: Any, method: str, url: str, token: str, receive: Receive
) -> tuple[int, dict[str, Any], dict[bytes, bytes], float]:
    """Run one request straight through the ASGI app with ``receive`` handing over its body: the
    status, the JSON body, the response headers and the seconds it took."""
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": url,
        "raw_path": url.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), (b"authorization", f"Bearer {token}".encode())],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    started = time.monotonic()
    anyio.run(app, scope, receive, send)
    took = time.monotonic() - started
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], json.loads(body) if body else {}, dict(start.get("headers", [])), took


def _stalling(first: bytes) -> Receive:
    """A body whose client sends ``first`` and then nothing more, keeping the connection open."""
    sent = [False]

    async def receive() -> dict[str, Any]:
        if not sent[0]:
            sent[0] = True
            return {"type": "http.request", "body": first, "more_body": True}
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    return receive


def _trickling(chunk: bytes, every_s: float, count: int | None = None) -> Receive:
    """A body sent as ``count`` chunks (``None``: without end), one every ``every_s``."""
    sent = [0]

    async def receive() -> dict[str, Any]:
        await anyio.sleep(every_s)
        sent[0] += 1
        more = count is None or sent[0] < count
        return {"type": "http.request", "body": chunk, "more_body": more}

    return receive


# ================================================================== C05: parsed off the event loop


def test_v1_body_is_parsed_off_the_event_loop(env: Env, tokens, monkeypatch) -> None:
    """R7-RT-3 / R7 C05 (the inverted triage repro): a /v1 JSON body is parsed in a worker thread,
    small and large alike, never on the event loop; a large one in the one large-body slot."""
    seen: list[tuple[bool, int]] = []

    class Probe(core_api.QueryRequest):
        @classmethod
        def model_validate_json(cls, json_data: Any, **kw: Any) -> Any:  # type: ignore[override]
            try:
                asyncio.get_running_loop()
                on_loop = True
            except RuntimeError:
                on_loop = False
            seen.append((on_loop, len(json_data)))
            return super().model_validate_json(json_data, **kw)

    monkeypatch.setattr(core_api, "QueryRequest", Probe)
    auth = {"Authorization": f"Bearer {tokens['viewer']}", "Content-Type": "application/json"}
    large = b'{"sql": "select 1", "x": [' + b",".join([b"{}"] * (LARGE_BODY_BYTES // 2)) + b"]}"
    assert len(large) > LARGE_BODY_BYTES
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        small = http.post("/v1/results/query", content=b'{"sql": "select 1"}', headers=auth)
        refused = http.post("/v1/results/query", content=large, headers=auth)
    assert small.status_code == 200, small.text
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "invalid"  # extra_forbidden
    assert seen == [(False, 19), (False, len(large))]


def _garbage_after(http: TestClient, body: bytes, auth: dict[str, str], status: int) -> tuple[int, int]:
    """(unreachable objects, bytes still allocated) after three posts of ``body``, with gc off."""
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(3):
            answer = http.post("/v1/results/query", content=body, headers=auth)
            assert answer.status_code == status, answer.text
        retained = tracemalloc.get_traced_memory()[0] - before
        unreachable = gc.collect()
    finally:
        tracemalloc.stop()
        gc.enable()
    return unreachable, retained


def test_a_refused_body_leaves_no_cyclic_garbage(env: Env, tokens) -> None:
    """R8-RT-2 / R8 C02: a /v1 body refused by the schema (here a 4 MiB extra field, sent by a
    viewer) is answered 422 without leaving the parse's exception, its frames and the raw body in
    a reference cycle: the ValidationError never crosses the worker-thread boundary. The test
    client's own transport leaves some cyclic garbage per request, so an accepted body is the
    baseline."""
    auth = {"Authorization": f"Bearer {tokens['viewer']}", "Content-Type": "application/json"}
    body = b'{"sql": "select 1", "x": [' + b"1," * ((2 << 20) - 64) + b"1]}"  # under 4 MiB
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        warm = http.post("/v1/results/query", content=body, headers=auth)
        assert warm.status_code == 422 and warm.json()["error"]["code"] == "invalid"
        assert warm.json()["error"]["errors"][0]["type"] == "extra_forbidden"
        assert "input" not in warm.json()["error"]["errors"][0]  # no slice of the body echoed
        baseline, _ = _garbage_after(http, b'{"sql": "select 1"}', auth, 200)
        unreachable, retained = _garbage_after(http, body, auth, 422)
    assert unreachable < baseline + 20, (unreachable, baseline)  # was about 3x the baseline
    assert retained < len(body) // 4, retained  # no copy of the body is kept


def test_healthz_answers_while_a_large_body_is_parsed(env: Env, tokens, monkeypatch) -> None:
    """R7 C05: while one request's body is parsed (here a stub that takes 1.5 s), /healthz and other
    requests are answered; before, the parse ran on the event loop and held every request."""
    parsing = threading.Event()

    class Slow(core_api.QueryRequest):
        @classmethod
        def model_validate_json(cls, json_data: Any, **kw: Any) -> Any:  # type: ignore[override]
            parsing.set()
            time.sleep(1.5)
            return super().model_validate_json(json_data, **kw)

    monkeypatch.setattr(core_api, "QueryRequest", Slow)
    auth = {"Authorization": f"Bearer {tokens['viewer']}", "Content-Type": "application/json"}
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        answers: list[int] = []
        slow = threading.Thread(
            target=lambda: answers.append(
                http.post("/v1/results/query", content=b'{"sql": "select 1"}', headers=auth).status_code
            )
        )
        slow.start()
        assert parsing.wait(10)
        started = time.monotonic()
        health = http.get("/healthz")
        whoami = http.get("/v1/whoami", headers=auth)
        took = time.monotonic() - started
        slow.join(10)
    assert health.status_code == 200 and whoami.json()["user"] == "vic"
    assert took < 1.0, took  # not held behind the 1.5 s parse
    assert answers == [200]


def test_whoami_answers_while_bundle_reads_fill_their_pool(env: Env, tokens, monkeypatch) -> None:
    """R9-ST-5: a bundle read waiting for the reader's decompression budget held a thread of the
    request pool, so enough of them starved heartbeats, lease polls and commits. Reads now run in
    their own pool: with it full (and more reads queued), /v1/whoami answers at once."""
    from nacra.control.service import ControlService

    release = threading.Event()
    entered: list[int] = []

    def blocked_read(self: Any, trial: str, path: str, *args: Any, **kwargs: Any) -> core_api.RolloutChunk:
        entered.append(1)
        release.wait(10)
        return core_api.RolloutChunk(trial=trial, path=path, offset=0, size=0, data="", eof=True)

    monkeypatch.setattr(ControlService, "rollout_read", blocked_read)
    auth = {"Authorization": f"Bearer {tokens['viewer']}"}
    timer = threading.Timer(3.0, release.set)  # unblocks a regression instead of hanging the test
    timer.start()
    try:
        with TestClient(
            create_app(env.plane, max_threads=2, read_threads=1), base_url="http://testserver"
        ) as http:
            answers: list[int] = []

            def read() -> None:
                url = "/v1/rollouts/tr_x/read?path=output/a.txt"
                answers.append(http.get(url, headers=auth).status_code)

            readers = [threading.Thread(target=read) for _ in range(3)]
            for t in readers:
                t.start()
            deadline = time.monotonic() + 5
            while not entered and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.2)  # let the other reads reach their pool
            started = time.monotonic()
            whoami = http.get("/v1/whoami", headers=auth)
            took = time.monotonic() - started
            assert len(entered) == 1  # one read runs, the others wait without a thread
            release.set()
            for t in readers:
                t.join(10)
    finally:
        timer.cancel()
    assert whoami.json()["user"] == "vic" and took < 1.0, took
    assert answers == [200, 200, 200]


# ================================================================ C06: body time bounds, 408


def test_a_stalled_body_is_answered_408_after_the_idle_timeout(quick: Env) -> None:
    """R7-RT-4 / R7 C06 (the inverted triage repro): a /v1 body that stops coming is answered 408
    (code timeout, Connection: close) after limits.request_body_timeout_s, instead of holding its
    connection and buffered bytes for as long as the client likes."""
    tokens = _tokens(quick)
    app = create_app(quick.plane)
    status, body, headers, took = _drive(
        app, "POST", "/v1/results/query", tokens["viewer"], _stalling(b'{"sql": "select 1", "x": "')
    )
    assert status == 408 and 0.25 <= took < 3, (status, took)
    error = body["error"]
    assert error["code"] == "timeout" and error["limit"] == "limits.request_body_timeout_s"
    assert error["received"] == len(b'{"sql": "select 1", "x": "') and error["idle_s"] == 0.3
    assert "limits.request_body_timeout_s" in error["message"] and error["fix"]
    assert headers[b"connection"] == b"close"
    rebuilt = error_from_dict(error)  # a client rebuilds the class; nothing was done
    assert isinstance(rebuilt, RequestTimeout) and rebuilt.http_status == 408


def test_a_body_that_trickles_is_answered_408_after_the_total_timeout(quick: Env) -> None:
    """R7 C06: a JSON body that keeps sending a few bytes (never idle for the idle bound) is still
    cut once it took limits.request_body_total_s in all."""
    tokens = _tokens(quick)
    status, body, _, took = _drive(
        create_app(quick.plane), "POST", "/v1/journal", tokens["planner"], _trickling(b" ", 0.05)
    )
    assert status == 408 and 0.7 <= took < 4, (status, took)
    assert body["error"]["limit"] == "limits.request_body_total_s" and body["error"]["total_s"] == 0.8


def test_a_body_within_the_bounds_is_read_as_before(quick: Env) -> None:
    tokens = _tokens(quick)
    parts = [b'{"text": "slow but steady",', b' "op_id": "note:slow"}']
    sent = [0]

    async def receive() -> dict[str, Any]:
        await anyio.sleep(0.1)
        sent[0] += 1
        return {"type": "http.request", "body": parts[sent[0] - 1], "more_body": sent[0] < len(parts)}

    status, body, _, _ = _drive(create_app(quick.plane), "POST", "/v1/journal", tokens["planner"], receive)
    assert status == 200, body


def _upload_targets(http: TestClient, token: str, env: Env, *data: bytes) -> list[str]:
    """Proxied upload URLs of a leased trial's objects announcing ``data`` (the fake store never
    presigns)."""
    env.task("t1")
    worker = HttpControlClient("http://testserver", token, http=http)
    host = worker.register_host(host_facts("host-u"), env.op("host.register")).result.id
    env.apply(spec(k=1))
    assignment = worker.lease_trial(host, timeout_s=0)
    assert assignment is not None
    objects = [UploadObject(kind=UploadKind.CAS, digest=digest_bytes(d), size=len(d)) for d in data]
    targets = worker.upload_targets(assignment.trial.id, assignment.lease.id, assignment.lease.epoch, objects)
    return [target.url for target in targets]


def test_an_upload_that_keeps_sending_is_not_cut(quick: Env) -> None:
    """R7 C06: a proxied upload PUT has the idle bound only: one that takes longer than
    limits.request_body_total_s but keeps sending is stored; one that stops sending is 408."""
    tokens = _tokens(quick)
    steady, stalled = b"x" * 12, b"y" * 12
    with TestClient(create_app(quick.plane), base_url="http://testserver") as http:
        urls = _upload_targets(http, tokens["worker"], quick, steady, stalled)
        app = http.app
    status, body, _, took = _drive(app, "PUT", urls[0], tokens["worker"], _trickling(b"x", 0.1, count=12))
    assert status == 204 and took >= 1.0, (status, body, took)  # longer than the 0.8 s total bound
    assert list(quick.blobs.objects.values()) == [steady]
    status, body, headers, _ = _drive(app, "PUT", urls[1], tokens["worker"], _stalling(b"yyyy"))
    assert status == 408 and body["error"]["limit"] == "limits.request_body_timeout_s"
    assert body["error"]["received"] == 4 and headers[b"connection"] == b"close"
    assert list(quick.blobs.objects.values()) == [steady]  # nothing stored for the cut upload


def test_body_time_bounds_are_configurable() -> None:
    from pydantic import ValidationError

    defaults = LimitConfig()
    assert (defaults.request_body_timeout_s, defaults.request_body_total_s) == (30, 120)
    assert LimitConfig(request_body_timeout_s=5, request_body_total_s=600).request_body_total_s == 600
    for bad in ({"request_body_timeout_s": 0}, {"request_body_total_s": -1}):
        with pytest.raises(ValidationError):
            LimitConfig(**bad)


# ======================================================================= A3: /openapi.json


def test_openapi_needs_a_valid_token(env: Env, tokens) -> None:
    """R7 A3: the OpenAPI schema was served to anyone; it now needs a valid token, of any role."""
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        anonymous = http.get("/openapi.json")
        bad = http.get("/openapi.json", headers={"Authorization": "Bearer yhr_not-a-token"})
        schema = http.get("/openapi.json", headers={"Authorization": f"Bearer {tokens['viewer']}"})
        worker = http.get("/openapi.json", headers={"Authorization": f"Bearer {tokens['worker']}"})
        assert http.get("/healthz").status_code == 200  # still open: it reads no data
        assert http.get("/docs").status_code == 404 and http.get("/redoc").status_code == 404
    assert anonymous.status_code == 401 and anonymous.json()["error"]["code"] == "unauthorized"
    assert "WWW-Authenticate" in anonymous.headers and bad.status_code == 401
    assert schema.status_code == 200 and worker.status_code == 200
    paths = schema.json()["paths"]
    assert "/v1/brief" in paths and "/openapi.json" not in paths and "/healthz" not in paths


# ================================================================== /healthz entries are documented


def test_every_healthz_entry_is_named_in_interfaces_section_4(env: Env, monkeypatch) -> None:
    """R7 merge (G2 follow-up): /healthz grew a ``catalog`` entry (C24) next to ``database`` and
    ``store``. Section 4's healthz sentence names every top-level key the handler can set, and only
    the database decides between 200 and 503; a store or catalog failure does not."""
    import inspect
    import re
    from pathlib import Path

    from nacra.control import app as app_module

    source = inspect.getsource(app_module.create_app)
    handler = source[source.index("async def healthz") : source.index('add_api_route("/healthz"')]
    keys = set(re.findall(r'body\["(\w+)"\]', handler)) | set(
        re.findall(r'"(\w+)": ', handler.split("body:")[1].split("\n")[0])
    )
    assert keys == {"ok", "version", "api_revision", "home_id", "database", "store", "catalog"}, keys
    interfaces = " ".join(
        (Path(__file__).resolve().parents[2] / "docs" / "INTERFACES.md").read_text().split()
    )
    sentence = interfaces[interfaces.index("Until a write succeeds again `GET /healthz` answers 503") :][:700]
    for key in sorted(keys - {"ok"}):
        assert f"`{key}" in sentence, key
    assert "neither makes it answer 503" in sentence

    class FailingCatalog:
        def compaction_failure(self) -> dict[str, object]:
            return {"ok": False, "tables": {"trials": 70}, "error": "out of memory"}

    class FailingStore:
        def health(self) -> dict[str, object]:
            return {"name": "hot", "ok": False, "error": "refused"}

    monkeypatch.setattr(env.plane.components, "catalog", FailingCatalog())
    monkeypatch.setattr(env.plane.components, "blobs", FailingStore())
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        health = http.get("/healthz")
    assert health.status_code == 200 and set(health.json()) == keys
    assert health.json()["catalog"]["ok"] is False and health.json()["store"]["ok"] is False


def test_the_api_revision_is_computed_when_the_app_is_built(env: Env) -> None:
    """Round 8 review: api_revision() is cached but was first computed by the first /healthz, an
    async route, so about 0.2 s of schema generation held every request on the event loop. The app
    computes it when it is built."""
    from nacra.core.api import api_revision

    api_revision.cache_clear()
    create_app(env.plane)
    assert api_revision.cache_info().currsize == 1
