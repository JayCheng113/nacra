"""The HTTP API through HttpControlClient: same results and the same error classes as in-process."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest
from control_fakes import ALICE, Env, host_facts, spec
from starlette.testclient import TestClient

from nacra.control.app import create_app
from nacra.control.client import HttpControlClient
from nacra.core.api import ROUTES, PlacementRequest
from nacra.core.bundle import BundleRef, ScrubReport, UploadKind, UploadObject, bundle_key
from nacra.core.errors import (
    CampaignControlled,
    Forbidden,
    InvalidRequest,
    LeaseLost,
    NotFound,
    PolicyDenied,
    Unauthorized,
)
from nacra.core.ids import digest_bytes
from nacra.core.interfaces import ControlAPI, WorkerAPI
from nacra.core.models import (
    Classification,
    ClassKind,
    Outcome,
    OutcomeStatus,
    PolicyHook,
    Role,
    TrialPhase,
    TrialState,
)

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


@pytest.fixture
def http(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(env.plane), base_url="http://testserver") as client:
        yield client


@pytest.fixture
def tokens(env: Env) -> dict[str, str]:
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    issued = {
        "planner": api.token_create(Role.CONTROLLER, env.op(), agent="planner", harness="claude-code").result,
        "second": api.token_create(Role.CONTROLLER, env.op(), agent="second", harness="codex").result,
        "worker": api.token_create(Role.WORKER, env.op()).result,
        "owner": api.token_create(Role.OWNER, env.op()).result,
        "viewer": api.token_create(Role.VIEWER, env.op(), user="vic").result,
    }
    return {name: t.token for name, t in issued.items()}


def client(http: TestClient, token: str, **kw) -> HttpControlClient:
    return HttpControlClient("http://testserver", token, http=http, **kw)


def test_every_route_is_served(http: TestClient) -> None:
    served = {(m, r.path) for r in http.app.routes if hasattr(r, "methods") for m in r.methods}
    for route in ROUTES:
        assert (route.method, "/v1" + route.path) in served


def test_client_implements_both_protocols(http: TestClient, tokens) -> None:
    c = client(http, tokens["planner"])
    assert isinstance(c, ControlAPI) and isinstance(c, WorkerAPI)


def test_auth_principal_and_errors(http: TestClient, tokens, env: Env) -> None:
    planner = client(http, tokens["planner"])
    me = planner.whoami()
    assert me.user == "alice" and me.is_agent and me.harness == "claude-code"
    shim = client(http, tokens["owner"], session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Q", harness="gemini-cli")
    assert shim.whoami().agent_session == "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Q"
    with pytest.raises(Unauthorized):
        client(http, "yhr_wrong").health()
    with pytest.raises(Forbidden) as err:
        client(http, tokens["viewer"]).journal_append("x", "journal.note:1")
    assert err.value.details["role"] == "viewer"
    with pytest.raises(PolicyDenied) as err:
        shim.decision_ratify("D-1", "decision.ratify:1")  # an agent session, even with an owner token
    assert err.value.rule == "core.principal.human_only"
    with pytest.raises(NotFound):
        planner.trial_get("tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    response = http.get("/v1/nope", headers={"Authorization": f"Bearer {tokens['planner']}"})
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"
    response = http.post(
        "/v1/journal", content=b"{bad json", headers={"Authorization": f"Bearer {tokens['planner']}"}
    )
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid"
    assert planner.health().seq == env.plane.events.head_seq()


def test_controller_and_campaign_over_http(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    planner = client(http, tokens["planner"])
    second = client(http, tokens["second"])
    lease = planner.controller_acquire("camp", "controller.acquire:camp").result
    with pytest.raises(CampaignControlled) as err:
        second.controller_acquire("camp", "controller.acquire:camp2")
    assert err.value.details["holder"] == lease.holder.label
    campaign = spec(k=2)
    plan = planner.campaign_apply(campaign, "campaign.apply:dry").result
    assert len(plan.create) == 2
    applied = planner.campaign_apply(campaign, "campaign.apply:go", dry_run=False)
    assert applied.result.applied and not applied.replayed
    assert planner.campaign_apply(campaign, "campaign.apply:go", dry_run=False).replayed
    assert len(planner.trial_list(campaign="camp", state="queued")) == 2
    assert planner.campaign_get("camp").controller.id == lease.id
    assert [t.name for t in planner.task_list(labels={"suite": "toy"})] == ["t1"]
    assert planner.task_list(labels={"suite": "other"}) == []
    detail = planner.task_get("t1")
    assert detail.is_head and detail.version.task == "t1"
    explanation = planner.explain_placement(
        request=PlacementRequest(task="t1", arm="model-a", campaign="camp")
    )
    assert explanation.hosts == [] and explanation.would_choose is None
    brief = planner.brief(budget_tokens=4000)
    assert brief.progress["camp"].states["queued"] == 2
    page = planner.events_wait(0, kinds=["campaign."], timeout_s=0)
    assert [e.kind for e in page.events] == ["campaign.planned", "campaign.applied"]
    policy = planner.policy_put("p", PolicyHook.PLACEMENT, "True", "policy.put:p").result
    assert [p.name for p in planner.policy_list()] == [policy.name]


def test_worker_flow_over_http(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.apply_as_human(spec(k=1, policies={"confirm": ["confirm_completed"]}))
    worker = client(http, tokens["worker"])
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=1).result
    assert worker.report_facts(host.id, host_facts("host-h")).id == host.id
    assignment = worker.lease_trial(host.id, timeout_s=1)
    assert assignment is not None and assignment.trial.state is TrialState.LEASED
    assert worker.lease_trial(host.id, timeout_s=0) is None  # HTTP 204
    trial = assignment.trial
    archive = worker.task_archive("t1", trial.spec.task_version)
    assert archive.startswith(b"environment/")
    import io

    streamed = io.BytesIO()
    assert worker.task_archive_to("t1", trial.spec.task_version, streamed) == len(archive)
    assert streamed.getvalue() == archive  # the same archive, written as it arrives
    with pytest.raises(NotFound):
        worker.task_archive_to("nope", trial.spec.task_version, io.BytesIO())
    lease = worker.heartbeat(
        trial.id, assignment.lease.id, assignment.lease.epoch, phase=TrialPhase.UPLOADING
    )
    assert lease.id == assignment.lease.id
    data = b"seekable bundle bytes"
    digest = digest_bytes(data)
    (target,) = worker.upload_targets(
        trial.id, lease.id, lease.epoch, [UploadObject(kind=UploadKind.BUNDLE, digest=digest, size=len(data))]
    )
    assert target.url.startswith("/v1/uploads/up_")
    with pytest.raises(InvalidRequest):
        worker.put_upload(target, b"other bytes")
    worker.put_upload(target, data)
    assert env.blobs.objects[bundle_key(trial.id, 1)] == data
    env.bundles.members[trial.id] = {"output/a.txt": b"\xff\xfe binary"}
    ref = BundleRef(
        trial=trial.id,
        attempt=1,
        key=bundle_key(trial.id, 1),
        digest=digest,
        size=len(data),
        index_digest=digest_bytes(b"i"),
        entries=1,
    )
    committed = worker.commit_trial(
        trial.id,
        lease.id,
        lease.epoch,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=0.75),
        classification=Classification(kind=ClassKind.OK),
        bundle=ref,
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts("host-h").digest(),
        op_id="trial.commit:1",
    ).result
    assert committed.state is TrialState.COMMITTED and committed.reward == 0.75
    with pytest.raises(LeaseLost):
        worker.heartbeat(trial.id, lease.id, lease.epoch)
    viewer = client(http, tokens["viewer"])
    chunk = viewer.rollout_read(trial.id, "output/a.txt")
    assert chunk.encoding == "base64" and chunk.eof and chunk.untrusted
    assert [e.path for e in viewer.rollout_list(trial.id)] == ["output/a.txt"]
    env.bundles.attempts[(trial.id, 7)] = {"output/old.txt": b"older"}  # ?attempt= reaches the reader
    older = viewer.rollout_read(trial.id, "output/old.txt", attempt=7)
    assert (older.attempt, older.data) == (7, "older")
    assert [e.path for e in viewer.rollout_list(trial.id, attempt=7)] == ["output/old.txt"]
    explanation = viewer.explain_placement(trial=trial.id)
    assert explanation.trial == trial.id and len(explanation.hosts) == 1


def test_a_lease_poll_retried_over_http_gets_its_lease_back(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=2))
    worker = client(http, tokens["worker"])
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=2).result
    first = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h1")
    again = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h1")  # its answer was lost
    assert first is not None and again is not None and again.lease.id == first.lease.id
    other = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h2")
    assert other is not None and other.trial.id != first.trial.id


def test_events_long_poll_over_http(http: TestClient, tokens, env: Env) -> None:
    planner = client(http, tokens["planner"])
    since = planner.health().seq

    def later() -> None:
        time.sleep(0.2)
        env.api(env.plane.authenticate(tokens["second"])).journal_append("hello", "journal.note:x")

    thread = threading.Thread(target=later)
    thread.start()
    page = planner.events_wait(since, kinds=["journal."], timeout_s=5)
    thread.join()
    assert not page.timed_out and page.events[0].data["note"]["text"] == "hello"


def test_agents_list_only_their_own_token_and_never_a_digest(http: TestClient, tokens, env: Env) -> None:
    planner = client(http, tokens["planner"])
    me = planner.whoami()
    (listed,) = planner.token_list()
    assert listed.id == me.token_id and listed.secret_hash is None
    raw = http.get("/v1/tokens", headers={"Authorization": f"Bearer {tokens['planner']}"}).json()
    assert len(raw) == 1 and raw[0].get("secret_hash") is None
    owner = client(http, tokens["owner"])
    assert len(owner.token_list()) == 5 and all(t.secret_hash is None for t in owner.token_list())
    with pytest.raises(PolicyDenied) as err:  # an agent revokes only its own token
        planner.token_revoke(owner.whoami().token_id, "token.revoke:owner")
    assert err.value.rule == "core.principal.human_only"
    assert owner.whoami().role is Role.OWNER  # still authenticates
    assert planner.token_revoke(me.token_id, "token.revoke:self").result.revoked
    with pytest.raises(Unauthorized, match="revoked"):
        planner.whoami()


@pytest.mark.parametrize(
    ("kind", "status", "outcome"),
    [
        (UploadKind.CAS, 412, None),  # another uploader stored the object first: dedupe, not failure
        (UploadKind.CAS, 409, None),
        (UploadKind.CAS, 200, None),
        (UploadKind.BUNDLE, 412, "upload_refused"),
        (UploadKind.CAS, 403, "upload_refused"),
        (UploadKind.BUNDLE, 503, "transient"),
    ],
)
def test_presigned_upload_statuses(
    http: TestClient,
    tokens,
    monkeypatch: pytest.MonkeyPatch,
    kind: UploadKind,
    status: int,
    outcome: str | None,
) -> None:
    import httpx

    from nacra.core.bundle import UploadTarget
    from nacra.core.errors import Conflict, NacraError

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        assert "authorization" not in request.headers  # never the Nacra token
        return httpx.Response(status)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    target = UploadTarget(
        kind=kind,
        digest=digest_bytes(b"blob"),
        key="cas/blake3/00/00/x",
        url="https://bucket.example.org/cas/x?X-Amz-Signature=FAKE",
    )
    worker = client(http, tokens["worker"])
    if outcome is None:
        assert worker.put_upload(target, b"blob") is None
    elif outcome == "upload_refused":
        with pytest.raises(Conflict) as err:
            worker.put_upload(target, b"blob")
        assert err.value.details["reason"] == "upload_refused" and err.value.http_status < 500
    else:
        with pytest.raises(NacraError) as err:
            worker.put_upload(target, b"blob")
        assert err.value.http_status >= 500  # the worker retries these
    assert calls == ["PUT"]


def test_a_sized_upload_stream_is_sent_with_its_content_length_and_never_past_it(
    http: TestClient, tokens, monkeypatch, tmp_path
) -> None:
    """Round 11 review (C03): a stream that knows its length (the worker's reader of a checked spool
    member) goes out with a fixed Content-Length, not chunked, and a reader that raises because its
    file grew ends the upload with that error before the body is complete."""
    import io

    import httpx

    from nacra.core.bundle import UploadTarget
    from nacra.core.interfaces import OutputChanged

    seen: list[tuple[str | None, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        seen.append((request.headers.get("content-length"), body))
        return httpx.Response(200)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    target = UploadTarget(
        kind=UploadKind.CAS,
        digest=digest_bytes(b"blob"),
        key="cas/blake3/00/00/x",
        url="https://bucket.example.org/cas/x?X-Amz-Signature=FAKE",
    )

    class Sized(io.BytesIO):
        content_length = 4

    class Grown(io.RawIOBase):
        content_length = 4

        def readable(self) -> bool:
            return True

        def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
            raise OutputChanged("output/x", "more than its 4 bytes")

    worker = client(http, tokens["worker"])
    worker.put_upload(target, Sized(b"blob"))
    assert seen == [("4", b"blob")]
    with pytest.raises(OutputChanged):
        worker.put_upload(target, Grown())
    assert len(seen) == 1  # nothing reached the backend


def test_a_proxied_upload_is_spooled_once(http: TestClient, tokens, env: Env, monkeypatch) -> None:
    import tempfile

    from nacra.control import app as app_module
    from nacra.control import service as service_module

    spools: list[object] = []
    real = tempfile.SpooledTemporaryFile

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        spool = real(*args, **kwargs)
        spools.append(spool)
        return spool

    monkeypatch.setattr(app_module.tempfile, "SpooledTemporaryFile", counting)
    monkeypatch.setattr(service_module.tempfile, "SpooledTemporaryFile", counting)
    received: list[type] = []
    original_put = env.blobs.put

    def put(key, data):  # type: ignore[no-untyped-def]
        received.append(type(data))
        original_put(key, data)

    monkeypatch.setattr(env.blobs, "put", put)
    env.task("t1")
    worker = client(http, tokens["worker"])
    host = worker.register_host(host_facts(), env.op("host.register")).result.id
    env.apply(spec(k=1))
    assignment = worker.lease_trial(host, timeout_s=0)
    assert assignment is not None
    payload = b"z" * (9 << 20)  # past the in-memory threshold: the spool goes to TMPDIR
    (target,) = worker.upload_targets(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        [UploadObject(kind=UploadKind.BUNDLE, digest=digest_bytes(payload), size=len(payload))],
    )
    import io

    worker.put_upload(target, io.BytesIO(payload))
    assert len(spools) == 1  # the HTTP route's spool only; the service hashed it in place
    assert received and received[0] is not bytes  # the store got a stream, not a second copy
    assert env.blobs.objects[target.key] == payload


def _proxied_result_target(http: TestClient, token: str, env: Env, data: bytes):  # type: ignore[no-untyped-def]
    """A leased trial's proxied RESULT target announcing ``data`` (the fake store never presigns)."""
    env.task("t1")
    worker = client(http, token)
    host = worker.register_host(host_facts("host-u"), env.op("host.register")).result.id
    env.apply(spec(k=1))
    assignment = worker.lease_trial(host, timeout_s=0)
    assert assignment is not None
    (target,) = worker.upload_targets(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        [UploadObject(kind=UploadKind.RESULT, digest=digest_bytes(data), size=len(data))],
    )
    assert target.url.startswith("/v1/uploads/up_")
    return target


def _put_in_chunks(app, url: str, token: str, chunks: int, chunk_size: int) -> tuple[int, dict, int]:  # type: ignore[no-untyped-def]
    """PUT a chunked body (no Content-Length) straight into the ASGI app, as a server hands it over:
    the status, the error body and how many chunks the app asked for."""
    return _send_in_chunks(app, "PUT", url, token, [b"\0" * chunk_size] * chunks)


def _send_in_chunks(  # type: ignore[no-untyped-def]
    app, method: str, url: str, token: str, chunks: list[bytes], headers: tuple[tuple[bytes, bytes], ...] = ()
) -> tuple[int, dict, int]:
    """Send ``chunks`` as a body straight into the ASGI app, as a server hands it over (chunked
    unless ``headers`` has a Content-Length): the status, the error body and how many chunks the
    app asked for."""
    import json

    import anyio

    pulled = [0]
    sent: list[dict] = []

    async def receive() -> dict:
        if pulled[0] >= len(chunks):
            return {"type": "http.disconnect"}
        pulled[0] += 1
        return {"type": "http.request", "body": chunks[pulled[0] - 1], "more_body": pulled[0] < len(chunks)}

    async def send(message: dict) -> None:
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
        "headers": [(b"host", b"testserver"), (b"authorization", f"Bearer {token}".encode()), *headers],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    anyio.run(app, scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], json.loads(body) if body else {}, pulled[0]


def test_a_proxied_upload_stops_reading_past_the_announced_size(
    http: TestClient, tokens, env: Env, monkeypatch
) -> None:
    import tempfile

    from nacra.control import app as app_module

    written = [0]
    real = tempfile.SpooledTemporaryFile

    class Counting(real):  # type: ignore[misc, valid-type]
        def write(self, data):  # type: ignore[no-untyped-def]
            written[0] += len(data)
            return super().write(data)

    monkeypatch.setattr(app_module.tempfile, "SpooledTemporaryFile", Counting)
    data = b"0123456789"
    target = _proxied_result_target(http, tokens["worker"], env, data)
    auth = {"Authorization": f"Bearer {tokens['worker']}"}
    # Content-Length says more than the announced 10 bytes: refused before the body is read.
    answer = http.put(target.url, content=b"\0" * (9 << 20), headers=auth)
    assert answer.status_code == 422
    assert answer.json()["error"]["expected_size"] == 10 and written[0] == 0
    # A chunked body (no Content-Length): the route stops at the first chunk past the size.
    status, body, pulled = _put_in_chunks(http.app, target.url, tokens["worker"], 144, 64 << 10)
    assert status == 422 and body["error"]["message"] == "more bytes than the announced size"
    assert pulled == 1 and written[0] == 0  # not 9 MiB spooled into TMPDIR
    worker = client(http, tokens["worker"])
    worker.put_upload(target, data)  # the honest upload still works
    assert env.blobs.objects[target.key] == data and written[0] == len(data)


def test_proxied_upload_size_refusals_say_how_to_fix_them(http: TestClient, tokens, env: Env) -> None:
    """R5 review: a denial says what to do; the proxied upload's size and digest refusals had no
    fix."""
    data = b"0123456789"
    target = _proxied_result_target(http, tokens["worker"], env, data)
    auth = {"Authorization": f"Bearer {tokens['worker']}"}
    longer = http.put(target.url, content=b"x" * 11, headers=auth).json()["error"]
    assert longer["expected_size"] == 10 and "upload_targets" in longer["fix"]
    status, body, _ = _put_in_chunks(http.app, target.url, tokens["worker"], 2, 8)
    assert status == 422 and "upload_targets" in body["error"]["fix"]
    other = http.put(target.url, content=b"9876543210", headers=auth).json()["error"]
    assert other["message"] == "uploaded bytes do not match the announced digest and size"
    assert "upload_targets" in other["fix"]
    bad = http.put(target.url, content=data, headers={**auth, "Content-Length": "ten"})
    assert bad.status_code == 422 and "Content-Length" in bad.json()["error"]["fix"]


def test_a_proxied_upload_by_another_holder_is_refused_before_its_body(
    http: TestClient, tokens, env: Env, monkeypatch
) -> None:
    from nacra.control import app as app_module
    from nacra.core.errors import Conflict

    spools: list[object] = []
    monkeypatch.setattr(app_module.tempfile, "SpooledTemporaryFile", lambda **_: spools.append(1))
    data = b"0123456789"
    target = _proxied_result_target(http, tokens["worker"], env, data)
    # Another worker-role token (same user) that does not hold the lease.
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    other = api.token_create(Role.WORKER, env.op()).result.token
    status, body, pulled = _put_in_chunks(http.app, target.url, other, 144, 64 << 10)
    assert status == 409 and body["error"]["code"] == "lease_lost"
    assert pulled == 0 and spools == []  # not one byte read
    with pytest.raises(LeaseLost):
        client(http, other).put_upload(target, data)
    env.clock.advance(2 * 3600)  # the target expired
    status, body, pulled = _put_in_chunks(http.app, target.url, tokens["worker"], 144, 64 << 10)
    assert status == 409 and body["error"]["current"] == "expired" and pulled == 0
    with pytest.raises(Conflict):
        client(http, tokens["worker"]).put_upload(target, data)
    status, body, pulled = _put_in_chunks(http.app, "/v1/uploads/up_nope", tokens["worker"], 1, 10)
    assert status == 404 and pulled == 0 and spools == []


@pytest.mark.parametrize(
    ("err", "reason"),
    [(27, "file_too_large"), (28, "disk_full"), (13, "spool_failed")],  # EFBIG, ENOSPC, EACCES
)
def test_a_proxied_upload_spool_disk_error_is_unavailable(
    http: TestClient, tokens, env: Env, monkeypatch, caplog, err: int, reason: str
) -> None:
    import errno
    import logging
    import os
    import tempfile

    from nacra.control import app as app_module
    from nacra.core.errors import Unavailable

    assert errno.errorcode[err] in {"EFBIG", "ENOSPC", "EACCES"}
    real = tempfile.SpooledTemporaryFile

    class Full(real):  # type: ignore[misc, valid-type]
        def write(self, data):  # type: ignore[no-untyped-def]
            raise OSError(err, os.strerror(err))  # the rollover into TMPDIR fails

    monkeypatch.setattr(app_module.tempfile, "SpooledTemporaryFile", Full)
    data = b"0123456789"
    target = _proxied_result_target(http, tokens["worker"], env, data)
    with caplog.at_level(logging.WARNING, logger="nacra.control.http"), pytest.raises(Unavailable) as raised:
        client(http, tokens["worker"]).put_upload(target, data)
    assert raised.value.http_status == 503  # the worker retries it
    details = raised.value.details
    assert details["component"] == "control-plane" and details["reason"] == reason
    assert details["errno"] == errno.errorcode[err]
    assert tempfile.gettempdir() in details["fix"] and "retried" in details["fix"]
    assert not any(r.exc_info for r in caplog.records)  # no traceback
    assert "internal error" not in caplog.text


def test_sessions_belong_to_tokens(http: TestClient, tokens, env: Env) -> None:
    planner = client(http, tokens["planner"])
    me = planner.whoami()
    assert me.agent_session == "ses_" + me.token_id.removeprefix("tok_")  # the token's own session
    borrowed = client(http, tokens["second"], session=me.agent_session)
    with pytest.raises(PolicyDenied) as err:
        borrowed.whoami()
    assert err.value.rule == "core.session.token" and err.value.fix
    shim_session = "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0R"
    assert client(http, tokens["owner"], session=shim_session).whoami().agent_session == shim_session
    with pytest.raises(PolicyDenied):
        client(http, tokens["planner"], session=shim_session).whoami()  # bound to the owner token

    # A reconnect with the same token is the same session: its lease and its op_ids are its own.
    lease = planner.controller_acquire("camp", "controller.acquire:camp").result
    again = client(http, tokens["planner"])
    assert again.controller_acquire("camp", "controller.acquire:camp").replayed
    assert [ls.id for ls in again.brief(budget_tokens=4000).my_leases] == [lease.id]
    with pytest.raises(CampaignControlled) as controlled:
        client(http, tokens["second"]).controller_acquire("camp", "controller.acquire:other")
    assert controlled.value.details["expires_at"] and "read-only" in controlled.value.details["fix"]


def test_malformed_session_header_is_422_and_401_says_why(http: TestClient, tokens, env: Env) -> None:
    bad = http.get(
        "/v1/whoami", headers={"Authorization": f"Bearer {tokens['planner']}", "X-Nacra-Session": "x"}
    )
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid"
    info = client(http, tokens["planner"]).whoami()
    owner = env.api(ALICE.model_copy(update={"token_id": env.plane.repo.tokens("alice")[0].id}))
    owner.token_revoke(info.token_id, "token.revoke:planner")
    revoked = http.get("/v1/whoami", headers={"Authorization": f"Bearer {tokens['planner']}"})
    assert revoked.status_code == 401
    challenge = revoked.headers["www-authenticate"]
    assert 'error="invalid_token"' in challenge and 'error_description="token revoked"' in challenge


def test_apply_a_stored_plan_without_its_spec(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    planner = client(http, tokens["planner"])
    planner.controller_acquire("camp", "controller.acquire:camp")
    plan = planner.campaign_apply(spec(k=2), "campaign.plan:1").result
    applied = planner.campaign_apply(None, "campaign.apply:1", dry_run=False, plan_id=plan.id)
    assert applied.result.applied and len(applied.result.create) == 2
    # the same request with the spec spelled out is the same request
    assert planner.campaign_apply(spec(k=2), "campaign.apply:1", dry_run=False, plan_id=plan.id).replayed
    with pytest.raises(InvalidRequest):
        planner.campaign_apply(None, "campaign.apply:2", dry_run=False)
    with pytest.raises(NotFound):
        planner.campaign_apply(None, "campaign.apply:3", plan_id="pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")


def test_events_verify(http: TestClient, tokens, env: Env, config) -> None:
    import sqlite3

    owner = client(http, tokens["owner"])
    clean = owner.events_verify()
    assert clean.ok and clean.verified_seq == clean.head_seq == env.plane.events.head_seq()
    with pytest.raises(Forbidden):
        client(http, tokens["planner"]).events_verify()
    raw = sqlite3.connect(config.db_path)
    raw.execute("DROP TRIGGER events_no_update")
    raw.execute("UPDATE events SET data = '{\"tampered\":true}' WHERE seq = 3")
    raw.commit()
    raw.close()
    broken = owner.events_verify()
    assert not broken.ok and broken.bad_seq == 3 and broken.verified_seq == 2
    assert "modified" in (broken.problem or "")


def test_a_client_that_hung_up_is_not_an_internal_error(env: Env, tokens, caplog) -> None:
    import anyio

    app = create_app(env.plane)
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.disconnect"}  # the client went away before its body arrived

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/journal",
        "raw_path": b"/v1/journal",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", f"Bearer {tokens['planner']}".encode()), (b"host", b"testserver")],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    with caplog.at_level("INFO", logger="nacra.control.http"):
        anyio.run(app, scope, receive, send)
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("disconnected" in r.getMessage() for r in caplog.records)
    assert sent and sent[0]["status"] == 400


def test_trial_list_rejects_non_positive_limits(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=3))
    auth = {"Authorization": f"Bearer {tokens['owner']}"}
    for limit in ("0", "-5"):
        bad = http.get(f"/v1/trials?campaign=camp&limit={limit}", headers=auth)
        assert bad.status_code == 422, bad.text
        assert bad.json()["error"]["code"] == "invalid" and bad.json()["error"]["field"] == "limit"
    assert len(http.get("/v1/trials?campaign=camp&limit=2", headers=auth).json()) == 2
    api = env.api(ALICE)
    for call in (
        lambda: api.events_wait(0, timeout_s=0, limit=0),
        lambda: api.store_verify(limit=0),
        lambda: api.results_query("select 1", max_rows=0),
    ):
        with pytest.raises(InvalidRequest):
            call()


@pytest.mark.parametrize(
    ("raised", "mutation", "says"),
    [
        ("ConnectError", True, "cannot reach the control plane at http://cp.example:7733: ConnectError"),
        ("ReadTimeout", True, "did not answer within 12 s (ReadTimeout); the request may have been applied"),
        (
            "WriteTimeout",
            True,
            "did not answer within 12 s (WriteTimeout); the request may have been applied",
        ),
        ("RemoteProtocolError", True, "broke before it answered (RemoteProtocolError); the request may have"),
        ("ReadTimeout", False, "did not answer within 12 s (ReadTimeout)"),
    ],
)
def test_transport_errors_are_unavailable_with_a_fix(raised: str, mutation: bool, says: str) -> None:
    """A request without an answer is ``unavailable`` (the control plane), still retried as a
    transport error; a connect error says how to start or find the control plane, and the resend
    advice is the caller's (the CLI's), never in the message a worker logs (R3 C37)."""
    import httpx

    from nacra.control.client import CLI_RESEND_FIX, CONNECT_FIX
    from nacra.core.errors import Unavailable
    from nacra.core.ids import make_op_id

    def handler(request: httpx.Request) -> httpx.Response:
        raise getattr(httpx, raised)("no answer", request=request)

    def client(**kw) -> HttpControlClient:  # type: ignore[no-untyped-def]
        http = httpx.Client(base_url="http://cp.example:7733", transport=httpx.MockTransport(handler))
        return HttpControlClient(
            "http://cp.example:7733", "sk-test-FAKE-token", http=http, timeout_s=12, **kw
        )

    def send(c: HttpControlClient) -> Unavailable:
        with pytest.raises(Unavailable) as err:
            if mutation:
                c.trial_cancel(
                    ["tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"], "dup", op_id=make_op_id("trial.cancel", "x")
                )
            else:
                c.whoami()
        return err.value

    worker, cli = send(client()), send(client(resend_fix=CLI_RESEND_FIX))
    for err in (worker, cli):
        assert says in err.message and err.code == "unavailable" and err.http_status == 503
        assert err.details["transport"] is True and err.details["component"] == "control-plane"
        assert "run the same command" not in err.message and "nacra brief" not in err.message
    if raised == "ConnectError":
        assert worker.details["fix"] == cli.details["fix"] == CONNECT_FIX
        assert "nacra serve" in CONNECT_FIX and "NACRA_URL" in CONNECT_FIX and "server.port" in CONNECT_FIX
    elif mutation:
        assert cli.details["fix"] == CLI_RESEND_FIX and "run the same command again" in CLI_RESEND_FIX
        assert "same op_id" in worker.details["fix"] and "nacra" not in worker.details["fix"]
    else:
        assert "retry later" in cli.details["fix"] and "op_id" not in cli.details["fix"]


def test_events_long_poll_lingers_over_http(http: TestClient, tokens, env: Env) -> None:
    planner = client(http, tokens["planner"])
    since = planner.health().seq
    writer = env.api(env.plane.authenticate(tokens["second"]))

    def later() -> None:
        for i in range(3):
            time.sleep(0.05)
            writer.journal_append(f"hello {i}", f"journal.note:linger-{i}")

    thread = threading.Thread(target=later)
    thread.start()
    page = planner.events_wait(since, kinds=["journal."], timeout_s=5, linger_s=1.5)
    thread.join()
    assert [e.data["note"]["text"] for e in page.events] == ["hello 0", "hello 1", "hello 2"]


def test_a_database_write_failure_is_unavailable_and_visible_in_healthz(
    http: TestClient, tokens, env: Env
) -> None:
    """NEW-4: a database that cannot grow (SQLITE_FULL here; a full disk or a file-size limit alike)
    made every write a 500 'internal' while /healthz said ok. It is unavailable (component database,
    reason disk) with a fix, /healthz answers 503 naming it, brief has an item, and both clear at the
    first write that succeeds."""
    from nacra.core.errors import Unavailable

    owner = client(http, tokens["owner"])
    conn = env.plane.db._conn
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    conn.execute(f"PRAGMA max_page_count = {pages}")  # the database cannot grow by one page
    with pytest.raises(Unavailable) as err:
        for n in range(50):  # the free pages fill up first
            owner.journal_append("x" * 7000, f"journal.note:full-{n}")
    details = err.value.details
    assert details["component"] == "database" and details["reason"] == "disk"
    assert "SQLITE_FULL" in details["error"] and "free disk space" in details["fix"]
    health = http.get("/healthz")
    assert health.status_code == 503 and health.json()["ok"] is False
    assert health.json()["database"]["ok"] is False and "full" in health.json()["database"]["error"]
    (item,) = [a for a in owner.brief().attention if a.subject == "database"]  # reads still work
    assert item.kind == "error" and "cannot write its database since" in item.summary
    conn.execute("PRAGMA max_page_count = 1073741823")
    owner.journal_append("room again", "journal.note:room")
    assert http.get("/healthz").json() == {**http.get("/healthz").json(), "ok": True}
    assert http.get("/healthz").status_code == 200
    assert not [a for a in owner.brief().attention if a.subject == "database"]


def test_v1_trial_json_has_contradicts_outcome(http: TestClient, tokens, env: Env) -> None:
    """R5 C06: a GENUINE_FAIL ratified over a passing outcome (reward 1.0, raw) is flagged in the /v1
    trial JSON, single and listed, and the client reads that JSON back into a Trial."""
    from nacra.core.models import Verdict

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial = env.commit(assignment, passed=True, reward=1.0)
    owner = env.api(ALICE)
    proposal = owner.verdict_propose(
        trial.id,
        Verdict.GENUINE_FAIL,
        env.op(),
        reason="the tests were weakened",
        supersedes=Verdict.GENUINE_PASS,
    )
    owner.verdict_ratify(trial.id, Verdict.GENUINE_FAIL, env.op())
    auth = {"Authorization": f"Bearer {tokens['owner']}"}
    single = http.get(f"/v1/trials/{trial.id}", headers=auth).json()
    assert (single["verdict"], single["reward"], single["contradicts_outcome"]) == ("GENUINE_FAIL", 1.0, True)
    listed = http.get("/v1/trials?campaign=camp", headers=auth).json()
    assert [t["contradicts_outcome"] for t in listed] == [True]
    read_back = client(http, tokens["owner"]).trial_get(trial.id)
    assert read_back.contradicts_outcome is True and read_back.verdict is Verdict.GENUINE_FAIL
    assert proposal.warnings  # proposing it warned already (unchanged)


def test_a_role_that_may_not_call_a_route_is_refused_before_its_body_is_read(
    http: TestClient, tokens, env: Env
) -> None:
    """RT6-1 / R6 C02: the route's role gate runs before any byte of a /v1 body is read, so a viewer
    token cannot make nacrad buffer and parse a body for a route it may not call."""
    viewer = tokens["viewer"]
    auth = {"Authorization": f"Bearer {viewer}", "Content-Type": "application/json"}
    denied = http.post("/v1/policies", content=b'{"name": 1}', headers=auth)  # malformed, never parsed
    assert denied.status_code == 403 and denied.json()["error"]["code"] == "forbidden"
    assert denied.json()["error"]["role"] == "viewer"
    chunks = [b'{"text": "' + b"x" * (64 << 10)] * 100  # 6.4 MiB, never sent whole
    status, body, pulled = _send_in_chunks(http.app, "POST", "/v1/journal", viewer, chunks)
    assert status == 403 and body["error"]["code"] == "forbidden" and pulled == 0
    status, body, pulled = _send_in_chunks(
        http.app, "POST", "/v1/policies", viewer, chunks, headers=((b"content-length", b"6553600"),)
    )
    assert status == 403 and pulled == 0
    # A role that may call it still gets its body read and checked.
    planner = {"Authorization": f"Bearer {tokens['planner']}", "Content-Type": "application/json"}
    malformed = http.post("/v1/policies", content=b'{"name": 1}', headers=planner)
    assert malformed.status_code == 422 and malformed.json()["error"]["code"] == "invalid"


def test_a_v1_body_over_the_limit_is_413_without_being_read(http: TestClient, tokens, env: Env) -> None:
    """RT6-1 / R6 C02: /v1 JSON bodies are bounded by limits.request_max_bytes (4 MiB by default, the
    MCP cap): a larger Content-Length is refused before a byte is read, a chunked body at the first
    chunk past the limit, and the client gets an InvalidRequest naming the limit."""
    from nacra.core.config import REQUEST_MAX_BYTES

    limit = env.plane.config.limits.request_max_bytes
    assert limit == REQUEST_MAX_BYTES == 4 << 20
    planner = tokens["planner"]
    chunk = b"1," * (32 << 10)  # 64 KiB
    chunks = [b'{"text":"x","op_id":"bb:2","extra":[', *[chunk] * 100, b"1]}"]  # about 6.3 MiB
    size = str(sum(map(len, chunks))).encode()
    status, body, pulled = _send_in_chunks(
        http.app, "POST", "/v1/journal", planner, chunks, headers=((b"content-length", size),)
    )
    assert status == 413 and pulled == 0  # refused on its Content-Length: not one byte read
    error = body["error"]
    assert error["code"] == "invalid" and error["max_bytes"] == limit and error["size"] == int(size)
    assert "limits.request_max_bytes" in error["message"] and "limits.request_max_bytes" in error["fix"]
    status, body, pulled = _send_in_chunks(http.app, "POST", "/v1/journal", planner, chunks)
    assert status == 413 and body["error"]["max_bytes"] == limit and "size" not in body["error"]
    assert pulled == 1 + limit // len(chunk)  # stopped at the first chunk past the limit
    # Under the limit the body is read and checked as before.
    small = http.post(
        "/v1/journal", content=b'{"text":"x","op_id":"bb:3"}', headers={"Authorization": f"Bearer {planner}"}
    )
    assert small.status_code == 200
    big_spec = spec(description="x" * (5 << 20))  # the client checks no size; the server does
    with pytest.raises(InvalidRequest) as too_large:  # the limit, not the spec-size check behind it
        client(http, planner).campaign_apply(big_spec, "campaign.plan:big")
    assert (
        too_large.value.details["max_bytes"] == limit
        and "limits.request_max_bytes" in too_large.value.message
    )


def test_request_max_bytes_is_configurable_and_leaves_room_for_an_outcome() -> None:
    from pydantic import ValidationError

    from nacra.core.config import LimitConfig

    assert LimitConfig(request_max_bytes=2 << 20).request_max_bytes == 2 << 20
    with pytest.raises(ValidationError, match=r"limits\.outcome_max_bytes"):
        LimitConfig(request_max_bytes=1 << 20)  # no room for a commit's 64 KiB outcome
    with pytest.raises(ValidationError, match=r"limits\.outcome_max_bytes"):
        LimitConfig(outcome_max_bytes=4 << 20)  # an outcome as large as the default request limit


def test_the_proxied_spool_uses_tmpdir_and_fails_naming_it_when_unwritable(
    tokens, env: Env, monkeypatch, tmp_path
) -> None:
    """R6-ST-7 / R6 C30: the proxied spool goes to nacrad's TMPDIR, resolved once when the app is
    built, and passed explicitly: one that cannot take a file fails the upload (503 spool_failed)
    with a fix naming it, instead of Python's tempfile falling back to /tmp without a word."""
    import tempfile

    from nacra.control import app as app_module
    from nacra.control.app import upload_spool_dir
    from nacra.core.errors import Unavailable

    dirs: list[object] = []
    real = tempfile.SpooledTemporaryFile

    def recording(*args, **kwargs):  # type: ignore[no-untyped-def]
        dirs.append(kwargs.get("dir"))
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module.tempfile, "SpooledTemporaryFile", recording)
    assert tempfile.gettempdir()  # Python's choice is cached now, as in a nacrad that spooled once
    spool = tmp_path / "spool"
    spool.mkdir()
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("")  # cannot hold a spool file, for any user (root too)
    assert upload_spool_dir({"TMPDIR": str(spool)}) == str(spool)
    assert upload_spool_dir({}) == tempfile.gettempdir()

    def upload(tmpdir: object, payload: bytes) -> None:
        monkeypatch.setenv("TMPDIR", str(tmpdir))
        with TestClient(create_app(env.plane), base_url="http://testserver") as http:
            worker = client(http, tokens["worker"])
            (target,) = worker.upload_targets(
                assignment.trial.id,
                assignment.lease.id,
                assignment.lease.epoch,
                [UploadObject(kind=UploadKind.RESULT, digest=digest_bytes(payload), size=len(payload))],
            )
            worker.put_upload(target, payload)
            assert env.blobs.objects[target.key] == payload

    env.task("t1")
    env.apply(spec(k=1))
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        worker = client(http, tokens["worker"])
        assignment = worker.lease_trial(worker.register_host(host_facts(), env.op()).result.id, timeout_s=0)
    assert assignment is not None
    upload(spool, b"z" * (9 << 20))  # past the in-memory part: the spool rolls over into TMPDIR
    assert dirs == [str(spool)]
    with pytest.raises(Unavailable) as raised:
        upload(not_a_dir, b"y" * (9 << 20))
    details = raised.value.details
    assert raised.value.http_status == 503 and details["reason"] == "spool_failed"
    assert str(not_a_dir) in details["fix"] and str(not_a_dir) in raised.value.message
    assert dirs[-1] == str(not_a_dir)


def test_features_lists_what_this_control_plane_supports(http: TestClient, tokens) -> None:
    """GET /v1/features (env-services P0): every role, a worker token among them, reads the list a
    newer worker checks before it sends a newer field; the health answer does not change."""
    from nacra.core.api import FEATURES

    for name in ("worker", "viewer", "planner"):
        assert client(http, tokens[name]).features().features == list(FEATURES)
    response = http.get("/v1/health", headers={"Authorization": f"Bearer {tokens['worker']}"})
    assert "features" not in response.json()


def test_a_release_sends_its_log_bundle_over_http(http: TestClient, tokens, env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=1))
    worker = client(http, tokens["worker"])
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=1).result
    a = worker.lease_trial(host.id, timeout_s=1)
    assert a is not None
    ref = env.upload(a, worker=env.plane.authenticate(tokens["worker"]))
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    done = worker.release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, "trial.release:x", bundle=ref)
    assert done.result.history[-1].bundle == ref
