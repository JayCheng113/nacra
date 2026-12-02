"""Round 6 review: a client newer than its ``nacrad`` still leases trials and applies campaigns.

A request body carries only the fields the caller gave, never a default it left out, so a server
that predates a field (its models refuse unknown keys) answers a call that does not use it. A field
added since (``op_id`` of a lease poll, ``reuse`` of ``campaign_apply``) that an older server refuses
as unknown is dropped once: the request is sent again without it, and it is not sent to that server
again.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import httpx
import pytest
from control_fakes import ALICE, Env, host_facts, spec
from pydantic import Field, ValidationError
from starlette.testclient import TestClient

from nacra.control.app import create_app
from nacra.control.client import HttpControlClient
from nacra.core.errors import InvalidRequest
from nacra.core.models import CampaignSpec, Role
from nacra.core.types import NacraModel

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


class _OldLeaseRequest(NacraModel):  # LeaseRequest before C06 (no op_id)
    free_slots: int = Field(default=1, ge=1)
    timeout_s: float = Field(default=30, ge=0, le=55)


class _OldCampaignApply(NacraModel):  # CampaignApply before C22 (no reuse)
    spec: CampaignSpec | None = None
    dry_run: bool = True
    plan_id: str | None = None
    op_id: str


_OLD_BODIES = {"/lease": _OldLeaseRequest, "/campaigns/apply": _OldCampaignApply}


class _OldServer:
    """The real app behind a transport that checks the lease and campaign_apply bodies against the
    models of a server older than the client, refusing as that server's app does (422)."""

    def __init__(self, http: TestClient) -> None:
        self.http = http
        self.bodies: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        old = next((m for suffix, m in _OLD_BODIES.items() if path.endswith(suffix)), None)
        if old is not None:
            body = json.loads(request.content or b"{}")
            self.bodies.append((path, body))
            try:
                old.model_validate(body)
            except ValidationError as exc:
                errors = exc.errors(include_url=False, include_context=False, include_input=False)
                err = InvalidRequest("request does not match the schema", errors=[dict(e) for e in errors])
                return httpx.Response(422, json={"error": json.loads(json.dumps(err.to_dict(), default=str))})
        answer = self.http.request(
            request.method,
            path,
            params=request.url.params,
            content=request.content,
            headers={k: v for k, v in request.headers.items() if k.lower() != "content-length"},
        )
        return httpx.Response(
            answer.status_code,
            content=answer.content,
            headers={"content-type": answer.headers.get("content-type", "application/json")},
        )


@pytest.fixture
def http(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(env.plane), base_url="http://testserver") as client:
        yield client


def _token(env: Env, role: Role) -> str:
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    return api.token_create(role, env.op()).result.token


def _client(server: _OldServer, token: str) -> HttpControlClient:
    http = httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(server))
    return HttpControlClient("http://testserver", token, http=http, timeout_s=5)


def test_a_body_carries_only_the_fields_given(http: TestClient, env: Env) -> None:
    """No default is sent: a lease poll without an op_id and an apply without reuse are bodies an
    older server takes."""
    env.task("t1")
    server = _OldServer(http)
    worker = _client(server, _token(env, Role.WORKER))
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=1).result
    assert worker.lease_trial(host.id, timeout_s=0) is None  # nothing queued: the old server answers
    controller = _client(server, _token(env, Role.CONTROLLER))
    dry = controller.campaign_apply(spec(k=1), "campaign.apply:dry")
    assert dry.result.create and dry.warnings == []
    sent = [sorted(b) for _, b in server.bodies]
    assert sent == [["free_slots", "timeout_s"], ["dry_run", "op_id", "spec"]]


def test_a_later_field_an_older_server_refuses_is_dropped_once(
    http: TestClient, env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    env.task("t1")
    env.apply(spec(k=2))
    server = _OldServer(http)
    worker = _client(server, _token(env, Role.WORKER))
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=2).result
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        first = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h1")
    assert first is not None
    assert "does not know the field op_id of lease_trial" in caplog.text and "upgrade nacrad" in caplog.text
    assert [sorted(b) for _, b in server.bodies] == [
        ["free_slots", "op_id", "timeout_s"],  # refused as unknown (422): sent again without it
        ["free_slots", "timeout_s"],
    ]
    server.bodies.clear()
    caplog.clear()
    second = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h2")
    assert second is not None and second.trial.id != first.trial.id
    assert [sorted(b) for _, b in server.bodies] == [["free_slots", "timeout_s"]]  # not sent again
    assert caplog.text == ""
    # a dry run with reuse: the older server plans anew, and the mutation says why
    controller = _client(server, _token(env, Role.CONTROLLER))
    dry = controller.campaign_apply(spec(k=3), "campaign.apply:dry", reuse=True)
    assert dry.result.create and dry.seq is not None
    assert len(dry.warnings) == 1 and "does not know the field reuse of campaign_apply" in dry.warnings[0]
    assert "reuse" not in server.bodies[-1][1]


def test_other_refusals_are_not_retried(http: TestClient, env: Env) -> None:
    """Only a refusal that names nothing but a later field of that call drops it."""
    env.task("t1")
    server = _OldServer(http)
    worker = _client(server, _token(env, Role.WORKER))
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=1).result
    with pytest.raises(InvalidRequest):
        worker.lease_trial(host.id, timeout_s=99, op_id="trial.lease:h1")  # also out of range: refused
    assert len(server.bodies) == 0  # the client's own schema check refused it before sending
    # a current server takes the field: it is sent and kept
    current = HttpControlClient("http://testserver", _token(env, Role.WORKER), http=http)
    assert current.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h2") is None
    assert current._unknown_fields == {}
