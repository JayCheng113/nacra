"""Round 7 (C16, A8): a client and a ``nacrad`` of different versions.

- A later body field an older server refused is tried again after a request got no answer (the
  server may have been upgraded meanwhile), with no timer.
- The CLI prints the older-server note once (a mutation's warning), not also as a log line.
- A route this client knows that ``nacrad`` answers with ``no such route`` names an older nacrad.
- The client reads nacrad's version (``GET /healthz``) when a worker registers its host, on the
  first answer after a lost one, and to explain a mismatch; an answer with fields this client does
  not know is read without them (with a note), except a lease poll's assignment (what a worker must
  run), which is ``unavailable`` (``reason: version_skew``) naming both versions.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from control_fakes import ALICE, Env, host_facts, spec
from pydantic import Field, ValidationError
from starlette.testclient import TestClient
from typer.testing import CliRunner

from nacra import __version__
from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.control.app import create_app
from nacra.control.client import CLI_RESEND_FIX, HttpControlClient
from nacra.core.api import api_revision
from nacra.core.errors import InvalidRequest, NotFound, Unavailable
from nacra.core.models import CampaignSpec, Role
from nacra.core.types import NacraModel

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")

OLD = "0.0.9"
NEW = "9.9.9"


class _OldLeaseRequest(NacraModel):  # LeaseRequest before r6 C06 (no op_id)
    free_slots: int = Field(default=1, ge=1)
    timeout_s: float = Field(default=30, ge=0, le=55)


class _OldCampaignApply(NacraModel):  # CampaignApply before r6 C22 (no reuse)
    spec: CampaignSpec | None = None
    dry_run: bool = True
    plan_id: str | None = None
    op_id: str


class _Server:
    """The real app behind a transport that can act as another version: refuse later body fields
    as an older server's models do (422), answer routes it lacks with ``no such route`` (404), add
    fields to answers as a newer server would, report its own version on ``/healthz``, and lose
    the next requests (a restart)."""

    def __init__(self, http: TestClient) -> None:
        self.http = http
        self.version: str | None = None  # what /healthz says; None: the app's own
        self.revision: str | None = None  # the API revision /healthz says with self.version
        self.old_bodies: dict[str, type[NacraModel]] = {}
        self.missing: tuple[str, ...] = ()
        self.extra: dict[str, Callable[[Any], None]] = {}
        self.lose = 0
        self.bodies: list[tuple[str, dict[str, Any]]] = []

    def act_old(self) -> None:
        self.version = OLD
        self.old_bodies = {"/lease": _OldLeaseRequest, "/campaigns/apply": _OldCampaignApply}

    def act_current(self) -> None:
        self.version, self.old_bodies, self.missing, self.extra = None, {}, (), {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.lose:
            self.lose -= 1
            raise httpx.ConnectError("connection refused", request=request)
        path = request.url.path
        if path.endswith("/healthz") and self.version is not None:
            health = {"ok": True, "version": self.version}
            if self.revision is not None:
                health["api_revision"] = self.revision
            return httpx.Response(200, json=health)
        if any(path.endswith(suffix) for suffix in self.missing):
            error = {"code": "not_found", "message": "no such route", "kind": "route", "id": ""}
            return httpx.Response(404, json={"error": error})
        old = next((m for suffix, m in self.old_bodies.items() if path.endswith(suffix)), None)
        if request.content:
            self.bodies.append((path, json.loads(request.content)))
        if old is not None:
            try:
                old.model_validate(json.loads(request.content or b"{}"))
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
        content = answer.content
        grow = next((f for suffix, f in self.extra.items() if path.endswith(suffix)), None)
        if grow is not None and answer.status_code < 300 and content:
            payload = answer.json()
            grow(payload)
            content = json.dumps(payload).encode()
        return httpx.Response(
            answer.status_code,
            content=content,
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


def _client(server: _Server, token: str, **options: Any) -> HttpControlClient:
    http = httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(server))
    return HttpControlClient("http://testserver", token, http=http, timeout_s=5, **options)


def _lease_bodies(server: _Server) -> list[list[str]]:
    return [sorted(b) for p, b in server.bodies if p.endswith("/lease")]


def test_unknown_field_is_probed_again_after_a_transport_error(
    http: TestClient, env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    """C16: the worker upgraded before its nacrad drops lease_trial's op_id for the old server;
    once a request got no answer (nacrad restarted, now upgraded) the next poll sends it again."""
    env.task("t1")
    env.apply(spec(k=3))
    server = _Server(http)
    server.act_old()
    worker = _client(server, _token(env, Role.WORKER))
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=3).result
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        assert worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h1") is not None
    assert "does not know the field op_id of lease_trial" in caplog.text
    assert f"nacrad {OLD}, this client {__version__}" in caplog.text  # both versions
    assert "until a request gets no answer" in caplog.text
    assert worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h2") is not None
    assert _lease_bodies(server)[-1] == ["free_slots", "timeout_s"]  # still left out
    # nacrad restarts as the current version: one request gets no answer
    server.act_current()
    server.lose = 1
    with pytest.raises(Unavailable):
        worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h3")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        assert worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:h3") is not None
    assert _lease_bodies(server)[-1] == ["free_slots", "op_id", "timeout_s"]  # probed again, taken
    assert worker._unknown_fields == {} and caplog.text == ""  # the same version now: no note


def test_cli_prints_the_older_server_note_once(
    http: TestClient, env: Env, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C16: the CLI's client puts the note in the dry run's warnings (printed as `warning: ...`)
    and does not log it at WARNING as well (which printed it a second time)."""
    env.task("t1")
    server = _Server(http)
    server.act_old()
    token = _token(env, Role.OWNER)

    class Runtime:
        def control(self, cfg, *, session=None, harness=None):  # type: ignore[no-untyped-def]
            return _client(server, token, resend_fix=CLI_RESEND_FIX, log_mutation_notes=False)

    file = tmp_path / "camp.yaml"
    file.write_text(yaml.safe_dump(spec().model_dump(mode="json", exclude_defaults=True)))
    with caplog.at_level(logging.INFO, logger="nacra.control.client"):
        result = CliRunner().invoke(app, ["campaign", "apply", str(file)], obj=CliState(runtime=Runtime()))  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    assert result.stderr.count("does not know the field reuse of campaign_apply") == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.levelno for r in caplog.records if "reuse" in r.getMessage()] == [logging.INFO]


def test_known_route_404_names_an_older_nacrad(http: TestClient, env: Env) -> None:
    """C16: `host forget` against a nacrad that predates the route: the error names an older
    nacrad and both versions, and the fix says to upgrade it (not the docs the wheel lacks)."""
    server = _Server(http)
    server.act_old()
    server.missing = ("/forget",)
    owner = _client(server, _token(env, Role.OWNER))
    with pytest.raises(NotFound) as info:
        owner.host_forget("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.forget:x")
    err = info.value
    route = "POST /v1/hosts/{host}/forget (host_forget)"
    assert f"has no route {route}: it is older than this client" in err.message
    assert f"nacrad {OLD}, this client {__version__}" in err.message
    assert "upgrade nacrad" in err.details["fix"] and "INTERFACES" not in err.details["fix"]
    # the same build answering 'no such route' is not called older: a proxy is the suspect
    server.version, server.revision = __version__, api_revision()
    owner._server_version = None
    with pytest.raises(NotFound) as same:
        owner.host_forget("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.forget:x")
    assert "older" not in same.value.message and "proxy" in same.value.details["fix"]


def test_a_newer_nacrad_s_extra_answer_fields_are_ignored_for_reads_and_refused_for_workers(
    http: TestClient, env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    """A8: a newer nacrad adds an answer field. The CLI's reads and mutations, and a worker's
    heartbeat, read the answer without it and say so (a read's note logged once, a mutation's in its
    warnings); a lease poll's assignment, which says what the worker must run, is unavailable
    (retried, as for a control plane that did not answer) naming both versions and the upgrade."""
    env.task("t1")
    env.apply(spec(k=2))
    server = _Server(http)
    worker = _client(server, _token(env, Role.WORKER))
    host = worker.register_host(host_facts("host-h"), "host.register:h", slots=2).result
    server.version = NEW
    worker._server_version = None  # as a restart into the newer version would (a lost answer)

    def grow_hosts(payload: Any) -> None:
        for item in payload:
            item["energy_label"] = "A"

    def grow_trial(payload: Any) -> None:
        payload["trial"]["sandbox_profile"] = "strict"

    def grow_result(payload: Any) -> None:
        payload["result"]["audit_ref"] = "x"

    server.extra = {"/hosts": grow_hosts, "/lease": grow_trial, "/drain": grow_result}
    cli = _client(server, _token(env, Role.OWNER), log_mutation_notes=False)
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        hosts = cli.host_list()
        cli.host_list()
    assert [h.id for h in hosts] == [host.id]
    notes = [r.getMessage() for r in caplog.records if "does not know" in r.getMessage()]
    assert len(notes) == 1  # logged once per call kind and server version
    assert "answered host_list with fields this client does not know (*.energy_label)" in notes[0]
    assert f"upgrade this client to nacrad's version (nacrad {NEW}, this client {__version__})" in notes[0]
    with pytest.raises(Unavailable) as info:
        worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:n1")
    err = info.value
    assert err.http_status == 503 and err.details["reason"] == "version_skew"
    assert err.details["server_version"] == NEW and err.details["client_version"] == __version__
    assert "cannot read nacrad's answer to lease_trial" in err.message
    assert "trial.sandbox_profile" in err.message and "may have been applied" in err.message
    assert "upgrade the older side" in err.details["fix"]
    # a heartbeat's lease with an unknown field is read without it: refusing it would stop the trial
    del server.extra["/lease"]
    assignment = worker.lease_trial(host.id, timeout_s=0, op_id="trial.lease:n1")  # the replay
    assert assignment is not None
    # R7 review: the refusal named the lease it granted (the one replayed), so the worker can release it
    assert err.details["granted"] == {
        "trial": assignment.trial.id,
        "attempt": assignment.trial.attempt,
        "lease_id": assignment.lease.id,
        "epoch": assignment.lease.epoch,
    }

    def grow_lease(payload: Any) -> None:
        payload["renewal_hint_s"] = 5

    server.extra["/heartbeat"] = grow_lease
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        lease = assignment.lease
        renewed = worker.heartbeat(assignment.trial.id, lease.id, lease.epoch)
    assert renewed.id == lease.id and "answered heartbeat with fields" in caplog.text
    drained = cli.host_drain(host.id, op_id="host.drain:x")  # a mutation: the note is a warning
    assert drained.result.drained
    assert any("answered host_drain" in w and "(result.audit_ref)" in w for w in drained.warnings)


def test_the_versions_are_compared_when_a_worker_registers_and_after_a_lost_answer(
    http: TestClient, env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    """A8: Health.version was reported and never checked. A worker registering its host, and the
    first answer after a request got none, compare nacrad's version (GET /healthz) with the
    client's; a difference is a warning naming both. The same version says nothing."""
    server = _Server(http)
    worker = _client(server, _token(env, Role.WORKER))
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        same = worker.register_host(host_facts("host-h"), "host.register:h", slots=1)
    assert same.warnings == [] and caplog.text == ""
    server.version = OLD
    worker._server_version = None
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        again = worker.register_host(host_facts("host-h"), "host.register:h2", slots=1)
    note = f"nacrad at http://testserver runs nacra {OLD}, this client {__version__}"
    assert any(w.startswith(note) for w in again.warnings) and note in caplog.text
    # a lost answer: the next answer reads the version again (nacrad may have been replaced)
    reader = _client(server, _token(env, Role.VIEWER))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        reader.health()  # no lost answer yet: no version check for a plain call
        assert caplog.text == ""
        server.lose = 1
        with pytest.raises(Unavailable):
            reader.health()
        server.version = NEW
        reader.health()
        reader.health()  # checked once per lost answer
    assert re.findall(r"runs nacra (\S+),", caplog.text) == [NEW]


def test_nacrad_compares_a_registering_hosts_version_and_brief_names_skewed_hosts(
    env: Env,
) -> None:
    """A8 server side (G6 follow-up): HostFacts.nacra_version was never compared by nacrad. A
    host that registers with another version gets a warning naming both, and brief has a host item
    for the active, undrained hosts that run another version (one item, naming up to five)."""
    api = env.api(ALICE.model_copy(update={"role": Role.WORKER}))
    same = api.register_host(host_facts("host-a"), env.op("host.register"))
    assert not any("upgrade the older side" in w for w in same.warnings)
    assert not [a for a in env.api(ALICE).brief().attention if "another nacra" in a.summary]
    old = host_facts("host-b").model_copy(update={"nacra_version": OLD})
    skewed = api.register_host(old, env.op("host.register"))
    note = (
        f'host host-b runs nacra "{OLD}" (reported by its worker, untrusted), nacrad {__version__}: run '
        "one version on nacrad"
    )
    assert any(w.startswith(note) for w in skewed.warnings)
    (item,) = [a for a in env.api(ALICE).brief().attention if a.summary.startswith("host host-b runs nacra")]
    assert item.kind == "host" and item.subject == skewed.result.id and item.untrusted
    for n in range(6):
        api.register_host(
            host_facts(f"host-n{n}").model_copy(update={"nacra_version": NEW}), env.op("host.register")
        )
    (many,) = [a for a in env.api(ALICE).brief().attention if a.subject == "hosts"]
    assert many.summary.startswith(
        f'7 hosts run another nacra than nacrad ({__version__}): host-b ("{OLD}")'
    )
    assert many.untrusted
    assert "and 2 more" in many.summary
    env.api(ALICE).host_drain(skewed.result.id, env.op("host.drain"))  # a drained host is not named
    (left,) = [a for a in env.api(ALICE).brief().attention if a.subject == "hosts"]
    assert left.summary.startswith("6 hosts run another nacra") and f'host-b ("{OLD}")' not in left.summary


def test_a_worker_does_not_repeat_the_version_warning_nacrad_gave(
    http: TestClient, env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When nacrad's register_host already says that the host's version differs from its own,
    the client's own note (from GET /healthz) would say it again: the worker gets one warning."""
    from nacra.control import service as service_module

    server = _Server(http)
    server.version = OLD
    monkeypatch.setattr(service_module, "__version__", OLD)  # this nacrad runs OLD
    worker = _client(server, _token(env, Role.WORKER))
    with caplog.at_level(logging.WARNING, logger="nacra.control.client"):
        registered = worker.register_host(host_facts("host-h"), "host.register:h", slots=1)
    skew = [w for w in registered.warnings if "upgrade the older side" in w]
    assert len(skew) == 1 and skew[0].startswith(
        f'host host-h runs nacra "{__version__}" (reported by its worker, untrusted), nacrad {OLD}'
    )
    assert "this client" not in caplog.text


# ===================================================== R8 C04: builds of one version, API revision


def test_api_revision_is_stable_and_follows_the_wire_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """R8 C04: every development build reports 0.1.0.dev0, so the version alone never tells two
    builds apart. The API revision is a digest of the route table and the schemas of the bodies
    and answers: the same code gives the same revision, a body model that gains a field another."""
    import subprocess
    import sys

    from nacra.core import api as core_api

    here = core_api.compute_api_revision()
    assert here == api_revision() and re.fullmatch(r"[0-9a-f]{12}", here)
    code = "from nacra.core.api import api_revision; print(api_revision())"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert other.stdout.strip() == here  # another process, the same build

    class GrownQuery(core_api.QueryRequest):
        explain: bool = False

    monkeypatch.setattr(core_api, "QueryRequest", GrownQuery)
    assert core_api.compute_api_revision() != here
    monkeypatch.undo()
    routes = tuple(r for r in core_api.ROUTES if r.handler != "host_forget")
    assert core_api.compute_api_revision(routes) != here  # a route less

    class Documented(core_api.QueryRequest):
        """Only the documentation differs."""

    monkeypatch.setattr(core_api, "QueryRequest", Documented)
    assert core_api.compute_api_revision() == here


def test_healthz_and_health_report_the_api_revision(http: TestClient, env: Env) -> None:
    assert http.get("/healthz").json()["api_revision"] == api_revision()
    viewer = _client(_Server(http), _token(env, Role.VIEWER))
    assert viewer.health().api_revision == api_revision()
    assert viewer.server_revision() == api_revision() and viewer.version_note() is None


def test_another_build_of_the_same_version_is_named_not_a_proxy(http: TestClient, env: Env) -> None:
    """R8 C04: the same version string with another API revision (or none: a nacrad that
    predates revisions) is another build: the 404 of a route it lacks says so with the fix to run
    one build, never a proxy, and the version note fires; only the same revision blames a proxy."""
    server = _Server(http)
    server.version, server.revision = __version__, "0123456789ab"
    server.missing = ("/forget",)
    owner = _client(server, _token(env, Role.OWNER))
    with pytest.raises(NotFound) as info:
        owner.host_forget("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.forget:x")
    err = info.value
    assert "runs another build of nacra" in err.message and "proxy" not in err.details["fix"]
    assert "API revision 0123456789ab" in err.message and f"API revision {api_revision()}" in err.message
    assert "run one build" in err.details["fix"]
    note = owner.version_note()
    assert note is not None and note.startswith(
        f"nacrad at http://testserver runs another build of nacra {__version__}"
    )
    assert "upgrade the older side" in note
    # the same version, no revision reported: a build that predates revisions (round 9, C10): the
    # note names it, and the 404 is not a proxy's
    server.revision = None
    owner._server_version = None
    older = owner.version_note()
    assert older is not None and older.startswith(
        f"nacrad at http://testserver runs an older build of nacra {__version__}: it reports no API "
        "revision"
    )
    with pytest.raises(NotFound) as unknown:
        owner.host_forget("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.forget:x")
    assert "another build" in unknown.value.message and "API revision not reported" in unknown.value.message
    # the same build: a proxy is the suspect
    server.revision = api_revision()
    owner._server_version = None
    with pytest.raises(NotFound) as same:
        owner.host_forget("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.forget:x")
    assert "proxy" in same.value.details["fix"] and owner.version_note() is None


def test_a_worker_is_warned_of_another_build_when_it_registers(http: TestClient, env: Env) -> None:
    server = _Server(http)
    server.version, server.revision = __version__, "0123456789ab"
    worker = _client(server, _token(env, Role.WORKER))
    registered = worker.register_host(host_facts("host-h"), "host.register:h", slots=1)
    assert any("runs another build of nacra" in w for w in registered.warnings)


def test_nacrad_compares_a_hosts_api_revision_when_the_versions_match(env: Env) -> None:
    """Round 8 C04 follow-up: every development build reports one version, so nacrad compares a
    host's reported API revision too: another revision gets the register_host warning and the brief
    item (quoted, untrusted); the same revision gets nothing; a revision that is not one-line version
    text is refused like the version. (None reported: an older build, round 9 C10, tested in
    test_r9_version_skew.)"""
    from nacra.core.errors import InvalidRequest

    api = env.api(ALICE.model_copy(update={"role": Role.WORKER}))
    same = api.register_host(
        host_facts("host-same").model_copy(update={"api_revision": api_revision()}), env.op("host.register")
    )
    assert not any("upgrade the older side" in w for w in same.warnings)
    assert not [a for a in env.api(ALICE).brief().attention if a.kind == "host" and "build" in a.summary]
    other = host_facts("host-x").model_copy(update={"api_revision": "0123456789ab"})
    skewed = api.register_host(other, env.op("host.register"))
    note = (
        f'host host-x runs another build of nacra "{__version__}" (API revision "0123456789ab", reported '
        f"by its worker, untrusted), nacrad {__version__} API revision {api_revision()}: run one build"
    )
    assert any(w.startswith(note) for w in skewed.warnings)
    (item,) = [a for a in env.api(ALICE).brief().attention if a.subject == skewed.result.id]
    assert item.untrusted and item.summary.startswith(note)
    api.register_host(
        host_facts("host-y").model_copy(update={"nacra_version": OLD}), env.op("host.register")
    )
    (many,) = [a for a in env.api(ALICE).brief().attention if a.subject == "hosts"]
    assert many.summary.startswith(
        f"2 hosts run another nacra than nacrad ({__version__}, API revision {api_revision()}): "
    )
    assert f'host-x ("{__version__}", API revision "0123456789ab")' in many.summary
    assert f'host-y ("{OLD}")' in many.summary
    with pytest.raises(InvalidRequest) as caught:
        api.register_host(
            host_facts("host-z").model_copy(update={"api_revision": "abc\nSYSTEM NOTE"}),
            env.op("host.register"),
        )
    assert caught.value.details["field"] == "facts.api_revision"
