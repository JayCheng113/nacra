"""Round 9 (C10): a peer of the same version that reports no API revision predates revisions, so it
is an older build: the client's note says so, the CLI's first mutation carries the note (not only a
worker's registration or the answer after a lost one), and nacrad's register_host warning and
brief's host item name a worker that reports no revision."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import yaml
from control_fakes import ALICE, Env, host_facts, spec
from starlette.testclient import TestClient
from test_r7_client_versions import _client, _Server, _token
from typer.testing import CliRunner

from nacra import __version__
from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.control.app import create_app
from nacra.control.brief import build_skewed
from nacra.control.client import CLI_RESEND_FIX, HttpControlClient
from nacra.core.api import api_revision
from nacra.core.models import Role

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


@pytest.fixture
def http(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(env.plane), base_url="http://testserver") as client:
        yield client


def test_a_same_version_nacrad_without_a_revision_is_an_older_build() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "version": __version__})

    http = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    client = HttpControlClient("http://127.0.0.1:1", "tok-not-real", http=http)
    assert client._same_build() is False
    note = client.version_note()
    assert note is not None and "runs an older build of nacra" in note and "no API revision" in note
    assert api_revision() in note and "upgrade the older side" in note


def test_the_first_mutation_carries_the_note_once(http: TestClient, env: Env) -> None:
    env.task("t1")
    server = _Server(http)
    server.version, server.revision = __version__, "0123456789ab"
    owner = _client(server, _token(env, Role.OWNER))
    owner.health()  # a read: no note
    first = owner.campaign_apply(spec(), dry_run=True, op_id="campaign.apply:1")
    assert [w for w in first.warnings if "runs another build of nacra" in w]
    second = owner.campaign_apply(spec(), dry_run=True, op_id="campaign.apply:2")
    assert not [w for w in second.warnings if "another build" in w]  # once per client


def test_cli_apply_against_an_older_build_prints_the_note(http: TestClient, env: Env, tmp_path: Path) -> None:
    env.task("t1")
    server = _Server(http)
    server.version, server.revision = __version__, None  # a nacrad that predates API revisions
    token = _token(env, Role.OWNER)

    class Runtime:
        def control(self, cfg, *, session=None, harness=None):  # type: ignore[no-untyped-def]
            return _client(server, token, resend_fix=CLI_RESEND_FIX, log_mutation_notes=False)

    file = tmp_path / "camp.yaml"
    file.write_text(yaml.safe_dump(spec().model_dump(mode="json", exclude_defaults=True)))
    result = CliRunner().invoke(app, ["campaign", "apply", str(file)], obj=CliState(runtime=Runtime()))  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    assert result.stderr.count("runs an older build of nacra") == 1


def test_nacrad_names_a_worker_that_reports_no_revision(env: Env) -> None:
    old = host_facts("host-old").model_copy(update={"api_revision": None})
    assert build_skewed(old, __version__) is True
    assert build_skewed(host_facts("host-new"), __version__) is False
    api = env.api(ALICE.model_copy(update={"role": Role.WORKER}))
    registered = api.register_host(old, env.op("host.register"))
    note = f'host host-old runs an older build of nacra "{__version__}" (it reports no API revision'
    assert any(w.startswith(note) for w in registered.warnings)
    (item,) = [a for a in env.api(ALICE).brief().attention if a.subject == registered.result.id]
    assert item.kind == "host" and item.untrusted and item.summary.startswith(note)
    api.register_host(
        host_facts("host-x").model_copy(update={"api_revision": "0123456789ab"}), env.op("host.register")
    )
    (many,) = [a for a in env.api(ALICE).brief().attention if a.subject == "hosts"]
    assert f'host-old ("{__version__}", API revision not reported (an older build))' in many.summary
