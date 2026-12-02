"""Round 8 (C30): a CLI pointed at another home's nacrad got 'unknown token' with no hint.

Every home records a random id (``meta.home_id``, not a secret) that ``GET /healthz`` reports.
A client that knows its own home's id (the CLI, from the home's database) and gets ``401 unknown
token`` from a nacrad of another home says that the nacrad serves another home and how to reach
the right one; a client that does not know its home's id gets the possibility in the fix.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from control_fakes import ALICE, Env
from starlette.testclient import TestClient

from nacra.control.app import create_app
from nacra.control.client import HttpControlClient
from nacra.control.db import HOME_ID_KEY, Database, read_home_id
from nacra.core.errors import Unauthorized
from nacra.core.models import Role

pytestmark = pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")


@pytest.fixture
def http(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(env.plane), base_url="http://testserver") as client:
        yield client


def _client(http: TestClient, token: str, home_id: str | None) -> HttpControlClient:
    def forward(request: httpx.Request) -> httpx.Response:
        answer = http.request(
            request.method, request.url.path, params=request.url.params, headers=dict(request.headers)
        )
        return httpx.Response(answer.status_code, content=answer.content, headers=dict(answer.headers))

    transport = httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(forward))
    return HttpControlClient("http://testserver", token, http=transport, timeout_s=5, home_id=home_id)


def test_healthz_reports_the_home_id(http: TestClient, env: Env) -> None:
    home_id = http.get("/healthz").json()["home_id"]
    assert home_id == env.plane.db.home_id and home_id.startswith("home_") and len(home_id) == 21
    assert read_home_id(env.plane.db.path) == home_id


def test_a_token_of_another_home_names_the_other_home(http: TestClient, env: Env) -> None:
    served = env.plane.db.home_id
    client = _client(http, "yhr_from-another-home", home_id="home_0000000000000000")
    with pytest.raises(Unauthorized) as info:
        client.brief()
    err = info.value
    assert err.message.startswith(
        "unknown token: the nacrad at http://testserver serves another Nacra home"
    )
    assert served in err.message and "home_0000000000000000" in err.message
    assert err.details["reason"] == "other_home" and err.details["server_home_id"] == served
    assert "NACRA_URL" in err.details["fix"] and "NACRA_HOME" in err.details["fix"]


def test_the_same_home_keeps_the_plain_refusal(http: TestClient, env: Env) -> None:
    client = _client(http, "yhr_not-a-token", home_id=env.plane.db.home_id)
    with pytest.raises(Unauthorized) as info:
        client.brief()
    assert info.value.message == "unknown token" and "another Nacra home" not in info.value.details["fix"]
    # a valid token of this home is not affected
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    viewer = api.token_create(Role.VIEWER, env.op(), user="vic").result.token
    assert _client(http, viewer, home_id=env.plane.db.home_id).whoami().user == "vic"


def test_a_client_without_a_home_id_gets_the_possibility_in_the_fix(http: TestClient, env: Env) -> None:
    client = _client(http, "yhr_not-a-token", home_id=None)
    with pytest.raises(Unauthorized) as info:
        client.brief()
    err = info.value
    assert err.message == "unknown token" and err.details["server_home_id"] == env.plane.db.home_id
    assert "serves another Nacra home than the one the token is from" in err.details["fix"]
    assert "token create" in err.details["fix"]


def test_an_older_home_gets_an_id_when_it_is_opened(tmp_path: Path) -> None:
    path = tmp_path / "nacra.db"
    Database(path, read_connections=0).close()
    conn = sqlite3.connect(path)
    conn.execute("DELETE FROM meta WHERE key = ?", (HOME_ID_KEY,))
    conn.commit()
    conn.close()
    assert read_home_id(path) is None and read_home_id(tmp_path / "missing.db") is None
    db = Database(path, read_connections=0)
    assert db.home_id.startswith("home_") and read_home_id(path) == db.home_id
    db.close()
