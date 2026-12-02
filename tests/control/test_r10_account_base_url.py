"""Round 10 (C02): the HTTP client dumped an account_put body through Account._shown_base_url, so the
server saw (and stored) ``.../REDACTED`` instead of refusing the credential-bearing URL."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from control_fakes import ALICE, Env
from starlette.testclient import TestClient

from nacra.control.app import create_app
from nacra.control.client import HttpControlClient
from nacra.core.errors import InvalidRequest, NacraError
from nacra.core.models import RAW_BASE_URL, Account, ProviderKind, Role

KEY = "sk-proj-" + "Ab3dE" * 8
BAD_URLS = [
    "https://u:pw@x.invalid/v1",
    f"https://x.invalid/v1/{KEY}",
    f"https://x.invalid/v1?api_key={KEY}",
    f"https://x.invalid/v1#{KEY}",
]


def _account(url: str, name: str = "bu31") -> Account:
    return Account(name=name, owner="alice", provider=ProviderKind.OPENAI_COMPATIBLE, base_url=url)


def test_the_client_sends_the_base_url_as_given() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/accounts"):
            seen.append(json.loads(request.content))
        return httpx.Response(503, json={"error": {"code": "unavailable", "message": "stop here"}})

    http = httpx.Client(base_url="http://cp.example:7733", transport=httpx.MockTransport(handler))
    client = HttpControlClient("http://cp.example:7733", "sk-test-FAKE-token", http=http, timeout_s=5)
    url = "https://x.invalid/v1/plain"
    with pytest.raises(NacraError):
        client.account_put(_account(url), op_id="account.put:1")
    assert seen[0]["account"]["base_url"] == url


@pytest.mark.parametrize("url", BAD_URLS)
def test_the_client_refuses_a_credential_url_before_sending(url: str) -> None:
    """Round 10 review: a direct HttpControlClient.account_put (not the CLI) sent a credential URL
    raw, which a server older than round 9 stores and shows to every user."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(503, json={"error": {"code": "unavailable", "message": "stop here"}})

    http = httpx.Client(base_url="http://cp.example:7733", transport=httpx.MockTransport(handler))
    client = HttpControlClient("http://cp.example:7733", "sk-test-FAKE-token", http=http, timeout_s=5)
    with pytest.raises(InvalidRequest) as caught:
        client.account_put(_account(url), op_id="account.put:1")
    assert caught.value.details["field"] == "base_url"
    assert not [r for r in seen if r.url.path.startswith("/v1/accounts")]


def test_only_the_request_context_dumps_the_base_url_raw() -> None:
    account = _account("https://u:pw@x.invalid/v1")
    assert "pw" not in account.model_dump(mode="json")["base_url"]
    assert "pw" not in account.model_dump_json()
    assert account.model_dump(mode="json", context={RAW_BASE_URL: True})["base_url"] == account.base_url
    assert "pw" not in account.model_dump(mode="json", context={RAW_BASE_URL: "yes"})["base_url"]


@pytest.fixture
def http(env: Env) -> Iterator[TestClient]:
    with TestClient(create_app(env.plane), base_url="http://testserver") as client:
        yield client


@pytest.mark.parametrize("url", BAD_URLS)
def test_account_put_over_http_refuses_a_credential_url(http: TestClient, env: Env, url: str) -> None:
    owner = env.plane.repo.tokens("alice")[0]
    api = env.api(ALICE.model_copy(update={"token_id": owner.id}))
    token = api.token_create(Role.OWNER, env.op()).result.token
    client = HttpControlClient("http://testserver", token, http=http)
    with pytest.raises(InvalidRequest) as caught:
        client.account_put(_account(url), op_id="account.put:r10")
    assert caught.value.details["field"] == "base_url"
    # the server refuses it too when a client sends it (the client refuses it before sending)
    with pytest.raises(InvalidRequest) as caught:
        client._call("account_put", account=_account(url), op_id="account.put:r10-raw", if_version=None)
    assert caught.value.details["field"] == "base_url"
    assert env.plane.repo.account("bu31") is None
    good = client.account_put(_account("https://x.invalid/v1"), op_id="account.put:r10-ok").result
    assert good.base_url == "https://x.invalid/v1"
