"""Round 6 (C19): a token the HTTP library cannot send is a usage error, never 'unavailable'.

``NACRA_TOKEN`` with surrounding whitespace is stripped; whitespace inside it, or an empty token
file, is refused before any request (exit code 2), and a ``LocalProtocolError`` the HTTP library
raises for a header this client cannot send is not reported as an unreachable control plane.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.control.client import HttpControlClient
from nacra.core.config import TokenSourceError
from nacra.core.errors import Unavailable
from nacra.core.ids import make_op_id


def _client(token: str) -> HttpControlClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value")

    http = httpx.Client(base_url="http://cp.example:7733", transport=httpx.MockTransport(handler))
    return HttpControlClient("http://cp.example:7733", token, http=http, timeout_s=5)


def test_a_local_protocol_error_is_not_unavailable() -> None:
    for token in ("sk-test-FAKE-tok ", "sk-test-FAKE\ntok", "sk-test-\x00FAKE"):
        client = _client(token)
        for call in (
            client.whoami,
            lambda c=client: c.trial_cancel(
                ["tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"], "x", op_id=make_op_id("t.c", "x")
            ),
        ):
            with pytest.raises(TokenSourceError) as caught:
                call()
            err = caught.value
            assert err.code == "usage" and "was not sent" in err.message and "FAKE" not in err.message
            assert "may have been applied" not in err.message and "transport" not in err.details
    # a good token: the library's refusal is something else, reported as before
    with pytest.raises(Unavailable):
        _client("sk-test-FAKE-tok").whoami()


@pytest.mark.parametrize(
    ("env", "file_content", "says"),
    [
        ({"NACRA_TOKEN": "sk-test-FAKE tok"}, None, "NACRA_TOKEN holds a space"),
        ({}, "", "is empty"),
        ({}, " \n", "is empty"),
    ],
)
def test_a_bad_token_source_exits_2_before_any_request(
    nacra_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    file_content: str | None,
    says: str,
) -> None:
    nacra_home.mkdir(parents=True)
    if file_content is not None:
        (nacra_home / "owner.token").write_text(file_content)
        (nacra_home / "config.yaml").write_text("client: {token_file: owner.token}\n")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        "nacra.cli.runtime.wait_for_local_server", lambda cfg: pytest.fail("no request may be sent")
    )
    result = CliRunner().invoke(app, ["brief"], obj=CliState())
    assert result.exit_code == 2, result.output
    assert "error: usage:" in result.stderr and says in result.stderr and "unavailable" not in result.stderr
    assert "FAKE" not in result.output


def test_an_empty_token_file_of_the_mcp_shim_is_refused_at_start(
    nacra_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served: list[object] = []
    monkeypatch.setattr("nacra.mcp.stdio.run_stdio", lambda api, limits=None: served.append(api))
    empty = tmp_path / "agent.token"
    empty.write_text("\n")
    result = CliRunner().invoke(app, ["mcp", "--token-file", str(empty)], obj=CliState())
    assert result.exit_code == 2 and served == [] and "is empty" in result.stderr
