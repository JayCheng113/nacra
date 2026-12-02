"""Round 7: a token's agent and harness are short names (C10), and the token refusals choose the
article from the role name (C38)."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, BOB, Env
from pydantic import ValidationError

from nacra.core.api import TokenCreate
from nacra.core.errors import Forbidden, InvalidRequest
from nacra.core.models import Principal, Role

UNSAFE_HARNESSES = [
    "cc\nhint: forged by bob",
    "cc\n",  # a trailing line feed: Python's '$' would let it through
    "codex\x1b]0;T\x07",
    "codex‮txe",
    'x, trusted) "ok"; core.ok: eligible (by alice',
    "has space",
    "x" * 65,
]


def _alice(env: Env) -> Principal:
    owner = env.plane.repo.tokens("alice")[0]
    return ALICE.model_copy(update={"token_id": owner.id})


@pytest.mark.parametrize("harness", UNSAFE_HARNESSES)
def test_token_create_refuses_a_harness_or_agent_with_control_characters(env: Env, harness: str) -> None:
    api = env.api(_alice(env))
    with pytest.raises(InvalidRequest) as caught:
        api.token_create(Role.CONTROLLER, env.op("t"), agent="planner", harness=harness)
    assert caught.value.details["field"] == "harness" and "'claude-code'" in caught.value.message
    assert "--harness claude-code" in caught.value.details["fix"]
    agent = harness.replace("x" * 65, "x" * 129)
    with pytest.raises(InvalidRequest) as caught:
        api.token_create(Role.CONTROLLER, env.op("t"), agent=agent, harness="codex")
    assert caught.value.details["field"] == "agent" and "--agent planner" in caught.value.details["fix"]
    # the HTTP schema refuses them too
    with pytest.raises(ValidationError):
        TokenCreate(role=Role.CONTROLLER, agent="planner", harness=harness, op_id="x")
    with pytest.raises(ValidationError):
        TokenCreate(role=Role.CONTROLLER, agent=agent, op_id="x")
    assert all(t.harness in (None,) for t in env.plane.repo.tokens("alice"))  # nothing was minted


def test_token_create_keeps_short_names(env: Env) -> None:
    api = env.api(_alice(env))
    issued = api.token_create(Role.CONTROLLER, env.op("t"), agent="planner.v2", harness="gemini-cli_1.0")
    assert issued.result.info.agent == "planner.v2" and issued.result.info.harness == "gemini-cli_1.0"
    TokenCreate(role=Role.CONTROLLER, agent="a" * 128, harness="h" * 64, op_id="x")


def test_mint_refusal_wording_for_auditor(env: Env) -> None:
    with pytest.raises(Forbidden) as caught:  # bob holds auditor; his controller token cannot mint it
        env.api(BOB).token_create(Role.AUDITOR, env.op("t"))
    message, fix = caught.value.message, caught.value.details["fix"]
    assert "a controller token mints only controller or viewer tokens" in message
    assert message.endswith("ask an owner for an auditor token") and fix.endswith("an auditor token")
    assert "a auditor" not in message + fix
    auditor = Principal(user="bob", role=Role.AUDITOR)
    with pytest.raises(Forbidden) as caught:
        env.api(auditor).token_create(Role.CONTROLLER, env.op("t"))
    assert caught.value.message.startswith("an auditor token mints only auditor or viewer tokens")
    assert caught.value.message.endswith("ask an owner for a controller token")
    vic = Principal(user="vic", role=Role.VIEWER)
    with pytest.raises(Forbidden) as caught:  # vic does not hold owner
        env.api(vic).token_create(Role.OWNER, env.op("t"))
    assert "so for an owner token ask an owner for a user that holds it" in caught.value.details["fix"]


def test_a_viewer_tokens_mint_refusal_names_viewer_once(env: Env) -> None:
    """R8-RT-6: a viewer token mints only viewer tokens (it read 'only viewer or viewer tokens')."""
    viewer = Principal(user="bob", role=Role.VIEWER)  # bob holds controller
    with pytest.raises(Forbidden) as caught:
        env.api(viewer).token_create(Role.CONTROLLER, env.op("t"))
    message = caught.value.message
    assert message.startswith("a viewer token mints only viewer tokens; ") and "or viewer" not in message
    assert message.endswith("ask an owner for a controller token")


@pytest.mark.parametrize("usd", [float("inf"), float("-inf"), float("nan"), -1.0])
def test_an_in_process_token_create_refuses_a_non_finite_usd_cap(env: Env, usd: float) -> None:
    """Round 8 C23 follow-up: the library call refuses a non-finite or negative max_usd_per_day as
    invalid_request naming the field, as TokenCreate does over HTTP (it raised a raw ValidationError)."""
    with pytest.raises(InvalidRequest) as caught:
        env.api(_alice(env)).token_create(Role.VIEWER, env.op("usd"), max_usd_per_day=usd)
    assert caught.value.details["field"] == "max_usd_per_day"
    issued = env.api(_alice(env)).token_create(Role.VIEWER, env.op("ok"), max_usd_per_day=5.0)
    assert issued.result.info.max_usd_per_day == 5.0
