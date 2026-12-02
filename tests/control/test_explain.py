"""explain_placement: an arm is resolved through its campaign; trials that ran say where."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, Env, spec

from nacra.core.api import PlacementRequest
from nacra.core.errors import InvalidRequest, NotFound
from nacra.core.models import CampaignSpec, Role, TrialState


def _harbor_campaign(name: str) -> CampaignSpec:
    return CampaignSpec.model_validate(
        {
            "name": name,
            "tasks": {"labels": {"suite": "toy"}},
            "arms": [{"name": "h-arm", "harness": {"kind": "harbor", "version": "0.27.0"}, "k": 1}],
        }
    )


def test_an_arm_without_a_campaign_is_resolved_or_refused(env: Env) -> None:
    env.task("t1")
    env.host(runtimes=())  # no container runtime: a harbor arm cannot run here
    env.apply(_harbor_campaign("harbor-a"))
    api = env.api(ALICE)
    explanation = api.explain_placement(request=PlacementRequest(task="t1", arm="h-arm"))
    assert explanation.campaign == "harbor-a"
    (placement,) = explanation.hosts
    assert placement.violated == ["core.runtime"] and explanation.would_choose is None

    with pytest.raises(NotFound) as missing:
        api.explain_placement(request=PlacementRequest(task="t1", arm="no-such-arm"))
    message = missing.value.message
    assert message.endswith("(campaign=<name>; CLI: --campaign <name>)") and "will" not in message
    env.apply(_harbor_campaign("harbor-b"))
    with pytest.raises(InvalidRequest) as err:
        api.explain_placement(request=PlacementRequest(task="t1", arm="h-arm"))
    assert err.value.details["candidates"] == ["harbor-a", "harbor-b"]
    pinned = api.explain_placement(request=PlacementRequest(task="t1", arm="h-arm", campaign="harbor-b"))
    assert pinned.campaign == "harbor-b"


def test_a_trial_that_ran_reports_its_host(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.host("host-b")
    env.apply(spec(k=1))
    queued = env.plane.repo.trials(campaign="camp")[0]
    before = env.api(ALICE).explain_placement(trial=queued.id)
    assert before.ran_on is None and before.would_choose is not None
    committed = env.commit(env.lease(host))
    after = env.api(ALICE).explain_placement(trial=committed.id)
    assert after.ran_on == host and after.trial == committed.id and after.campaign == "camp"


def test_explain_reports_a_token_cap_hold(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=4)
    bootstrap = next(t for t in env.plane.repo.tokens("alice") if t.role is Role.OWNER)
    owner = env.api(ALICE.model_copy(update={"token_id": bootstrap.id}))
    issued = owner.token_create(Role.CONTROLLER, env.op(), max_concurrent_trials=1).result
    capped = env.plane.authenticate(issued.token)
    env.apply(spec(k=2), principal=capped)
    assert env.lease(host) is not None  # the cap's one active trial
    (queued,) = env.plane.repo.trials(campaign="camp", state="queued")
    explanation = env.api(ALICE).explain_placement(trial=queued.id)
    assert explanation.would_choose is None
    (placement,) = explanation.hosts
    assert not placement.eligible and placement.violated == ["core.token.cap"]
    assert issued.info.id in placement.reasons[-1] and "max_concurrent_trials is 1" in placement.reasons[-1]
    held = [a for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "held"]
    assert len(held) == 1 and "core.token.cap" in held[0].summary and held[0].subject == "camp"
    # an agent's step first, then the CLI one (R4-MCP-15, C25)
    assert "ask the token's user to raise the cap (CLI: nacra token list" in held[0].summary
    # a hypothetical trial of the capped token is held as well; the uncapped caller's is not
    request = PlacementRequest(task="t1", arm="model-a", campaign="camp")
    assert env.api(capped).explain_placement(request=request).would_choose is None
    assert env.api(ALICE).explain_placement(request=request).would_choose == host
    running = [t for t in env.plane.repo.trials(campaign="camp") if t.state is not TrialState.QUEUED]
    assert "core.token.cap" not in env.api(ALICE).explain_placement(trial=running[0].id).hosts[0].violated


def test_policy_reasons_quote_the_fix_with_its_writer(env: Env) -> None:
    """R6 C14: a placement policy's reason gives the system's words first, then its fix quoted (escaped,
    cut) with who wrote it, or its evaluation error quoted; built-in reasons keep their plain form."""
    env.task("t1")
    env.host("host-a")
    fix = "Ask ‮me‬ first. " + "x" * 300
    env.policy("needs_gpu", "placement", "host.labels.get('gpu') == 'yes'", fix=fix)
    env.policy("broken", "placement", "host.no_such_field == 1")
    env.policy("plain", "placement", "False")
    env.apply(spec(k=1, policies={"placement": ["needs_gpu", "broken", "plain"]}))
    (queued,) = env.plane.repo.trials(campaign="camp")
    (placement,) = env.api(ALICE).explain_placement(trial=queued.id).hosts
    reasons = dict(zip(placement.violated, placement.reasons, strict=True))
    gpu = reasons["needs_gpu"]
    assert gpu.startswith(
        'needs_gpu: the placement policy is false; fix (policy text by alice, untrusted): "Ask '
    )
    assert "‮" not in gpu and "\\u202e" in gpu  # escaped
    assert gpu.endswith('…"') and len(gpu) < 300  # cut
    assert reasons["broken"].startswith(
        'broken: the placement policy failed (an error counts as false); error (untrusted): "'
    )
    assert reasons["plain"] == "plain: the placement policy is false"
