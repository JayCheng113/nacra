"""Regression tests for the third dogfooding round of the control plane: who last wrote a required
policy, binding changes in campaign specs, work items in another user's campaign, the last-owner guard
and minted caps."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB, Env, make_env, spec

from nacra.core.config import PolicyConfig
from nacra.core.errors import PolicyDenied
from nacra.core.models import (
    ApprovalClass,
    PolicyBindings,
    PolicyHook,
    Principal,
    Role,
    TrialState,
    Verdict,
)

# ================================================================ policies.required: a human owner's content


@pytest.fixture
def written_then_required(env: Env) -> Iterator[Env]:
    """Policies written while no name was required (by alice's agent, and by bob, a human controller),
    then listed under policies.required and the control plane restarted."""
    env.api(ALICE_AGENT).policy_put("own_hosts_only", PolicyHook.PLACEMENT, "True", env.op())
    env.api(BOB).policy_put("team_guard", PolicyHook.PLACEMENT, "True", env.op())
    env.api(BOB).policy_put("confirm_any", PolicyHook.CONFIRM, "True", env.op())
    env.api(BOB).policy_put("audited", PolicyHook.VERDICT, "True", env.op())
    env.plane.close()
    required = PolicyBindings(
        placement=["own_hosts_only", "team_guard"], confirm=["confirm_any"], verdict=["audited"]
    )
    config = env.plane.config.model_copy(update={"policies": PolicyConfig(required=required)})
    second = make_env(config, env.clock)
    yield second
    second.plane.close()


def test_a_required_policy_last_written_by_an_agent_fails_closed(written_then_required: Env) -> None:
    env = written_then_required
    env.task("t1")
    host = env.host()
    plan = env.api(ALICE).campaign_apply(spec("camp", k=1), env.op()).result
    # approval: owner-class, each name listed with who wrote it and the one command that ends it
    assert plan.approval is ApprovalClass.OWNER
    assert set(plan.approval_policies) == {"own_hosts_only", "team_guard", "confirm_any", "audited"}
    warned = [w for w in plan.warnings if w.startswith("required ")]
    assert any(
        "'own_hosts_only' was last set by alice/claude-code:ses_" in w
        and "`nacra policy put own_hosts_only.cel --if-version 1`" in w
        for w in warned
    )
    assert any("'team_guard' was last set by bob (controller), not by a human owner" in w for w in warned)
    # placement: the trials of an owner-approved plan run nowhere until a human owner puts it again
    env.api(ALICE).plan_approve(plan.id, env.op())
    env.control("camp", ALICE)
    env.api(ALICE).campaign_apply(spec("camp", k=1), env.op(), dry_run=False, plan_id=plan.id)
    assert env.lease(host) is None
    (trial,) = env.plane.repo.trials(campaign="camp")
    (placement,) = env.api(ALICE).explain_placement(trial=trial.id).hosts
    assert placement.violated == ["core.policy", "core.policy"]
    assert any("was last set by" in r and "--if-version 1" in r for r in placement.reasons)
    # brief: one item per name, with the remedy
    items = {
        a.subject: a.summary
        for a in env.api(ALICE_AGENT).brief().attention
        if a.subject.startswith("policies.required/")
    }
    assert set(items) == {
        "policies.required/own_hosts_only",
        "policies.required/team_guard",
        "policies.required/confirm_any",
        "policies.required/audited",
    }
    assert "no trial is placed" in items["policies.required/team_guard"]
    assert "nacra policy put team_guard.cel --if-version 1" in items["policies.required/team_guard"]
    # a human owner reviews them and puts them again (same content): now they count
    for name, hook in (("own_hosts_only", "placement"), ("team_guard", "placement")):
        env.api(ALICE).policy_put(name, PolicyHook(hook), "True", env.op(), if_version=1)
    assignment = env.lease(host)
    assert assignment is not None and assignment.trial.id == trial.id
    # confirm: a required confirm policy a non-owner wrote does not ratify anything
    committed = env.commit(assignment)
    assert committed.state is TrialState.COMMITTED and committed.verdict is Verdict.PENDING
    # verdict: changes are denied with the remedy as the fix
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).verdict_propose(trial.id, Verdict.GENUINE_PASS, env.op(), reason="looked")
    assert err.value.rule == "core.policy" and "was last set by bob (controller)" in err.value.message
    assert "nacra policy put audited.cel --if-version 1" in err.value.fix
    left = {a.subject for a in env.api(ALICE).brief().attention if a.subject.startswith("policies.required/")}
    assert left == {"policies.required/confirm_any", "policies.required/audited"}


def test_required_policy_files_and_system_records_count(env: Env) -> None:
    (env.plane.config.policies_dir / "from_file.cel").write_text("// hook: placement\nTrue\n")
    env.plane.close()
    required = PolicyBindings(placement=["from_file"])
    config = env.plane.config.model_copy(update={"policies": PolicyConfig(required=required)})
    second = make_env(config, env.clock)
    try:
        second.task("t1")
        plan = second.api(ALICE_AGENT).campaign_apply(spec("camp", k=1), second.op()).result
        assert plan.approval is ApprovalClass.CONTROLLER
        assert not [w for w in plan.warnings if w.startswith("required ")]
    finally:
        second.plane.close()


# ================================================================ bindings: agents tighten, never loosen


def test_an_agent_cannot_loosen_guarded_bindings(env: Env) -> None:
    env.task("t1")
    env.policy("confirm_all", "confirm", "True")
    env.policy("audited", "verdict", "True")
    env.policy("guard", "approval", '"controller"')
    env.policy("near", "placement", "True")
    guarded = {"verdict": ["audited"], "approval": ["guard"]}
    env.apply(spec("camp", k=1, policies=guarded), principal=ALICE)
    env.clock.advance(seconds=400)  # the human's controller lease lapses
    env.control("camp", ALICE_AGENT)
    agent = env.api(ALICE_AGENT)
    for policies, change in (
        ({**guarded, "confirm": ["confirm_all"]}, "confirm +confirm_all"),  # auto-ratification
        ({"approval": ["guard"]}, "verdict -audited"),  # drops a verdict guard
        ({"verdict": ["audited"]}, "approval -guard"),  # drops an approval guard
    ):
        loosened = spec("camp", k=1, policies=policies)
        with pytest.raises(PolicyDenied) as err:
            agent.campaign_apply(loosened, env.op(), dry_run=False)
        assert err.value.rule == "core.principal.human_only" and change in err.value.message
        assert "control.human_only_policy_hooks" in err.value.message
        assert agent.campaign_apply(loosened, env.op()).result.applied is False  # a dry run is fine
    assert env.plane.repo.campaign("camp").spec.policies.confirm == []
    # tightening is allowed: another verdict guard, and placement (not a guarded hook by default)
    tighter = {**guarded, "verdict": ["audited", "audited_too"], "placement": ["near"]}
    env.policy("audited_too", "verdict", "True")
    assert agent.campaign_apply(spec("camp", k=1, policies=tighter), env.op(), dry_run=False).result.applied
    with pytest.raises(PolicyDenied, match="verdict -audited_too"):  # the guard it added stays too
        agent.campaign_apply(spec("camp", k=1, policies=guarded), env.op(), dry_run=False)
    # a new campaign's confirm bindings count as added
    env.control("fresh", ALICE_AGENT)
    with pytest.raises(PolicyDenied) as err:
        agent.campaign_apply(
            spec("fresh", k=1, policies={"confirm": ["confirm_all"]}), env.op(), dry_run=False
        )
    assert err.value.rule == "core.principal.human_only" and err.value.details["bindings"] == [
        "confirm +confirm_all"
    ]
    # the human applies it
    env.clock.advance(seconds=400)
    env.apply(spec("camp", k=1, policies={**guarded, "confirm": ["confirm_all"]}), principal=ALICE)
    assert env.plane.repo.campaign("camp").spec.policies.confirm == ["confirm_all"]
    assert env.plane.repo.campaign("camp").spec.policies.verdict == ["audited"]


def test_approval_policies_see_binding_changes(env: Env) -> None:
    from nacra.policy.context import campaign_vars

    env.task("t1")
    env.policy("confirm_all", "confirm", "True")
    env.policy(
        "bindings_need_owner",
        "approval",
        '"owner" if plan.policies_added["confirm"] or plan.policies_removed["approval"] else "controller"',
    )
    env.policy("sees_bindings", "approval", '"controller" if campaign.policies["confirm"] else "auto"')
    bound = {"approval": ["bindings_need_owner"]}
    env.apply(spec("camp", k=1, policies=bound), principal=ALICE)
    adds = env.api(ALICE).campaign_apply(
        spec("camp", k=1, policies={**bound, "confirm": ["confirm_all"]}), env.op()
    )
    assert adds.result.approval is ApprovalClass.OWNER
    assert adds.result.approval_policies == ["bindings_need_owner"]
    same = env.api(ALICE).campaign_apply(spec("camp", k=1, policies=bound), env.op())
    assert same.result.approval is ApprovalClass.CONTROLLER
    seen = env.api(ALICE).campaign_apply(
        spec("other", k=1, policies={"approval": ["sees_bindings"], "confirm": ["confirm_all"]}), env.op()
    )
    assert seen.result.approval is ApprovalClass.CONTROLLER
    shape = campaign_vars(spec("camp", k=1, policies={"confirm": ["confirm_all"]}))["policies"]
    assert shape == {
        "placement": [],
        "qualify": [],
        "verdict": [],
        "confirm": ["confirm_all"],
        "approval": [],
    }


# ================================================================ tokens: the last owner, minted caps


def test_a_ttl_owner_token_is_not_a_remaining_owner(env: Env) -> None:
    (bootstrap,) = env.plane.repo.tokens("alice")
    alice = env.api(ALICE.model_copy(update={"token_id": bootstrap.id}))
    temporary = alice.token_create(Role.OWNER, env.op(), ttl_s=60).result
    carols = [t for t in env.plane.repo.tokens("carol") if t.role is Role.OWNER]
    assert carols == []  # carol (an owner) has no token yet: the TTL token and alice's are the only ones
    with pytest.raises(PolicyDenied) as err:
        alice.token_revoke(bootstrap.id, env.op())
    assert err.value.rule == "core.token.last_owner"
    assert "only owner tokens that expire would remain" in err.value.message
    assert "without --ttl" in err.value.fix
    # a permanent one counts
    permanent = alice.token_create(Role.OWNER, env.op()).result
    alice.token_revoke(bootstrap.id, env.op())
    with pytest.raises(PolicyDenied):
        env.api(ALICE).token_revoke(permanent.info.id, env.op())
    env.api(ALICE).token_revoke(temporary.info.id, env.op())  # a permanent one remains
    assert env.plane.repo.token(temporary.info.id).revoked


def test_clamped_caps_are_warned(env: Env) -> None:
    capped = (
        env.api(ALICE)
        .token_create(Role.CONTROLLER, env.op(), ttl_s=600, max_concurrent_trials=1, max_usd_per_day=1.0)
        .result
    )
    minter = env.api(Principal(user="alice", role=Role.CONTROLLER, token_id=capped.info.id))
    looser = minter.token_create(
        Role.CONTROLLER, env.op(), ttl_s=7200, max_concurrent_trials=5, max_usd_per_day=100.0
    )
    info = looser.result.info
    assert (info.max_concurrent_trials, info.max_usd_per_day) == (1, 1.0)
    assert "max_concurrent_trials lowered from 5 to 1 (the minting token's cap)" in looser.warnings
    assert "max_usd_per_day lowered from 100 to 1 (the minting token's cap)" in looser.warnings
    assert any("the minting token's expiry" in w and "7200" in w for w in looser.warnings)
    # inheriting the caps, or asking for tighter ones, lowers nothing
    tighter = minter.token_create(Role.CONTROLLER, env.op(), agent="a", max_concurrent_trials=1)
    assert not [w for w in tighter.warnings if "lowered" in w or "expiry" in w]
