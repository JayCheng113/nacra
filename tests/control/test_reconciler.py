"""Reconciler: campaign spec (desired state) -> trials, idempotently."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB, Env, spec

from nacra.control.reconciler import desired_trials, diff
from nacra.core.errors import Conflict, InvalidRequest, PolicyDenied
from nacra.core.ids import make_op_id
from nacra.core.models import (
    Account,
    ApprovalClass,
    CredentialRef,
    CredentialSource,
    EvidenceKind,
    ProviderKind,
    Role,
    Trial,
    TrialState,
    Verdict,
)

# ------------------------------------------------------------------------------------- pure


def _trials(env: Env, desired, state: TrialState = TrialState.QUEUED) -> list[Trial]:
    now = env.clock.now()
    return [
        Trial(
            id=f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B{n:02d}",
            spec=d.spec,
            key=d.key,
            launched_by=ALICE,
            state=state,
            created_at=now,
            updated_at=now,
        )
        for n, d in enumerate(desired)
    ]


def test_desired_trials_cover_tasks_arms_kinds_and_samples(env: Env) -> None:
    versions = [env.task("t1"), env.task("t2")]
    campaign = spec(k=3, kinds=["agent", "oracle"])
    desired = desired_trials(campaign, versions)
    assert len(desired) == 2 * 2 * 3
    assert len({d.key for d in desired}) == len(desired)
    assert [d.spec.index for d in desired[:4]] == [0, 0, 0, 0]  # early samples first
    assert desired_trials(campaign, versions, skip_tasks=frozenset({"t1"}))[0].spec.task == "t2"


def test_diff_is_idempotent_and_cancels_only_live_unwanted(env: Env) -> None:
    campaign = spec(k=2, kinds=["agent", "oracle"])
    v1 = env.task("t1")
    desired = desired_trials(campaign, [v1])
    first = diff(desired, [])
    assert len(first.create) == 4 and first.keep == 0
    existing = _trials(env, desired)
    assert diff(desired, existing).create == [] and diff(desired, existing).keep == 4
    # Editing solution/ changes only the oracle dep key: agent trials are kept.
    v2 = env.task("t1", **{"solution/solve.sh": "echo better > hello.txt\n"})
    after = diff(desired_trials(campaign, [v2]), existing)
    assert {d.spec.kind for d in after.create} == {EvidenceKind.ORACLE}
    assert sorted(after.cancel) == sorted(t.id for t in existing if t.spec.kind is EvidenceKind.ORACLE)
    assert after.keep == 2
    # Terminal trials are evidence: never cancelled; cancelled ones do not satisfy a key.
    done = [t.model_copy(update={"state": TrialState.COMMITTED}) for t in existing]
    assert diff(desired_trials(campaign, [v2]), done).cancel == []
    cancelled = [t.model_copy(update={"state": TrialState.CANCELLED}) for t in existing]
    assert len(diff(desired, cancelled).create) == 4


def test_a_stale_trial_does_not_satisfy_its_key(env: Env) -> None:
    desired = desired_trials(spec(k=2), [env.task("t1")])
    done = [t.model_copy(update={"state": TrialState.COMMITTED}) for t in _trials(env, desired)]
    stale = [done[0].model_copy(update={"verdict": Verdict.STALE}), done[1]]
    result = diff(desired, stale, max_trials=2)
    assert [d.key for d in result.create] == [stale[0].key] and result.keep == 1
    assert result.cancel == []  # STALE is terminal: kept as history, never cancelled
    assert any("re-running 1 STALE trial(s)" in w for w in result.warnings)
    assert not any("max_trials" in w for w in result.warnings)  # STALE trials are not counted


def test_diff_respects_max_trials(env: Env) -> None:
    desired = desired_trials(spec(k=5), [env.task("t1"), env.task("t2")])
    result = diff(desired, [], max_trials=3)
    assert len(result.create) == 3 and "max_trials" in result.warnings[0]
    assert {d.spec.index for d in result.create} <= {0, 1}


# ------------------------------------------------------------------------------------- service


def test_dry_run_plans_and_apply_creates_once(env: Env) -> None:
    env.task("t1")
    env.task("t2")
    campaign = spec(k=2)
    env.control()
    api = env.api(ALICE_AGENT)
    plan = api.campaign_apply(campaign, env.op()).result
    assert len(plan.create) == 4 and plan.approval is ApprovalClass.CONTROLLER and not plan.applied
    assert env.plane.repo.trials(campaign="camp") == []
    op_id = make_op_id("campaign.apply", campaign.spec_hash(), "apply")
    applied = api.campaign_apply(campaign, op_id, dry_run=False)
    assert applied.result.applied and len(applied.result.create) == 4
    trials = env.plane.repo.trials(campaign="camp")
    assert len(trials) == 4 and {t.state for t in trials} == {TrialState.QUEUED}
    assert all(t.launched_by == ALICE_AGENT for t in trials)
    # Same op_id: replayed. New op_id: the reconciler finds every key and creates nothing.
    assert api.campaign_apply(campaign, op_id, dry_run=False).replayed
    again = api.campaign_apply(campaign, env.op(), dry_run=False).result
    assert again.create == [] and again.keep == 4
    assert len(env.plane.repo.trials(campaign="camp")) == 4
    status = api.campaign_get("camp")
    assert status.stats[0].planned == 4 and status.stats[0].pending == 4
    assert status.controller is not None and status.controller.holder == ALICE_AGENT


def test_apply_a_stored_plan_exactly(env: Env) -> None:
    env.task("t1")
    campaign = spec(k=1)
    env.control()
    api = env.api(ALICE_AGENT)
    plan = api.campaign_apply(campaign, env.op()).result
    applied = api.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id).result
    assert applied.id == plan.id and applied.applied
    assert env.plane.repo.plan(plan.id)[0].applied
    with pytest.raises(Conflict):
        api.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id)
    other = spec(k=2)
    with pytest.raises(Conflict):
        api.campaign_apply(other, env.op(), dry_run=False, plan_id=plan.id)
    stale_plan = api.campaign_apply(spec(k=3), env.op()).result
    env.clock.advance(env.plane.config.limits.plan_ttl_s + 1)
    env.control()
    with pytest.raises(Conflict, match="expired"):
        api.campaign_apply(spec(k=3), env.op(), dry_run=False, plan_id=stale_plan.id)


def test_tests_edit_replaces_queued_trials(env: Env) -> None:
    env.task("t1")
    campaign = spec(k=1, kinds=["agent", "nop"])
    env.apply(campaign)
    old = {t.spec.kind: t for t in env.plane.repo.trials(campaign="camp")}
    env.task("t1", **{"tests/test.sh": "test -s hello.txt\n"})
    plan = env.apply(campaign).result
    assert len(plan.create) == 2 and sorted(plan.cancel) == sorted(t.id for t in old.values())
    states = {t.id: t.state for t in env.plane.repo.trials(campaign="camp")}
    assert all(states[t.id] is TrialState.CANCELLED for t in old.values())


def test_accounts_must_belong_to_the_launching_user(env: Env) -> None:
    env.task("t1")
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    env.api(BOB).account_put(
        Account(name="bobs", owner="bob", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(spec(accounts=["bobs"]), env.op())
    assert err.value.rule == "core.account.owner"
    with pytest.raises(InvalidRequest, match="not registered"):
        env.api(ALICE_AGENT).campaign_apply(spec(accounts=["nobody"]), env.op())


def test_missing_policies_are_rejected(env: Env) -> None:
    env.task("t1")
    with pytest.raises(InvalidRequest, match="not defined"):
        env.api(ALICE_AGENT).campaign_apply(spec(policies={"placement": ["nope"]}), env.op())
    env.policy("q", "qualify", "True")
    with pytest.raises(InvalidRequest, match="is a qualify policy"):
        env.api(ALICE_AGENT).campaign_apply(spec(policies={"confirm": ["q"]}), env.op())


def test_owner_class_plans_need_a_human_owner(env: Env) -> None:
    env.task("t1")
    env.policy("big_plans", "approval", "'owner' if plan.create > 1 else 'controller'")
    campaign = spec(k=2, policies={"approval": ["big_plans"]})
    env.control()
    api = env.api(ALICE_AGENT)
    plan = api.campaign_apply(campaign, env.op()).result
    assert plan.approval is ApprovalClass.OWNER and plan.approval_policies == ["big_plans"]
    with pytest.raises(PolicyDenied) as err:
        api.campaign_apply(campaign, env.op(), dry_run=False)
    assert err.value.rule == "core.plan.approval"
    with pytest.raises(PolicyDenied) as err:
        api.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id)
    assert err.value.rule == "core.plan.approval"
    owner_agent = ALICE_AGENT.model_copy(update={"role": Role.OWNER})
    with pytest.raises(PolicyDenied) as err:
        env.api(owner_agent).plan_approve(plan.id, env.op())
    assert err.value.rule == "core.principal.human_only"
    approved = env.api(ALICE).plan_approve(plan.id, env.op()).result
    assert approved.approved_by == ALICE and not approved.applied
    brief_items = [a.kind for a in env.api(ALICE_AGENT).brief().attention]
    assert "approval" not in brief_items
    applied = api.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id).result
    assert applied.applied and len(env.plane.repo.trials(campaign="camp")) == 2


def test_task_selector_names_and_expression(env: Env) -> None:
    env.task("t1")
    env.task("t2")
    env.task("t3")
    named = spec(tasks={"names": ["t1", "t2", "missing"]})
    plan = env.api(ALICE_AGENT).campaign_apply(named, env.op()).result
    assert {p.task for p in plan.create} == {"t1", "t2"}
    assert any("missing" in w for w in plan.warnings)
    expr = spec(tasks={"expr": "task.name != 't2'"})
    plan = env.api(ALICE_AGENT).campaign_apply(expr, env.op()).result
    assert {p.task for p in plan.create} == {"t1", "t3"}


def test_budget_cap_on_total_trials(env: Env) -> None:
    env.task("t1")
    campaign = spec(k=5, budget={"max_trials": 3})
    plan = env.apply(campaign).result
    assert len(plan.create) == 3
    assert env.apply(campaign).result.create == []
