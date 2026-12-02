"""Campaign controller lease: one holder per campaign, fencing epoch, second session refused."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from control_fakes import (
    ALICE,
    ALICE_AGENT,
    ALICE_AGENT_2,
    BOB,
    CAROL,
    WORKER,
    Env,
    host_facts,
    make_env,
    spec,
)

from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig, PolicyConfig
from nacra.core.errors import (
    CampaignControlled,
    Conflict,
    Forbidden,
    InvalidRequest,
    LeaseLost,
    OpIdReused,
    PolicyDenied,
)
from nacra.core.events import EventKind
from nacra.core.ids import make_op_id
from nacra.core.models import (
    ApprovalClass,
    CampaignSpec,
    PolicyBindings,
    PolicyHook,
    Principal,
    Role,
    TrialState,
    Verdict,
)


def test_second_session_is_refused_with_the_holder(env: Env) -> None:
    lease = env.api(ALICE_AGENT).controller_acquire("camp", make_op_id("controller.acquire", "camp")).result
    assert lease.epoch == 1 and lease.holder.agent_session == ALICE_AGENT.agent_session
    with pytest.raises(CampaignControlled) as err:
        env.api(ALICE_AGENT_2).controller_acquire("camp", make_op_id("controller.acquire", "camp", "2"))
    assert err.value.details["campaign"] == "camp"
    assert err.value.details["holder"] == ALICE_AGENT.label
    with pytest.raises(CampaignControlled):
        env.api(BOB).controller_acquire("camp", env.op())


def test_same_session_reacquires_the_same_lease(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    first = api.controller_acquire("camp", "controller.acquire:a").result
    env.clock.advance(100)
    again = api.controller_acquire("camp", "controller.acquire:b").result
    assert again.id == first.id and again.epoch == first.epoch and again.expires_at > first.expires_at
    # A context reset that retries with the original op_id gets the original answer back.
    assert api.controller_acquire("camp", "controller.acquire:a").replayed


def test_release_then_another_session_gets_a_new_epoch(env: Env) -> None:
    lease = env.api(ALICE_AGENT).controller_acquire("camp", env.op()).result
    with pytest.raises(CampaignControlled):
        env.api(ALICE_AGENT_2).controller_release("camp", lease.id, env.op())
    env.api(ALICE_AGENT).controller_release("camp", lease.id, env.op())
    second = env.api(ALICE_AGENT_2).controller_acquire("camp", env.op()).result
    assert second.epoch == 2 and second.id != lease.id
    assert env.events(["controller."]) == [
        EventKind.CONTROLLER_ACQUIRED,
        EventKind.CONTROLLER_RELEASED,
        EventKind.CONTROLLER_ACQUIRED,
    ]


def test_releasing_an_ended_lease_says_so_with_a_fix(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    lease = api.controller_acquire("camp", env.op()).result
    api.controller_release("camp", lease.id, env.op())
    with pytest.raises(LeaseLost) as err:  # released already, with a new op_id
        api.controller_release("camp", lease.id, env.op())
    assert "already ended (released)" in err.value.message and err.value.details["state"] == "released"
    assert "controller_acquire" in err.value.details["fix"]
    second = api.controller_acquire("camp", env.op()).result
    env.clock.advance(env.plane.config.leases.controller_ttl_s + 1)
    env.api(BOB).controller_acquire("camp", env.op())  # the lapsed lease went to bob at epoch 3
    with pytest.raises(LeaseLost) as err:
        api.controller_release("camp", second.id, env.op())
    assert err.value.details["state"] == "expired" and err.value.details["current_epoch"] == 3
    assert err.value.details["fix"]


def test_expired_controller_lease_is_announced_and_taken_over(env: Env) -> None:
    env.api(ALICE_AGENT).controller_acquire("camp", env.op())
    env.clock.advance(env.plane.config.leases.controller_ttl_s + 1)
    takeover = env.api(BOB).controller_acquire("camp", env.op()).result
    assert takeover.epoch == 2 and takeover.holder.user == "bob"
    expired = env.plane.events.read(0, ["controller.expired"])
    assert len(expired) == 1 and expired[0].principal.role is Role.SYSTEM
    assert expired[0].data["holder"] == ALICE_AGENT.label


def test_applying_needs_the_controller_lease(env: Env) -> None:
    env.task("t1")
    campaign = spec()
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(campaign, env.op(), dry_run=False)
    assert err.value.rule == "core.campaign.controller" and "controller_acquire" in err.value.fix
    env.api(ALICE_AGENT_2).controller_acquire("camp", env.op())
    with pytest.raises(CampaignControlled):
        env.api(ALICE_AGENT).campaign_apply(campaign, env.op(), dry_run=False)
    # A dry run is read-mostly and allowed while someone else controls the campaign.
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result
    assert len(plan.create) == 2 and not plan.applied


def test_roles_gate_the_controller(env: Env) -> None:
    viewer = Principal(user="vic", role=Role.VIEWER)
    with pytest.raises(Forbidden) as err:
        env.api(viewer).controller_acquire("camp", env.op())
    assert err.value.details["required"] == ["controller", "owner"]
    assert env.api(ALICE).controller_acquire("camp", env.op()).result.holder.user == "alice"


# ================================================================ home-level required policies


@pytest.fixture
def required_env(config: NacraConfig, clock: FakeClock) -> Iterator[Env]:
    """config.yaml binds an approval and a placement policy to every campaign."""
    required = PolicyBindings(approval=["agents_need_owner"], placement=["needs_ssd"])
    environment = make_env(config.model_copy(update={"policies": PolicyConfig(required=required)}), clock)
    environment.plane.bootstrap("alice")
    yield environment
    environment.plane.close()


def test_required_policies_bind_specs_that_omit_them(required_env: Env) -> None:
    env = required_env
    env.task("t1")
    campaign = spec(k=1)  # binds no policies at all
    # Not defined yet: fail closed, owner-class with a warning that names it.
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result
    assert plan.approval is ApprovalClass.OWNER
    assert set(plan.approval_policies) == {"agents_need_owner", "needs_ssd"}
    assert any("required placement policy 'needs_ssd' is not defined" in w for w in plan.warnings)
    alice = env.api(ALICE)
    alice.policy_put(
        "agents_need_owner", PolicyHook.APPROVAL, '"owner" if principal.is_agent else "controller"', env.op()
    )
    alice.policy_put("needs_ssd", PolicyHook.PLACEMENT, "host.facts.work_disk.kind == 'ssd'", env.op())
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result
    assert plan.approval is ApprovalClass.OWNER and plan.approval_policies == ["agents_need_owner"]
    assert not [w for w in plan.warnings if w.startswith("required ")]
    env.control("camp")
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(campaign, env.op(), dry_run=False)
    assert err.value.rule == "core.plan.approval" and err.value.details["policies"] == ["agents_need_owner"]
    assert env.plane.repo.trials(campaign="camp") == []
    # The human's own plan is controller-class; the agent applies an owner-approved plan.
    assert env.api(ALICE).campaign_apply(campaign, env.op()).result.approval is ApprovalClass.CONTROLLER
    env.api(ALICE).plan_approve(plan.id, env.op())
    applied = env.api(ALICE_AGENT).campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id).result
    assert applied.applied
    # The required placement policy applies to trials whose spec binds none.
    hdd = env.api(WORKER).register_host(host_facts("hdd", disk="hdd"), env.op()).result.id
    assert env.lease(hdd) is None
    (trial,) = env.plane.repo.trials(campaign="camp")
    (placement,) = env.api(ALICE).explain_placement(trial=trial.id).hosts
    assert placement.violated == ["needs_ssd"]
    ssd = env.api(WORKER).register_host(host_facts("ssd"), env.op()).result.id
    assignment = env.lease(ssd)
    assert assignment.trial.id == trial.id
    env.commit(assignment)
    # A required verdict policy that is not defined denies verdict changes instead of being skipped.
    required = PolicyBindings(verdict=["audited"])
    env.plane.config = env.plane.config.model_copy(update={"policies": PolicyConfig(required=required)})
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).verdict_propose(
            trial.id, Verdict.GENUINE_FAIL, env.op(), reason="looked", supersedes=Verdict.GENUINE_PASS
        )
    assert err.value.rule == "core.policy" and "audited" in err.value.message


# ================================================================ campaigns belong to their creator

CAROL_AGENT = CAROL.model_copy(
    update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1E", "harness": "gemini-cli"}
)


def _apply_and_release(env: Env, campaign_spec: CampaignSpec, principal: Principal = ALICE_AGENT) -> None:
    api = env.api(principal)
    lease = api.controller_acquire(campaign_spec.name, env.op()).result
    api.campaign_apply(campaign_spec, env.op(), dry_run=False)
    api.controller_release(campaign_spec.name, lease.id, env.op())


def test_only_a_campaigns_creator_members_and_human_owners_control_it(env: Env) -> None:
    env.task("t1")
    _apply_and_release(env, spec("alice-main", k=2))
    first, _ = env.plane.repo.trials(campaign="alice-main")
    carol = env.api(CAROL_AGENT)
    takeover = spec("alice-main", k=1)
    for call in (
        lambda: carol.controller_acquire("alice-main", env.op()),
        lambda: carol.trial_cancel([first.id], "mine now", env.op()),
        lambda: carol.campaign_apply(takeover, env.op(), dry_run=False),
    ):
        with pytest.raises(PolicyDenied) as err:
            call()
        assert err.value.rule == "core.campaign.owner" and "alice" in err.value.fix
    assert len(carol.campaign_apply(takeover, env.op()).result.cancel) == 1  # a dry run is fine
    assert all(t.state is TrialState.QUEUED for t in env.plane.repo.trials(campaign="alice-main"))
    with pytest.raises(PolicyDenied, match="alice"):
        env.api(BOB).controller_acquire("alice-main", env.op())
    # Another session of the creator, and a human owner, may take it.
    for principal in (ALICE_AGENT_2, CAROL):
        api = env.api(principal)
        lease = api.controller_acquire("alice-main", env.op()).result
        api.controller_release("alice-main", lease.id, env.op())
    # The creator (as a human) adds carol as a member; a member controls it but cannot change the
    # members.
    _apply_and_release(env, spec("alice-main", k=2, members=["carol"]), principal=ALICE)
    carol.controller_acquire("alice-main", env.op())
    with pytest.raises(PolicyDenied, match="members"):
        carol.campaign_apply(spec("alice-main", k=1, members=["carol", "bob"]), env.op(), dry_run=False)
    carol.campaign_apply(spec("alice-main", k=1, members=["carol"]), env.op(), dry_run=False)
    assert carol.trial_cancel([first.id], "fewer samples", env.op()).result == [first.id]
    assert env.plane.repo.campaign("alice-main").created_by.user == "alice"


# ------------------------------------------------------------------------------ stale plans


def test_a_plan_made_before_a_task_edit_is_refused_at_apply(env: Env) -> None:
    v1 = env.task("t1")
    env.task("t2")
    plan = env.api(ALICE_AGENT).campaign_apply(spec(k=1), env.op("campaign.plan"), dry_run=True).result
    assert plan.task_versions == {"t1": v1.id, "t2": env.tasks.version("t2").id}
    env.task("t1", **{"solution/solve.sh": "echo bye > hello.txt\n"})  # t1 moves after the dry run
    env.control()
    with pytest.raises(Conflict) as err:
        env.api(ALICE_AGENT).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=plan.id)
    assert err.value.details["reason"] == "plan_stale" and "'t1' moved" in err.value.message
    with pytest.raises(Conflict):  # an owner cannot approve it either
        env.api(ALICE).plan_approve(plan.id, env.op("plan.approve"))
    assert env.plane.repo.trials(campaign="camp") == []

    # a plan recorded before task_versions existed: the versions its trials were planned on count
    row = env.plane.db.query_one("SELECT data FROM plans WHERE id = ?", [plan.id])
    old = json.loads(row["data"])
    old.pop("task_versions")
    with env.plane.db.tx() as conn:
        conn.execute("UPDATE plans SET data = ? WHERE id = ?", (json.dumps(old), plan.id))
    with pytest.raises(Conflict) as err:
        env.api(ALICE_AGENT).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=plan.id)
    assert err.value.details["reason"] == "plan_stale"

    fresh = env.api(ALICE_AGENT).campaign_apply(spec(k=1), env.op("campaign.plan"), dry_run=True).result
    env.api(ALICE_AGENT).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=fresh.id)
    trials = env.plane.repo.trials(campaign="camp")
    assert {t.spec.task: t.spec.task_version for t in trials}["t1"] == env.tasks.version("t1").id


def test_a_dry_run_replayed_after_a_task_edit_is_stale(env: Env) -> None:
    env.task("t1")
    s = spec(k=1)
    op_id = "campaign.plan:same-window"
    dry = env.api(ALICE_AGENT).campaign_apply(s, op_id, dry_run=True)
    assert env.api(ALICE_AGENT).campaign_apply(s, op_id, dry_run=True).replayed  # nothing moved: replay
    env.task("t1", **{"solution/solve.sh": "echo bye > hello.txt\n"})
    with pytest.raises(OpIdReused) as err:
        env.api(ALICE_AGENT).campaign_apply(s, op_id, dry_run=True)
    assert "'t1' moved" in err.value.details["stale"]
    again = env.api(ALICE_AGENT).campaign_apply(s, op_id + ":2", dry_run=True).result
    assert again.id != dry.result.id and again.create[0].task_version == env.tasks.version("t1").id


def test_a_dry_run_replayed_after_a_new_matching_task_is_stale(env: Env) -> None:
    """A stored plan is stale once its spec selects other tasks: a new task that matches the selector
    (imported or relabelled after the dry run), or one that no longer matches."""
    env.task("two-a")
    env.control()
    s = spec(k=1)
    op_id = "campaign.plan:same-window"
    first = env.api(ALICE_AGENT).campaign_apply(s, op_id, dry_run=True).result
    assert {p.task for p in first.create} == {"two-a"}
    env.task("two-b")  # a new task the selector (suite=toy) matches
    with pytest.raises(OpIdReused) as err:
        env.api(ALICE_AGENT).campaign_apply(s, op_id, dry_run=True)
    assert "the tasks the spec selects changed" in err.value.details["stale"]
    assert "new: two-b" in err.value.details["stale"]
    with pytest.raises(Conflict) as err:  # nor is it applied or approved by plan_id
        env.api(ALICE_AGENT).campaign_apply(None, env.op(), dry_run=False, plan_id=first.id)
    assert err.value.details["reason"] == "plan_stale" and "new: two-b" in err.value.message
    with pytest.raises(Conflict):
        env.api(ALICE).plan_approve(first.id, env.op())
    second = env.api(ALICE_AGENT).campaign_apply(s, op_id + ":2", dry_run=True).result
    assert {p.task for p in second.create} == {"two-a", "two-b"}
    env.tasks.set_labels("two-a", {"suite": "other"})  # relabelled: it no longer matches
    with pytest.raises(OpIdReused) as err:
        env.api(ALICE_AGENT).campaign_apply(s, op_id + ":2", dry_run=True)
    assert "gone: two-a" in err.value.details["stale"]
    # a plan that selected nothing goes stale once a task matches
    empty = spec("empty", k=1, tasks={"labels": {"suite": "later"}})
    nothing = env.api(ALICE_AGENT).campaign_apply(empty, "campaign.plan:empty", dry_run=True).result
    assert nothing.create == [] and nothing.task_versions == {}
    env.task("late")
    env.tasks.set_labels("late", {"suite": "later"})
    with pytest.raises(OpIdReused) as err:
        env.api(ALICE_AGENT).campaign_apply(empty, "campaign.plan:empty", dry_run=True)
    assert "new: late" in err.value.details["stale"]


def test_plan_approve_refuses_controller_class_plans(env: Env) -> None:
    """Approving a plan that no approval policy binds is refused (nothing to approve); a plan that is
    controller-class for its creator but has approval policies is approved for the appliers they
    make it owner-class for (the approve result says so); the class that counted for the applier is
    recorded in campaign.applied."""
    env.task("t1")
    plain = env.api(ALICE).campaign_apply(spec("plain", k=1), env.op()).result
    assert plain.approval is ApprovalClass.CONTROLLER
    with pytest.raises(InvalidRequest) as err:
        env.api(CAROL).plan_approve(plain.id, env.op())
    assert (
        "nothing to approve" in err.value.message and "applies without approval" in err.value.details["fix"]
    )
    assert f"nacra campaign apply <spec> --apply --plan {plain.id}" in err.value.details["fix"]  # C25
    assert env.events(["plan.approved"]) == []
    # the human's plan is controller-class for them and owner-class for their agent sessions
    env.policy("agents_need_owner", "approval", '"owner" if principal.is_agent else "controller"')
    s = spec("agents", k=1, policies={"approval": ["agents_need_owner"]})
    human = env.api(ALICE).campaign_apply(s, env.op()).result
    assert human.approval is ApprovalClass.CONTROLLER
    approved = env.api(CAROL).plan_approve(human.id, env.op())
    assert any(
        "controller-class for its creator alice" in w and "agents_need_owner" in w for w in approved.warnings
    )
    (event,) = env.plane.events.read(0, ["plan.approved"])
    assert event.data["approval"] == "controller"
    env.control("agents")
    applied = env.api(ALICE_AGENT).campaign_apply(None, env.op(), dry_run=False, plan_id=human.id)
    assert any("owner-class for alice/claude-code:ses_" in w for w in applied.warnings)
    (event,) = env.plane.events.read(0, ["campaign.applied"])
    assert event.data["approval_for_applier"] == "owner"
    # an owner-class plan of an agent is approved as before
    agent_plan = env.api(ALICE_AGENT).campaign_apply(
        spec("agents2", k=1, policies=s.policies.model_dump()), env.op()
    )
    assert agent_plan.result.approval is ApprovalClass.OWNER
    assert env.api(CAROL).plan_approve(agent_plan.result.id, env.op()).warnings == []


@pytest.mark.parametrize(
    ("creator", "applier", "source"),
    [
        # keyed on the harness: owner-class only for the applying agent's harness
        (
            ALICE,
            ALICE_AGENT,
            '"owner" if principal.is_agent and principal.harness == "claude-code" else "controller"',
        ),
        # an agent's plan applied by another agent session of the same user (another harness)
        (ALICE_AGENT_2, ALICE_AGENT, '"owner" if principal.harness == "claude-code" else "controller"'),
        # keyed on the role: owner-class for an owner-role agent sub-token
        (
            ALICE,
            ALICE_AGENT.model_copy(update={"role": Role.OWNER}),
            '"owner" if principal.is_agent and principal.role == "owner" else "controller"',
        ),
    ],
)
def test_an_approval_for_the_applier_alone_does_not_deadlock(
    env: Env, creator: Principal, applier: Principal, source: str
) -> None:
    """An approval policy can make a stored plan owner-class for its applier only (a harness, a role):
    the applier is told an owner must approve it, and the owner's plan_approve then approves it
    (it does not answer 'nothing to approve'), so the applier can apply it."""
    env.task("t1")
    env.policy("applier_needs_owner", "approval", source)
    s = spec("camp", k=1, policies={"approval": ["applier_needs_owner"]})
    plan = env.api(creator).campaign_apply(s, env.op()).result
    assert plan.approval is ApprovalClass.CONTROLLER  # for its creator
    env.control("camp", applier)
    with pytest.raises(PolicyDenied) as err:
        env.api(applier).campaign_apply(None, env.op(), dry_run=False, plan_id=plan.id)
    assert err.value.rule == "core.plan.approval" and "nacra approve" in err.value.fix
    approved = env.api(CAROL).plan_approve(plan.id, env.op())
    assert approved.result.approved_by is not None and approved.result.approved_by.user == "carol"
    applied = env.api(applier).campaign_apply(None, env.op(), dry_run=False, plan_id=plan.id)
    assert applied.result.applied
    (event,) = env.plane.events.read(0, ["campaign.applied"])
    assert event.data["approval_for_applier"] == "owner"
