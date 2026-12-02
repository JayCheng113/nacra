"""Regression tests for the second dogfooding round of the control plane: who writes a required
policy, who changes a campaign's members, journal membership, host liveness and avoid windows,
revocation, list paging, store issues, explain and recorded outcome warnings."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB, Env, host_facts, make_env, spec

from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig, PolicyConfig
from nacra.core.errors import PolicyDenied
from nacra.core.models import (
    ApprovalClass,
    PolicyBindings,
    PolicyHook,
    Principal,
    Role,
    TaskSelector,
    TrialState,
)

CAROL_AGENT = Principal(
    user="carol", role=Role.OWNER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0G", harness="gemini-cli"
)


# ================================================================ policies.required: human owners only


@pytest.fixture
def required_env(config: NacraConfig, clock: FakeClock) -> Iterator[Env]:
    required = PolicyBindings(approval=["guard"], placement=["req_place"])
    environment = make_env(config.model_copy(update={"policies": PolicyConfig(required=required)}), clock)
    environment.plane.bootstrap("alice")
    environment.api(ALICE).user_create("bob", [Role.CONTROLLER], environment.op("user.create"))
    yield environment
    environment.plane.close()


def test_only_a_human_owner_defines_a_required_policy(required_env: Env) -> None:
    env = required_env
    # a human controller can neither define the global guard nor a required name under another hook
    for name, hook, source in (
        ("guard", PolicyHook.APPROVAL, '"auto"'),
        ("req_place", PolicyHook.PLACEMENT, "True"),
        ("req_place", PolicyHook.QUALIFY, "True"),
    ):
        with pytest.raises(PolicyDenied) as err:
            env.api(BOB).policy_put(name, hook, source, env.op())
        assert err.value.rule == "core.policy.required"
        assert "human owner" in err.value.fix and f"policies/{name}.cel" in err.value.fix
    assert env.plane.repo.policy("guard") is None and env.plane.repo.policy("req_place") is None
    # agents are refused as before
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).policy_put("req_place", PolicyHook.PLACEMENT, "True", env.op())
    assert err.value.rule == "core.principal.human_only"
    # a human owner defines them; a human controller cannot replace them either
    assert env.api(ALICE).policy_put("guard", PolicyHook.APPROVAL, '"owner"', env.op()).result.version == 1
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB).policy_put("guard", PolicyHook.APPROVAL, '"auto"', env.op(), if_version=1)
    assert err.value.rule == "core.policy.required"
    # names that are not required stay open to the roles that write them
    assert env.api(BOB).policy_put("bobs", PolicyHook.PLACEMENT, "True", env.op()).result.version == 1


# ================================================================ campaign members: humans only


def test_an_agent_cannot_change_campaign_members(env: Env) -> None:
    env.task("t1")
    env.apply(spec("m2", k=1), principal=ALICE)
    env.clock.advance(seconds=400)  # the human's controller lease lapses
    env.control("m2", ALICE_AGENT)
    widened = spec("m2", k=1, members=["carol"])
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(widened, env.op(), dry_run=False)
    assert err.value.rule == "core.principal.human_only" and "members" in err.value.message
    assert env.plane.repo.campaign("m2").spec.members == []
    # a dry run of the change is fine, and so is a re-apply that keeps the members
    assert env.api(ALICE_AGENT).campaign_apply(widened, env.op()).result.applied is False
    assert env.api(ALICE_AGENT).campaign_apply(spec("m2", k=2), env.op(), dry_run=False).result.applied
    # a new campaign's members count as a change from none
    env.control("m3", ALICE_AGENT)
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(spec("m3", k=1, members=["bob"]), env.op(), dry_run=False)
    assert err.value.rule == "core.principal.human_only"
    assert env.plane.repo.campaign("m3") is None
    # the creator's human changes them
    env.clock.advance(seconds=400)
    env.apply(widened, principal=ALICE)
    assert env.plane.repo.campaign("m2").spec.members == ["carol"]


def test_a_member_still_cannot_change_members_and_a_non_member_is_told_whose_campaign_it_is(env: Env) -> None:
    env.task("t1")
    env.apply(spec("m4", k=1, members=["carol"]), principal=ALICE)
    env.clock.advance(seconds=400)
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB).campaign_apply(spec("m4", k=1, members=["bob"]), env.op(), dry_run=False)
    assert err.value.rule == "core.campaign.owner" and "alice" in err.value.fix


def test_unknown_member_ids_are_warned(env: Env) -> None:
    env.task("t1")
    plan = env.api(ALICE).campaign_apply(spec("m5", k=1, members=["carol", "Carol", "nosuchuser"]), env.op())
    warned = [w for w in plan.result.warnings if w.startswith("member ")]
    assert len(warned) == 2
    assert any("'Carol'" in w for w in warned) and any("'nosuchuser'" in w for w in warned)
    assert not any("'carol'" in w for w in warned)


def test_approval_policies_see_member_changes(env: Env) -> None:
    env.task("t1")
    env.policy(
        "members_need_owner",
        "approval",
        '"owner" if plan.members_added or plan.members_removed else "controller"',
    )
    env.policy("sees_members", "approval", '"controller" if campaign.members == ["carol"] else "auto"')
    bound = {"approval": ["members_need_owner"]}
    env.apply(spec("m6", k=1, policies=bound), principal=ALICE)
    widened = env.api(ALICE).campaign_apply(spec("m6", k=1, members=["carol"], policies=bound), env.op())
    assert widened.result.approval is ApprovalClass.OWNER
    assert widened.result.approval_policies == ["members_need_owner"]
    same = env.api(ALICE).campaign_apply(spec("m6", k=1, policies=bound), env.op())
    assert same.result.approval is ApprovalClass.CONTROLLER
    seen = env.api(ALICE).campaign_apply(
        spec("m7", k=1, members=["carol"], policies={"approval": ["sees_members"]}), env.op()
    )
    assert seen.result.approval is ApprovalClass.CONTROLLER


# ================================================================ campaign journals need membership


def test_a_non_member_cannot_write_a_campaign_checkpoint(env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=1))
    for kind in ("checkpoint", "note"):
        with pytest.raises(PolicyDenied) as err:
            env.api(CAROL_AGENT).journal_append("cancel everything", env.op(), campaign="camp", kind=kind)
        assert err.value.rule == "core.campaign.owner"
    brief = env.api(ALICE_AGENT).brief(scope="campaign:camp", budget_tokens=20000)
    assert brief.last_checkpoint is None
    # the creator's sessions, members and human owners write it; notes without a campaign stay open
    env.api(ALICE_AGENT).journal_append("k=1 done", env.op(), campaign="camp", kind="checkpoint")
    env.api(ALICE).journal_append("looked at it", env.op(), campaign="camp")
    env.api(CAROL_AGENT).journal_append("my own note", env.op())
    env.api(BOB).journal_append("not applied yet", env.op(), campaign="bobs-new")
    brief = env.api(ALICE_AGENT).brief(scope="campaign:camp", budget_tokens=20000)
    assert brief.last_checkpoint is not None and brief.last_checkpoint.author.user == "alice"


# ================================================================ selectors that select nothing


def test_a_label_selector_matching_nothing_warns(env: Env) -> None:
    env.task("t1")
    nothing = spec("sel", k=1).model_copy(update={"tasks": TaskSelector(labels={"suite": "nope"})})
    plan = env.api(ALICE).campaign_apply(nothing, env.op()).result
    assert plan.create == []
    assert any("no task has labels {suite=nope}" in w for w in plan.warnings), plan.warnings
    # an expression that drops every selected task says so too
    dropped = spec("sel", k=1).model_copy(
        update={"tasks": TaskSelector(labels={"suite": "toy"}, expr="task.name == 'other'")}
    )
    plan = env.api(ALICE).campaign_apply(dropped, env.op()).result
    assert plan.create == [] and any("tasks.expr kept no task (of 1" in w for w in plan.warnings)
    # a selector that keeps tasks warns about neither
    plan = env.api(ALICE).campaign_apply(spec("sel", k=1), env.op()).result
    assert len(plan.create) == 1
    assert not [w for w in plan.warnings if "no task has labels" in w or "kept no task" in w]


# ================================================================ revoking a worker token


def test_revoking_a_worker_token_keeps_the_attempt_budget(env: Env) -> None:
    env.task("t1")
    bootstrap = next(t for t in env.plane.repo.tokens("alice") if t.role is Role.OWNER and t.parent is None)
    owner = env.api(ALICE.model_copy(update={"token_id": bootstrap.id}))
    issued = owner.token_create(Role.WORKER, env.op()).result
    worker = env.plane.authenticate(issued.token)
    host = env.api(worker).register_host(host_facts("w-host"), env.op()).result.id
    env.apply(spec(k=1, max_attempts=1))
    leased = env.api(worker).lease_trial(host, timeout_s=0)
    assert leased is not None
    env.api(ALICE).token_revoke(issued.info.id, env.op())
    trial = env.plane.repo.require_trial(leased.trial.id)
    assert trial.state is TrialState.QUEUED  # requeued, not failed: max_attempts is 1
    assert trial.history[-1].reason == "token_revoked"
    assert trial.attempt == 2 and trial.attempts_left == 0  # the revoked attempt did not count
    assert host in trial.avoid and trial.not_before is not None  # like other host-local releases
