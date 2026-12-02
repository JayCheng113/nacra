"""Regression tests for round 4 of the control plane's authorization and plan handling: params and
budget of guarded campaigns (C02), replayed policy and account puts (C01), the approval basis of
stored plans (C04), forbidden fixes (C05), ignored policy files (C11), overturned verdicts (C15),
agent dry runs of specs only a human applies (C37), op_id reuse across sessions (C21), controller
lease messages (C27, C28) and decision scopes and links (C43)."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, ALICE_AGENT_2, Env, spec

from nacra.control.auth import check_role
from nacra.core.errors import (
    CampaignControlled,
    Conflict,
    Forbidden,
    InvalidRequest,
    LeaseLost,
    OpIdReused,
    PolicyDenied,
)
from nacra.core.models import (
    Account,
    ApprovalClass,
    CredentialRef,
    CredentialSource,
    PolicyHook,
    Principal,
    ProviderKind,
    Role,
    Verdict,
    VerdictRecord,
)

# ============================================================ C02 params/budget of guarded campaigns


def test_an_agent_may_not_change_params_or_budget_of_a_guarded_campaign(env: Env) -> None:
    """R4-1: an approval policy that reads its threshold from params is loosened by raising the
    threshold; with a binding under a human-only hook, any params or budget change by an agent
    session is human-only (tightening too), while its own user may still make it."""
    env.task("t1")
    env.policy("big_plans", "approval", "'owner' if plan.create > params.owner_above else 'controller'")
    human = spec("camp", k=1, policies={"approval": ["big_plans"]}, params={"owner_above": 2})
    env.apply_as_human(human)
    agent = env.api(ALICE_AGENT)
    loosened = spec("camp", k=6, policies={"approval": ["big_plans"]}, params={"owner_above": 100000})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(loosened, env.op(), dry_run=False)
    assert info.value.rule == "core.principal.human_only"
    assert info.value.details["params_changed"] == ["owner_above"]
    assert "params owner_above" in info.value.message and "nacra --json campaign get camp" in info.value.fix
    tightened = spec("camp", k=1, policies={"approval": ["big_plans"]}, params={"owner_above": 1})
    with pytest.raises(PolicyDenied):
        agent.campaign_apply(tightened, env.op(), dry_run=False)
    budget = spec("camp", k=1, policies={"approval": ["big_plans"]}, params={"owner_above": 2})
    budget = budget.model_copy(update={"budget": budget.budget.model_copy(update={"max_trials": 500})})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(budget, env.op(), dry_run=False)
    assert (
        info.value.details["budget_changed"] == ["max_trials"] and "params_changed" not in info.value.details
    )
    same = spec("camp", k=2, policies={"approval": ["big_plans"]}, params={"owner_above": 2})
    assert agent.campaign_apply(same, env.op(), dry_run=False).result.applied  # other fields stay open
    held = env.plane.repo.campaign("camp")
    assert held is not None and held.spec.params == {"owner_above": 2}
    lease = agent.controller_acquire("camp", env.op()).result
    agent.controller_release("camp", lease.id, env.op())
    env.apply_as_human(loosened)  # the human applies the change itself
    applied = env.plane.repo.campaign("camp")
    assert applied is not None and applied.spec.params == {"owner_above": 100000}


def test_params_stay_open_to_agents_without_a_guarded_binding(env: Env) -> None:
    """Only a campaign that binds a policy under control.human_only_policy_hooks guards its params;
    a new campaign has nothing to loosen yet."""
    env.task("t1")
    env.policy("pick", "placement", "True")
    first = spec("open", k=1, policies={"placement": ["pick"]}, params={"x": 1})
    env.apply(first)  # an agent session creates it
    agent = env.api(ALICE_AGENT)
    changed = spec("open", k=1, policies={"placement": ["pick"]}, params={"x": 2})
    assert agent.campaign_apply(changed, env.op(), dry_run=False).result.applied


def test_a_required_guarded_binding_guards_params_too(env: Env) -> None:
    """policies.required binds its approval policies to every campaign, so they guard params."""
    env.task("t1")
    env.policy("big_plans", "approval", "'owner' if plan.create > params.owner_above else 'controller'")
    env.plane.config.policies.required.approval.append("big_plans")
    env.apply_as_human(spec("req", k=1, params={"owner_above": 5}))
    with pytest.raises(PolicyDenied) as info:
        env.api(ALICE_AGENT).campaign_apply(
            spec("req", k=1, params={"owner_above": 50}), env.op(), dry_run=False
        )
    assert info.value.details["params_changed"] == ["owner_above"]


def test_the_guarded_budget_refusal_names_the_policy_and_where_it_is_bound(env: Env) -> None:
    """Round 9, C20: an agent's budget change on a campaign guarded only by policies.required was
    refused naming only control.human_only_policy_hooks; the refusal and the dry run's warning now
    name each guarding policy with its source."""
    env.task("t1")
    env.policy("big_plans", "approval", "'owner' if plan.create > params.owner_above else 'controller'")
    env.policy("audited", "verdict", "true")
    env.plane.config.policies.required.approval.append("big_plans")
    env.apply_as_human(spec("req", k=1, params={"owner_above": 5}, policies={"verdict": ["audited"]}))
    agent = env.api(ALICE_AGENT)
    changed = spec("req", k=1, params={"owner_above": 5}, policies={"verdict": ["audited"]})
    changed = changed.model_copy(update={"budget": changed.budget.model_copy(update={"max_trials": 9})})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(changed, env.op(), dry_run=False)
    assert "approval big_plans (policies.required)" in info.value.message
    assert "verdict audited (applied spec, new spec)" in info.value.message
    assert info.value.details["guarded_by"] == [
        "approval big_plans (policies.required)",
        "verdict audited (applied spec, new spec)",
    ]
    plan = agent.campaign_apply(changed, env.op(), dry_run=True).result
    assert any("approval big_plans (policies.required)" in w for w in plan.human_only)


def test_approval_policies_see_params_before_and_the_changed_keys(env: Env) -> None:
    """plan.params_before / params_changed / budget_before / budget_changed let a user write a finer
    approval policy than the built-in rule (here: only a change of owner_above needs an owner)."""
    env.task("t1")
    env.policy(
        "threshold_guard",
        "approval",
        "'owner' if 'owner_above' in plan.params_before and 'owner_above' in plan.params_changed "
        "else 'controller'",
    )
    env.apply_as_human(
        spec("fine", k=1, policies={"approval": ["threshold_guard"]}, params={"owner_above": 2})
    )
    human = env.api(ALICE)
    same = spec("fine", k=1, policies={"approval": ["threshold_guard"]}, params={"owner_above": 2, "y": 1})
    assert human.campaign_apply(same, env.op(), dry_run=True).result.approval is ApprovalClass.CONTROLLER
    moved = spec("fine", k=1, policies={"approval": ["threshold_guard"]}, params={"owner_above": 3})
    assert human.campaign_apply(moved, env.op(), dry_run=True).result.approval is ApprovalClass.OWNER
    gone = spec("fine", k=1, policies={"approval": ["threshold_guard"]})
    assert human.campaign_apply(gone, env.op(), dry_run=True).result.approval is ApprovalClass.OWNER


# ================================================================ C01 replayed policy/account puts


def test_policy_put_revert_after_a_newer_version_is_not_replayed(env: Env) -> None:
    """R4-NC-1: re-putting the first content under the op_id of the first put (the CLI derives it
    from the content) no longer replays 'version 1' while version 2 is in force: the recorded result
    is stale, and a put under a fresh op_id meets the if_version conflict."""
    svc = env.api(ALICE)
    svc.policy_put("gate", PolicyHook.PLACEMENT, "True", "policy.put:A")
    assert svc.policy_put("gate", PolicyHook.PLACEMENT, "True", "policy.put:A").replayed  # still holds
    svc.policy_put("gate", PolicyHook.PLACEMENT, "False", "policy.put:B", if_version=1)
    with pytest.raises(OpIdReused) as info:
        svc.policy_put("gate", PolicyHook.PLACEMENT, "True", "policy.put:A")
    assert info.value.details["stale"] == "policy 'gate' changed since this put (now version 2)"
    with pytest.raises(Conflict) as conflict:
        svc.policy_put("gate", PolicyHook.PLACEMENT, "True", "policy.put:A2")
    assert "--if-version 2" in conflict.value.message
    current, _ = env.plane.repo.policy("gate") or (None, None)
    assert current is not None and current.version == 2


def test_account_put_revert_is_not_replayed(env: Env) -> None:
    svc = env.api(ALICE)

    def acct(var: str) -> Account:
        ref = CredentialRef(source=CredentialSource.ENV, locator=var, inject_env="PROVIDER_KEY")
        return Account(name="rv", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref)

    svc.account_put(acct("LAB_RV_A"), "account.put:A")
    assert svc.account_put(acct("LAB_RV_A"), "account.put:A").replayed
    svc.account_put(acct("LAB_RV_B"), "account.put:B", if_version=1)
    with pytest.raises(OpIdReused) as info:
        svc.account_put(acct("LAB_RV_A"), "account.put:A")
    assert info.value.details["stale"] == "account 'rv' changed since this put (now version 2)"
    account = env.plane.repo.account("rv")
    assert account is not None and account.credential is not None and account.credential.locator == "LAB_RV_B"


# ======================================================================= C04 plan approval basis


def test_a_dry_run_replay_is_stale_after_a_bound_approval_policy_changed(env: Env) -> None:
    """R4-NC-2: a stored dry run records what its approval class was judged on; once a bound
    approval policy changes, replaying the dry run is stale (the CLI plans afresh) and approving or
    applying the plan by id is plan_stale, so a relaxed policy no longer keeps the owner class."""
    env.task("t1")
    env.policy("gate", "approval", "'owner'")
    s = spec("camp", k=1, policies={"approval": ["gate"]})
    svc = env.api(ALICE)
    first = svc.campaign_apply(s, "campaign.plan:window-1", dry_run=True).result
    assert first.approval is ApprovalClass.OWNER and set(first.approval_basis) == {
        "campaign",
        "approval:gate",
    }
    assert svc.campaign_apply(s, "campaign.plan:window-1", dry_run=True).replayed  # nothing changed yet
    svc.policy_put("gate", PolicyHook.APPROVAL, "'controller'", env.op(), if_version=1)
    with pytest.raises(OpIdReused) as info:
        svc.campaign_apply(s, "campaign.plan:window-1", dry_run=True)
    assert info.value.details["stale"] == "approval policy 'gate' changed since the plan was made"
    with pytest.raises(Conflict) as approve:
        svc.plan_approve(first.id, env.op())
    assert approve.value.details["reason"] == "plan_stale"
    env.control("camp", ALICE)
    with pytest.raises(Conflict) as apply:
        svc.campaign_apply(s, env.op(), dry_run=False, plan_id=first.id)
    assert apply.value.details["reason"] == "plan_stale" and "approval policy 'gate'" in apply.value.message
    fresh = svc.campaign_apply(s, "campaign.plan:window-2", dry_run=True).result
    assert fresh.approval is ApprovalClass.CONTROLLER
    assert svc.campaign_apply(s, env.op(), dry_run=False, plan_id=fresh.id).result.applied


def test_a_tightened_approval_policy_makes_the_stored_plan_stale(env: Env) -> None:
    """The other way round: a plan made while the policy said controller is not applied under the
    stored class (the apply would have to re-plan anyway); the replayed dry run is stale."""
    env.task("t1")
    env.policy("gate", "approval", "'controller'")
    s = spec("camp", k=1, policies={"approval": ["gate"]})
    svc = env.api(ALICE)
    plan = svc.campaign_apply(s, "campaign.plan:w", dry_run=True).result
    svc.policy_put("gate", PolicyHook.APPROVAL, "'owner'", env.op(), if_version=1)
    with pytest.raises(OpIdReused):
        svc.campaign_apply(s, "campaign.plan:w", dry_run=True)
    env.control("camp", ALICE)
    with pytest.raises(Conflict):
        svc.campaign_apply(s, env.op(), dry_run=False, plan_id=plan.id)


def test_a_required_policy_standing_change_makes_the_stored_plan_stale(env: Env) -> None:
    """A required policy an agent session wrote last fails closed; once a human owner puts it again
    the plans made while it failed closed are stale, so their owner class does not linger."""
    env.task("t1")
    env.api(ALICE_AGENT).policy_put("lab_place", PolicyHook.PLACEMENT, "True", env.op())
    env.plane.config.policies.required.placement.append("lab_place")
    s = spec("camp", k=1)
    svc = env.api(ALICE)
    plan = svc.campaign_apply(s, "campaign.plan:w", dry_run=True).result
    assert plan.approval is ApprovalClass.OWNER and "required:placement:lab_place" in plan.approval_basis
    svc.policy_put("lab_place", PolicyHook.PLACEMENT, "True", env.op(), if_version=1)
    with pytest.raises(OpIdReused) as info:
        svc.campaign_apply(s, "campaign.plan:w", dry_run=True)
    assert "required placement policy 'lab_place' counts again" in info.value.details["stale"]
    assert svc.campaign_apply(s, "campaign.plan:w2", dry_run=True).result.approval is ApprovalClass.CONTROLLER


def test_a_plan_made_before_the_campaign_was_applied_again_is_stale(env: Env) -> None:
    """Approval policies see the applied campaign (members, bindings, params, budget before), so a
    plan made before another spec of the campaign was applied is judged again."""
    env.task("t1")
    svc = env.api(ALICE)
    one, two = spec("camp", k=1), spec("camp", k=2)
    old = svc.campaign_apply(one, env.op(), dry_run=True).result
    env.apply_as_human(two)
    env.api(ALICE_AGENT).controller_release(
        "camp", env.api(ALICE_AGENT).controller_acquire("camp", env.op()).result.id, env.op()
    )
    env.control("camp", ALICE)
    with pytest.raises(Conflict) as info:
        svc.campaign_apply(one, env.op(), dry_run=False, plan_id=old.id)
    assert "campaign 'camp' was applied since the plan was made" in info.value.message


# ============================================================================ C05 forbidden fixes


def test_forbidden_fix_for_human_only_routes_never_suggests_an_agent_token(env: Env) -> None:
    """R4-NC-3: an agent session on a human-only route hears that no agent may (whatever its
    role), a human with the wrong token is told to use one of their own tokens with the role, and
    only an agent session on a route agents may call is told to ask for a sub-token."""
    agent = Principal(user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    with pytest.raises(PolicyDenied) as denied:
        env.api(agent).plan_approve("pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", env.op())
    assert denied.value.rule == "core.principal.human_only"
    assert "`nacra approve`" in denied.value.fix and "sub-token" not in denied.value.fix.replace(
        "a sub-token with another role does not help", ""
    )
    with pytest.raises(Forbidden) as info:
        check_role(agent, "plan_approve")  # the role gate alone, as other surfaces may call it
    assert "agent sub-token with" not in info.value.details["fix"] and "no agent" in info.value.details["fix"]
    bob = Principal(user="bob", role=Role.BUILDER)  # a human holding the wrong token
    with pytest.raises(Forbidden) as info:
        env.api(bob).plan_approve("pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", env.op())
    fix = info.value.details["fix"]
    assert "your own tokens" in fix and "nacra token list" in fix and "mints an agent sub-token" not in fix
    with pytest.raises(Forbidden) as info:
        env.api(bob).policy_put("p", PolicyHook.PLACEMENT, "True", env.op())
    assert "your own tokens" in info.value.details["fix"]
    viewer_agent = Principal(user="vic", role=Role.VIEWER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D")
    with pytest.raises(Forbidden) as info:
        env.api(viewer_agent).journal_append("x", env.op())
    assert "agent sub-token" in info.value.details["fix"]  # an agent-capable route


# ========================================================================= C11 ignored policy files


def test_policy_sync_reports_the_files_it_ignores(env: Env) -> None:
    """R4-2 / R4-NC-5: a changed policies/<name>.cel whose policy was last set through the API is
    not applied implicitly; sync reports it in ignored (brief shows it while it lasts), and an
    explicit adopt by a human owner records the file over the API version."""
    env.policy("guard", "placement", "True")
    path = env.plane.config.policies_dir / "guard.cel"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// hook: placement\nFalse\n")
    svc = env.api(ALICE)
    result = svc.policy_sync()
    assert result.recorded == [] and result.errors == {}
    assert "last set through the API (version 1, by alice)" in result.ignored["guard.cel"]
    assert "nacra policy sync --adopt guard" in result.ignored["guard.cel"]
    current, origin = env.plane.repo.policy("guard") or (None, None)
    assert current is not None and current.source == "True" and origin == "api"
    items = [i for i in svc.brief().attention if i.subject == "policies/guard.cel"]
    assert items and items[0].summary.startswith("not applied: policy 'guard'")
    with pytest.raises(InvalidRequest) as info:
        svc.policy_sync(adopt=["missing"])
    assert info.value.details["field"] == "adopt"
    adopted = svc.policy_sync(adopt=["guard"])
    assert adopted.recorded == ["guard"] and adopted.ignored == {}
    current, origin = env.plane.repo.policy("guard") or (None, None)
    assert current is not None and current.source == "False" and current.version == 2 and origin == "file"
    assert not [i for i in svc.brief().attention if i.subject == "policies/guard.cel"]


def test_brief_drops_an_ignored_policy_file_once_the_owner_acts(env: Env) -> None:
    """R4 review: the ignored-file item was recomputed only by `policy sync`, so after the owner
    followed its remedy (put the file's content through the API, or removed the file) every brief
    kept a stale "not applied" error until the next sync or restart. Brief now judges the entry
    again when the file or its policy changed."""
    env.policy("guard", "placement", "True")
    path = env.plane.config.policies_dir / "guard.cel"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// hook: placement\nFalse\n")
    svc = env.api(ALICE)
    assert "guard.cel" in svc.policy_sync().ignored

    def item() -> list[str]:
        return [i.summary for i in svc.brief().attention if i.subject == "policies/guard.cel"]

    (summary,) = item()
    assert "version 1" in summary

    def put(source: str, version: int) -> None:
        svc.policy_put("guard", PolicyHook.PLACEMENT, source, env.op(), if_version=version)

    put("True and True", 1)  # another API edit: still not applied
    (summary,) = item()
    assert "version 2" in summary  # judged again, not the stale version
    put("False", 2)  # the file's content, put through the API
    assert item() == []
    path.write_text("// hook: placement\nTrue or False\n")
    assert "guard.cel" in svc.policy_sync().ignored and item()
    path.unlink()  # the owner removes the file instead
    env.host("host-z")  # a commit: the cached brief is built again
    assert item() == []


def test_required_policy_remedies_name_policy_show(env: Env) -> None:
    """The required-policy remedy for an API-written policy says how to get its file back
    (`nacra policy show`), and the refusal of a non-owner no longer points at a file sync ignores."""
    env.api(ALICE_AGENT).policy_put("lab_place", PolicyHook.PLACEMENT, "True", env.op())
    env.plane.config.policies.required.placement.append("lab_place")
    problems = env.plane.repo.required_problems(env.plane.config.policies.required)
    assert "`nacra policy show lab_place > lab_place.cel`" in problems[0].remedy
    with pytest.raises(PolicyDenied) as info:
        env.api(Principal(user="bob", role=Role.CONTROLLER)).policy_put(
            "lab_place", PolicyHook.PLACEMENT, "False", env.op(), if_version=1
        )
    assert info.value.rule == "core.policy.required"
    assert "nacra policy show lab_place" in info.value.fix and "--if-version 1" in info.value.fix


# ================================================================== C15 overturned GENUINE verdicts


def test_an_overturned_genuine_verdict_is_flagged_warned_and_cataloged(env: Env) -> None:
    """R4-MCP-1: a ratified GENUINE_FAIL of a passed=true, reward=1.0 trial keeps the raw reward
    (safe default) but is flagged contradicts_outcome on the record and its catalog row, and both
    the proposal and the ratification warn."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial = env.commit(assignment, passed=True, reward=1.0)
    proposed = env.api(ALICE_AGENT).verdict_propose(
        trial.id,
        Verdict.GENUINE_FAIL,
        env.op(),
        reason="the tests were skipped",
        supersedes=Verdict.GENUINE_PASS,
    )
    assert proposed.result.contradicts_outcome and proposed.result.reward == 1.0
    assert any("passed=true" in w and "contradicts_outcome" in w for w in proposed.warnings)
    ratified = env.api(ALICE).verdict_ratify(trial.id, Verdict.GENUINE_FAIL, env.op())
    assert ratified.result.contradicts_outcome and ratified.result.ratified
    assert any("keeps the adapter's reward 1.0" in w for w in ratified.warnings)
    assert env.plane.repo.require_trial(trial.id).verdict is Verdict.GENUINE_FAIL
    rows = [r for r in env.catalog.verdicts if r.trial == trial.id and r.verdict is Verdict.GENUINE_FAIL]
    assert rows and all(r.contradicts_outcome for r in rows)
    # R4 review: the trial (its catalog row and MCP's compact row) carries the flag too, since the
    # docs send consumers of audited rewards to `trials`
    from nacra.mcp.views import TrialRow
    from nacra.store.catalog import _trial_row

    current = env.plane.repo.require_trial(trial.id)
    assert current.contradicts_outcome and current.reward == 1.0
    assert _trial_row(current)["contradicts_outcome"] is True
    assert TrialRow.of(current).model_dump()["contradicts_outcome"] is True
    assert (
        "contradicts_outcome"
        not in TrialRow.of(
            env.plane.repo.trials()[0].model_copy(update={"verdict": Verdict.GENUINE_PASS})
        ).model_dump()
    )  # absent when false


def test_the_catalog_verdict_row_carries_the_flag() -> None:
    from datetime import UTC, datetime

    from nacra.core.ids import digest_json
    from nacra.store.catalog import TABLES, _verdict_row

    record = VerdictRecord(
        trial="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        verdict=Verdict.GENUINE_FAIL,
        reward=1.0,
        proposed_by=ALICE,
        contradicts_outcome=True,
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert "contradicts_outcome" in TABLES["verdicts"].column_names
    assert _verdict_row(record)["contradicts_outcome"] is True
    plain = record.model_copy(update={"contradicts_outcome": False})
    unflagged = {k: v for k, v in plain.model_dump(mode="json").items() if k != "contradicts_outcome"}
    assert _verdict_row(plain)["_record"] == digest_json(unflagged)  # keys of older rows hold


# ======================================================= C37 agent dry runs of human-only changes


def test_an_agent_dry_run_of_a_loosening_spec_warns(env: Env) -> None:
    """R4-7 / R4-MCP-3: an agent's dry run of a spec its apply would be refused for warns, names the
    changes, marks the plan human_only, stays out of brief's approval items, and an owner who
    approves it is told that the approval does not let an agent apply it."""
    env.task("t1")
    env.policy("confirm_completed", "confirm", "True")
    env.policy("gate", "approval", "'owner'")
    agent = env.api(ALICE_AGENT)
    loosening = spec("r4a", k=1, policies={"confirm": ["confirm_completed"], "approval": ["gate"]})
    dry = agent.campaign_apply(loosening, env.op(), dry_run=True)
    plan = dry.result
    assert plan.approval is ApprovalClass.OWNER and len(plan.human_only) == 1
    assert "confirm +confirm_completed" in plan.human_only[0]
    assert any(
        w.startswith("only a human can apply this spec (core.principal.human_only)") for w in plan.warnings
    )
    assert not [i for i in env.api(ALICE).brief().attention if i.kind == "approval" and i.subject == plan.id]
    approved = env.api(ALICE).plan_approve(plan.id, env.op())
    assert any("does not let an agent session apply it" in w for w in approved.warnings)
    env.control("r4a")
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(loosening, env.op(), dry_run=False, plan_id=plan.id)
    assert info.value.rule == "core.principal.human_only"
    plain = agent.campaign_apply(
        spec("r4b", k=1, policies={"approval": ["gate"]}), env.op(), dry_run=True
    ).result
    assert plain.human_only == [] and not any("only a human" in w for w in plain.warnings)
    assert [i for i in env.api(ALICE).brief().attention if i.kind == "approval" and i.subject == plain.id]


def test_a_humans_dry_run_of_the_same_spec_has_no_human_only_mark(env: Env) -> None:
    env.task("t1")
    env.policy("confirm_completed", "confirm", "True")
    plan = (
        env.api(ALICE)
        .campaign_apply(spec("r4a", k=1, policies={"confirm": ["confirm_completed"]}), env.op(), dry_run=True)
        .result
    )
    assert plan.human_only == [] and not any(
        "would be refused" in w or "only a human" in w for w in plan.warnings
    )


# ================================================================ C21 op_ids across sessions


def test_op_id_reused_from_another_session_names_it(env: Env) -> None:
    """R4-NC-6 / R4-MCP-9: the same op_id from another session of the user for the same request is
    op_id_reused with reason other_session, naming that session (or the user's own token), with a
    fix to include the session in the op_id or pass --op-id; other arguments say so instead."""
    env.api(ALICE_AGENT).journal_append("lab: same text", "journal.note:k1")
    with pytest.raises(OpIdReused) as info:
        env.api(ALICE).journal_append("lab: same text", "journal.note:k1")  # the human, same key
    details = info.value.details
    assert details["reason"] == "other_session" and details["other_session"] == ALICE_AGENT.agent_session
    assert f"another agent session of your user ({ALICE_AGENT.agent_session})" in info.value.message
    assert "--op-id" in details["fix"] and "include your agent session" in details["fix"]
    # in another scope: a newer entry of the user in the global journal would make k1 stale (R5 C08)
    env.api(ALICE).journal_append("human note", "journal.note:k2", campaign="camp")
    with pytest.raises(OpIdReused) as info:
        env.api(ALICE_AGENT).journal_append("human note", "journal.note:k2", campaign="camp")
    assert info.value.details["other_session"] is None and "your user's own token" in info.value.message
    with pytest.raises(OpIdReused) as info:
        env.api(ALICE_AGENT).journal_append("other text", "journal.note:k1")
    assert info.value.details["reason"] == "other_arguments" and "--op-id" in info.value.details["fix"]
    assert env.api(ALICE_AGENT).journal_append("lab: same text", "journal.note:k1").replayed


# ===================================================================== C27, C28 controller leases


def test_controlled_fix_names_release_for_the_humans_own_agent_lease(env: Env) -> None:
    """R4-NC-4: the human creator (and owner) whose own agent session holds the lease is told to end
    it now with `nacra campaign release`, in CLI terms; an agent session keeps the MCP wording."""
    env.task("t1")
    env.apply_as_human(spec("credfail", k=1))  # alice applies; her agent session holds the lease
    with pytest.raises(CampaignControlled) as info:
        env.api(ALICE).controller_acquire("credfail", env.op())
    fix = info.value.details["fix"]
    assert fix.startswith(
        "you created 'credfail' and, as a human, can end that lease now: `nacra campaign release credfail`"
    )
    assert f"your own agent session {ALICE_AGENT.label}" in fix and "controller_acquire" not in fix
    with pytest.raises(CampaignControlled) as info:
        env.api(ALICE_AGENT_2).controller_acquire("credfail", env.op())
    agent_fix = info.value.details["fix"]
    assert "controller_acquire again" in agent_fix and "your user created 'credfail'" in agent_fix
    carol = Principal(user="carol", role=Role.OWNER)  # a human owner who did not create it
    with pytest.raises(CampaignControlled) as info:
        env.api(carol).controller_acquire("credfail", env.op())
    assert info.value.details["fix"].startswith("as a human owner you can end that lease now")


def test_releasing_an_ended_lease_says_it_ended(env: Env) -> None:
    """R4-8: once a lease ended, releasing it again is lease_lost 'already ended' for anyone,
    not campaign_controlled naming the old holder."""
    env.task("t1")
    env.apply_as_human(spec("camp", k=1))
    lease = env.api(ALICE_AGENT).controller_acquire("camp", env.op()).result
    env.api(ALICE).controller_release("camp", lease.id, env.op())  # the creator ends the agent's lease
    bob = Principal(user="bob", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F")
    for who in (bob, ALICE_AGENT_2):
        with pytest.raises(LeaseLost) as info:
            env.api(who).controller_release("camp", lease.id, env.op())
        assert "already ended" in info.value.message and info.value.details["fix"].startswith(
            "nothing to release"
        )


# ============================================================== C43 decision scopes and links


def test_decision_propose_refuses_unknown_scopes_and_links(env: Env) -> None:
    """R4-MCP-11: a decision's scope must name an applied campaign or an existing task, its links
    must be of the documented forms, and trial and decision links must exist (invalid with a fix);
    membership is not required (a human ratifies every decision)."""
    env.task("t1")
    env.apply_as_human(spec("camp", k=1))
    agent = env.api(ALICE_AGENT)
    for scope, field in (("campaign:does-not-exist", "scope"), ("task:nope", "scope")):
        with pytest.raises(InvalidRequest) as info:
            agent.decision_propose("x", env.op(), scope=scope)
        assert info.value.details["field"] == field and info.value.details["fix"]
    for links in (["bogus"], ["trial:tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"], ["D-7"]):
        with pytest.raises(InvalidRequest) as info:
            agent.decision_propose("x", env.op(), links=links)
        assert info.value.details["field"] == "links"
    first = agent.decision_propose(
        "use X", env.op(), scope="campaign:camp", links=["policy:not_yet", "task:t1"]
    )
    assert first.result.scope == "campaign:camp"
    bob = Principal(user="bob", role=Role.CONTROLLER)  # not a member of alice's campaign
    linked = env.api(bob).decision_propose("see D-1", env.op(), scope="campaign:camp", links=["D-1"])
    assert linked.result.links == ["D-1"]


def test_an_approved_plan_stays_stale_after_the_campaign_returns_to_its_old_spec(env: Env) -> None:
    """RT5-5: the campaign part of the approval basis only moves forward (the campaign's version),
    so an approved plan made stale by a re-apply does not apply again once a later apply brings back
    the spec it was made on (the applied spec's hash, the basis before, matched again: ABA)."""
    env.task("t1")
    env.policy("large_plans", "approval", "'owner' if plan.create > 2 else 'controller'")
    bound = {"approval": ["large_plans"]}
    env.apply_as_human(spec("aba", k=1, policies=bound))
    agent = env.api(ALICE_AGENT)
    big = agent.campaign_apply(spec("aba", k=6, policies=bound), env.op(), dry_run=True).result
    assert big.approval is ApprovalClass.OWNER and big.approval_basis["campaign"] == "v1"
    env.api(ALICE).plan_approve(big.id, env.op())
    agent.campaign_apply(spec("aba", k=2, policies=bound), env.op(), dry_run=False)  # applied since
    agent.campaign_apply(spec("aba", k=1, policies=bound), env.op(), dry_run=False)  # back to k=1
    with pytest.raises(Conflict) as info:
        agent.campaign_apply(None, env.op(), dry_run=False, plan_id=big.id)
    assert info.value.details["reason"] == "plan_stale"
    assert "campaign 'aba' was applied since the plan was made" in info.value.message
