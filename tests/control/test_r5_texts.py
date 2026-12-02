"""Round 5 (C25): control-plane texts an MCP agent meets name forms and sources that work: brief's
scope refusal, the human_only params/budget refusal (the applied values travel with it, since MCP has
no campaign_get), the contradicts_outcome warning and the supersedes conflict."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from control_fakes import ALICE_AGENT, Env, spec

from nacra.core.errors import Conflict, InvalidRequest, PolicyDenied
from nacra.core.models import Budget, Verdict


def test_brief_scope_refusal_names_the_accepted_forms(env: Env) -> None:
    """R5-MCP-5: the scope parser accepts 'all' and 'campaign:<name>' only; its refusal says so."""
    env.task("t1")
    with pytest.raises(InvalidRequest) as err:
        env.api(ALICE_AGENT).brief(scope="task:t1")
    fix = err.value.details["fix"]
    assert "scope='all'" in fix and "scope='campaign:<name>'" in fix and "task:" not in fix


def test_human_only_params_refusal_carries_the_applied_values(env: Env) -> None:
    """R5-MCP-6: the refusal of an agent's params or budget change on a guarded campaign names the
    applied value of each changed key (message, and <field>_applied in its details), names no
    campaign_get (not an MCP tool), and keeps its grammar for one field or both; a dry run warns
    with the same values."""
    env.task("t1")
    env.policy("big_plans", "approval", "'owner' if plan.create > params.owner_above else 'controller'")
    human = spec("camp", k=1, policies={"approval": ["big_plans"]}, params={"owner_above": 2, "tag": "a"})
    human = human.model_copy(update={"budget": Budget(max_trials=10)})
    env.apply_as_human(human)
    agent = env.api(ALICE_AGENT)
    changed = human.model_copy(update={"params": {"owner_above": 100000, "extra": 1, "tag": "a"}})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(changed, env.op(), dry_run=False)
    err = info.value
    assert err.details["params_changed"] == ["extra", "owner_above"]
    assert err.details["params_applied"] == {"owner_above": 2}  # extra is not in the applied spec
    assert "params extra (not in the applied spec), owner_above (applied: 2)" in err.message
    assert err.fix.startswith("keep params as they are in the applied spec")
    assert "campaign_get" not in err.fix and "nacra --json campaign get camp" in err.fix
    plan = agent.campaign_apply(changed, env.op()).result  # a dry run warns with the same values
    assert any("owner_above (applied: 2)" in w and "keep params as they are" in w for w in plan.warnings)

    budget = human.model_copy(update={"budget": Budget(max_trials=500)})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(budget, env.op(), dry_run=False)
    err = info.value
    assert err.details["budget_applied"] == {"max_trials": 10} and "params_applied" not in err.details
    assert "budget max_trials (applied: 10)" in err.message
    assert err.fix.startswith("keep budget as it is in the applied spec")
    assert "the spec that changes it with" in err.fix

    both = changed.model_copy(update={"budget": Budget(max_trials=500)})
    with pytest.raises(PolicyDenied) as info:
        agent.campaign_apply(both, env.op(), dry_run=False)
    assert info.value.fix.startswith("keep params and budget as they are")
    assert set(info.value.details) >= {"params_applied", "budget_applied"}


def test_the_contradiction_warning_points_at_the_trials_view(env: Env) -> None:
    """R5-MCP-7: the audited source of rewards is the trials view (README), not verdicts, whose rows
    mix proposals with ratified records."""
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
    (warning,) = [w for w in proposed.warnings if "contradicts_outcome" in w]
    assert "FROM trials WHERE NOT contradicts_outcome" in warning
    assert "verdicts.contradicts_outcome" not in warning


def test_the_supersedes_conflict_fix_names_a_query_that_finds_the_proposal(env: Env, tmp_path: Path) -> None:
    """R5-MCP-7: brief only counts open proposals; the conflict's fix names the results_query that
    returns this trial's open proposal with its reason, and that query runs on the real catalog."""
    from nacra.store.catalog import ParquetCatalog

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial = env.commit(assignment, passed=True, reward=1.0)  # the system proposes GENUINE_PASS
    with pytest.raises(Conflict) as err:
        env.api(ALICE_AGENT).verdict_propose(trial.id, Verdict.GENUINE_FAIL, env.op(), reason="skipped")
    fix = err.value.details["fix"]
    assert "brief lists" not in fix and f"nacra trials get {trial.id}" in fix
    found = re.search(r"results_query: (SELECT .*? LIMIT 1);", fix)
    assert found is not None, fix
    catalog = ParquetCatalog(tmp_path / "catalog")
    for record in env.catalog.verdicts:
        catalog.record_verdict(record)
    rows = catalog.query(found.group(1)).rows
    assert rows == [["GENUINE_PASS", "system", None]]
