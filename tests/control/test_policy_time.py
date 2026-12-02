"""R4 review: one request's policy evaluations share limits.policy_request_timeout_s.

A request that evaluates once per task, host or queued trial (tasks.expr selection of a campaign
apply, explain_placement, a lease poll's queue scan, brief's placement check, campaign status's
``qualified``) used to give every evaluation its own deadline, so 200 tasks or 20 hosts multiplied
it, partly inside the write transaction. Once the request's policy time is spent it stops and fails
closed; tasks.expr is evaluated before the write transaction.

R5 (C09): the time counts only what the evaluations take, summed (the safe default for the
meaning of the limit), not the task listing or waits before them, so a cheap expression over a
slowly listed store is accepted and an expensive one is still refused.
"""

from __future__ import annotations

import time

import pytest
from control_fakes import ALICE, ALICE_AGENT, Env, spec

from nacra.control.scheduler import PolicyTime
from nacra.core.errors import InvalidRequest


def _no_policy_time(env: Env) -> None:
    """Spent by the first evaluation: a request's first engine call takes longer than this, so
    each request evaluates once and then stops."""
    env.plane.config.limits.policy_request_timeout_s = 1e-9


def test_explain_placement_marks_the_hosts_it_had_no_policy_time_for(env: Env) -> None:
    env.task("t1")
    env.host("host-a")
    env.host("host-b")
    # names `trial`, and nothing evaluated it for this trial yet: no result comes from the memo
    # (a memo hit costs no time)
    env.policy("first_try", "placement", "trial.attempt >= 0")
    env.apply(spec(k=1, policies={"placement": ["first_try"]}))
    (queued,) = env.plane.repo.trials(campaign="camp")

    _no_policy_time(env)
    evaluations = env.engine.evaluations
    explanation = env.api(ALICE).explain_placement(trial=queued.id)
    assert env.engine.evaluations == evaluations + 1  # the first host's; nothing past the time
    evaluated, skipped = explanation.hosts
    assert evaluated.eligible and explanation.would_choose == evaluated.host
    assert skipped.violated == ["core.policy.time"] and not skipped.eligible
    assert "limits.policy_request_timeout_s" in skipped.reasons[0]


def test_a_lease_scan_stops_at_its_policy_time_without_refusing_the_trials(env: Env) -> None:
    env.task("t1")
    host = env.host()
    # names `trial`: the first queued trial (index 0) is refused, the second needs its own evaluation
    env.policy("not_first", "placement", "trial.index != 0")
    env.apply(spec(k=2, policies={"placement": ["not_first"]}))
    _no_policy_time(env)
    assert env.lease(host) is None  # the second is not decided: no lease and no refusal remembered
    assert env.plane.scheduler.policy_evaluations == 1
    env.plane.config.limits.policy_request_timeout_s = 5.0
    assigned = env.lease(host)
    assert assigned is not None and assigned.trial.spec.index == 1


def test_tasks_expr_over_the_request_policy_time_refuses_the_plan(env: Env) -> None:
    for name in ("t1", "t2", "t3"):
        env.task(name)
    selective = spec(tasks={"labels": {"suite": "toy"}, "expr": "task.name != 't2'"})
    _no_policy_time(env)
    with pytest.raises(InvalidRequest) as refused:
        env.api(ALICE_AGENT).campaign_apply(selective, env.op(), dry_run=True)
    details = refused.value.details
    assert details["limit"] == "limits.policy_request_timeout_s" and details["tasks"] == 3
    assert "not planned on part of its tasks" in refused.value.message and "tasks.labels" in details["fix"]


def test_tasks_expr_is_evaluated_before_the_write_transaction(env: Env) -> None:
    """A dry run, an apply and an approval of a plan (its staleness check) evaluate tasks.expr
    before they take the write lock, and the transaction reuses the result for the same tasks."""
    for name in ("t1", "t2", "t3"):
        env.task(name)
    seen: list[bool] = []
    evaluate = env.engine.evaluate

    def recording(policy, context, arms=None):  # type: ignore[no-untyped-def]
        if policy.name == "tasks.expr":
            seen.append(env.plane.db.in_tx)
        return evaluate(policy, context, arms)

    env.engine.evaluate = recording  # type: ignore[method-assign]
    selective = spec(tasks={"labels": {"suite": "toy"}, "expr": "task.name != 't2'"})
    plan = env.api(ALICE_AGENT).campaign_apply(selective, env.op(), dry_run=True).result
    assert {p.task for p in plan.create} == {"t1", "t3"}
    assert seen == [False, False, False]  # once per task, none inside the transaction
    env.control("camp")
    applied = env.api(ALICE_AGENT).campaign_apply(None, env.op(), dry_run=False, plan_id=plan.id).result
    assert applied.applied and True not in seen


def test_campaign_status_leaves_qualified_unknown_past_its_policy_time(env: Env) -> None:
    env.task("t1")
    env.task("t2")
    env.policy("passes", "qualify", "arm('model-a').genuine_pass >= 1")
    env.apply(spec(k=1, policies={"qualify": ["passes"]}))
    assert env.api(ALICE).campaign_get("camp").qualified == {"t1": False, "t2": False}
    _no_policy_time(env)
    assert env.api(ALICE).campaign_get("camp").qualified == {"t1": False, "t2": None}
    assert [c.qualified for c in env.api(ALICE).campaign_list()] == [{"t1": False, "t2": None}]


def test_campaign_status_reads_a_fixed_number_of_times_however_many_tasks(env: Env, monkeypatch) -> None:
    """R5 review: the policy time charges only the evaluations, and campaign status read each
    task's arm counts, first trial and its labels one task at a time, uncharged, so a list of many
    campaigns with many tasks had no bound but the task count. Those reads are made in bulk now."""
    env.policy("passes", "qualify", "arm('model-a').genuine_pass >= 1")
    for name in ("t1", "t2"):
        env.task(name)
    env.apply(spec("small", k=1, tasks={"names": ["t1", "t2"]}, policies={"qualify": ["passes"]}))
    for n in range(3, 11):
        env.task(f"t{n}")
    env.apply(
        spec("large", k=1, tasks={"names": [f"t{n}" for n in range(1, 11)]}, policies={"qualify": ["passes"]})
    )
    reads = {"n": 0}
    query, query_one = env.plane.db.query, env.plane.db.query_one

    def counted(fn):  # type: ignore[no-untyped-def]
        def call(*args, **kwargs):  # type: ignore[no-untyped-def]
            reads["n"] += 1
            return fn(*args, **kwargs)

        return call

    monkeypatch.setattr(env.plane.db, "query", counted(query))
    monkeypatch.setattr(env.plane.db, "query_one", counted(query_one))

    def status_reads(campaign: str) -> int:
        reads["n"] = 0
        status = env.api(ALICE).campaign_get(campaign)
        assert set(status.qualified.values()) == {False}  # every task evaluated
        return reads["n"]

    assert status_reads("large") == status_reads("small")


def test_brief_counts_a_group_its_policy_time_ran_out_on_as_not_checked(env: Env) -> None:
    env.task("t1")
    env.host()
    env.policy("never", "placement", "trial.attempt < 0")
    env.apply(spec(k=1, policies={"placement": ["never"]}))

    def unplaceable() -> list[str]:
        attention = env.api(ALICE).brief(budget_tokens=20000).attention
        return [a.summary for a in attention if a.kind == "unplaceable"]

    (summary,) = unplaceable()
    assert "never" in summary
    _no_policy_time(env)
    env.host("host-b")  # a commit: the cached brief is built again
    env.host("host-c")
    # host-a's result comes from the memo (no time), host-b's evaluation spends the request's time
    assert unplaceable() == []  # host-c is not evaluated, so the group is not reported as refused


# ===================================================== R5 C09: only the evaluations are charged


def test_policy_time_counts_only_what_it_is_charged() -> None:
    clock = PolicyTime(0.05)
    time.sleep(0.06)  # time outside evaluations (a listing, a wait for the lock) is not charged
    assert not clock.spent and clock.charged == 0
    with clock.measure():
        time.sleep(0.06)
    assert clock.spent and clock.charged >= 0.05
    with pytest.raises(ZeroDivisionError), clock.measure():  # a raising evaluation counts too
        _ = 1 / 0
    clock.charge(-1.0)  # never negative
    assert clock.charged >= 0.05


def test_tasks_expr_budget_counts_only_evaluation_time(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """r5-soak-1: a slow task listing (under load) is not charged to the policy time, so a trivial
    tasks.expr is accepted where it was refused 'over the first 0 of 2'."""
    env.plane.config.limits.policy_request_timeout_s = 0.2
    env.task("t1")
    env.task("t2")
    original = env.tasks.list

    def slow_list(labels=None):  # type: ignore[no-untyped-def]
        time.sleep(0.3)  # the listing under load (store.list plus store.version per task)
        return original(labels)

    monkeypatch.setattr(env.tasks, "list", slow_list)
    trivial = spec("camp", tasks={"labels": {"suite": "toy"}, "expr": "True"})
    plan = env.api(ALICE_AGENT).campaign_apply(trivial, env.op(), dry_run=True).result
    assert {p.task for p in plan.create} == {"t1", "t2"}


def test_an_expensive_tasks_expr_is_still_refused(env: Env) -> None:
    """Expensive evaluations still fail closed."""
    env.plane.config.limits.policy_request_timeout_s = 0.1
    for name in ("t1", "t2", "t3", "t4"):
        env.task(name)
    evaluate = env.engine.evaluate

    def slow(policy, context, arms=None):  # type: ignore[no-untyped-def]
        if policy.name == "tasks.expr":
            time.sleep(0.06)
        return evaluate(policy, context, arms)

    env.engine.evaluate = slow  # type: ignore[method-assign]
    expensive = spec("camp", tasks={"labels": {"suite": "toy"}, "expr": "True"})
    with pytest.raises(InvalidRequest) as refused:
        env.api(ALICE_AGENT).campaign_apply(expensive, env.op(), dry_run=True)
    assert refused.value.details["tasks"] == 4
    assert "the time spent inside its evaluations" in refused.value.message


def test_a_tasks_expr_refusal_reports_the_prepare_pass_count_and_lists_once(env: Env) -> None:
    """r5-soak-3: the refusal of the pass before the write transaction is kept, so it reports how
    many tasks that pass evaluated (it said 'over the first 0 of N', from a second pass with the
    spent time), and the transaction raises it without listing the tasks a second time."""
    env.plane.config.limits.policy_request_timeout_s = 0.1
    for name in ("t1", "t2", "t3", "t4"):
        env.task(name)
    evaluate = env.engine.evaluate
    listed: list[bool] = []
    original = env.tasks.list

    def slow(policy, context, arms=None):  # type: ignore[no-untyped-def]
        if policy.name == "tasks.expr":
            time.sleep(0.06)
        return evaluate(policy, context, arms)

    def spy(labels=None):  # type: ignore[no-untyped-def]
        listed.append(env.plane.db.in_tx)
        return original(labels)

    env.engine.evaluate = slow  # type: ignore[method-assign]
    env.tasks.list = spy  # type: ignore[method-assign]
    expensive = spec("camp", tasks={"labels": {"suite": "toy"}, "expr": "True"})
    with pytest.raises(InvalidRequest) as refused:
        env.api(ALICE_AGENT).campaign_apply(expensive, env.op(), dry_run=True)
    details = refused.value.details
    assert details["evaluated"] == 2 and details["tasks"] == 4
    assert "over the first 2 of 4" in refused.value.message
    assert listed == [False]  # once, before the transaction
