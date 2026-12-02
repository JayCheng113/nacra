"""Scheduling order and the queue window: capped campaigns never starve the others."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, WORKER, Env, host_facts, spec

from nacra.control.scheduler import command_may_run
from nacra.core.models import CampaignSpec, Classification, ClassKind, TrialState


def test_a_capped_high_priority_campaign_does_not_starve_the_others(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=5)
    env.apply(spec("hol", k=600, priority=10, budget={"max_concurrent": 1}))
    env.apply(spec("low", k=5, priority=0))
    leased = [env.lease(host) for _ in range(5)]
    assert all(a is not None for a in leased)
    assert [a.trial.spec.campaign for a in leased] == ["hol", "low", "low", "low", "low"]
    assert env.lease(host) is None  # all five slots are busy


def test_a_campaign_capped_at_zero_is_skipped_without_scanning_its_trials(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec("held", k=1200, priority=10, budget={"max_concurrent": 0}))
    env.apply(spec("low", k=1, priority=0))
    assignment = env.lease(host)
    assert assignment is not None and assignment.trial.spec.campaign == "low"


def test_ties_are_broken_by_priority_then_age(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=3)
    env.apply(spec("old", k=1, priority=0))
    env.apply(spec("new", k=1, priority=0))
    env.apply(spec("urgent", k=1, priority=5))
    order = [env.lease(host).trial.spec.campaign for _ in range(3)]
    assert order == ["urgent", "old", "new"]


# ----------------------------------------------------------------------------- capabilities


def _capable_host(env: Env, name: str, adapters: list[str], allow: list[str] | None = None) -> str:
    facts = host_facts(name).model_copy(update={"adapters": adapters, "command_allow": allow or ["*"]})
    return env.api(WORKER).register_host(facts, env.op("host.register")).result.id


def _campaign(name: str, harness: dict) -> CampaignSpec:
    return CampaignSpec.model_validate(
        {"name": name, "tasks": {"labels": {"suite": "toy"}}, "arms": [{"name": "arm", "harness": harness}]}
    )


def test_trials_go_only_to_hosts_with_an_adapter_for_their_kind(env: Env) -> None:
    env.task("t1")
    plain = _capable_host(env, "plain", ["command", "harbor"])
    lab = _capable_host(env, "lab", ["command", "harbor", "lab-ok"])
    env.apply(_campaign("adp", {"kind": "lab-ok"}))
    (trial,) = env.plane.repo.trials(campaign="adp")
    explanation = env.api(ALICE).explain_placement(trial=trial.id)
    by_host = {h.host: h for h in explanation.hosts}
    assert by_host[plain].violated == ["core.adapter"] and "lab-ok" in by_host[plain].reasons[0]
    assert by_host[lab].eligible and explanation.would_choose == lab
    assert env.lease(plain) is None
    assignment = env.lease(lab)
    assert assignment is not None and assignment.trial.id == trial.id


def test_a_command_the_worker_refuses_is_not_leased_to_it(env: Env) -> None:
    env.task("t1")
    strict = _capable_host(env, "strict", ["command"], allow=["python3"])
    env.apply(_campaign("abs", {"kind": "command", "command": ["/usr/bin/python3", "agent.py"]}))
    (trial,) = env.plane.repo.trials(campaign="abs")
    (placement,) = env.api(ALICE).explain_placement(trial=trial.id).hosts
    assert placement.violated == ["core.command"] and "/usr/bin/python3" in placement.reasons[0]
    assert env.lease(strict) is None
    assert command_may_run(["python3"], "python3") and command_may_run(["*"], "/opt/x")
    assert command_may_run(["/usr/bin/python3"], "python3")  # the worker resolves paths: maybe
    assert not command_may_run([], "python3")


def test_apply_warns_about_arms_no_registered_host_can_run(env: Env) -> None:
    env.task("t1")
    _capable_host(env, "plain", ["command", "harbor"], allow=["python3"])
    env.control("typo")
    plan = env.api(ALICE_AGENT).campaign_apply(_campaign("typo", {"kind": "comand"}), env.op()).result
    assert any("harness kind 'comand'" in w and "command, harbor" in w for w in plan.warnings)
    plan = (
        env.api(ALICE_AGENT)
        .campaign_apply(_campaign("typo", {"kind": "command", "command": ["bash", "run.sh"]}), env.op())
        .result
    )
    assert any("program 'bash'" in w for w in plan.warnings)
    assert len(plan.create) == 1  # a warning, never a refusal: third-party kinds keep working


def test_a_host_local_release_keeps_the_attempt_and_avoids_that_host(env: Env) -> None:
    env.task("t1")
    a = env.host("host-a")
    env.apply(spec(k=1, max_attempts=2))
    first = env.lease(a)
    missing = Classification(kind=ClassKind.INFRA, reason="credential-unavailable", retryable=True)
    env.api(WORKER).release_trial(first.trial.id, first.lease.id, first.lease.epoch, missing, env.op())
    trial = env.plane.repo.require_trial(first.trial.id)
    assert trial.state is TrialState.QUEUED and trial.attempt == 2 and trial.attempt_base == 1
    assert trial.attempts_left == 1  # the release did not use up an attempt (max_attempts=2)
    assert trial.not_before is not None and a in trial.avoid
    assert env.lease(a) is None  # backed off
    b = env.host("host-b")
    assert env.lease(b) is None  # still backed off everywhere
    env.clock.advance(16)
    (placement,) = [h for h in env.api(ALICE).explain_placement(trial=trial.id).hosts if h.host == a]
    assert placement.violated == ["core.avoid"]
    assert env.lease(a) is None  # other hosts first
    second = env.lease(b)
    assert second is not None and second.trial.id == trial.id and second.trial.not_before is None


def test_host_local_releases_stop_being_free_after_a_while(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    busy = Classification(kind=ClassKind.INFRA, reason="account-busy", retryable=True)
    leases = env.plane.config.leases
    for n in range(leases.host_local_releases_max + 1):
        env.clock.advance(leases.host_avoid_s + 1)
        assignment = env.lease(host)
        assert assignment is not None, n
        env.api(WORKER).release_trial(
            assignment.trial.id, assignment.lease.id, assignment.lease.epoch, busy, env.op()
        )
    trial = env.plane.repo.require_trial(assignment.trial.id)
    assert trial.state is TrialState.FAILED  # the ninth release counted, and max_attempts is 1
    assert trial.proposal is not None and trial.proposal.reason == "account-busy"


def test_a_counted_host_local_release_still_backs_off_and_avoids_the_host(env: Env) -> None:
    """R9-CH-1: past leases.host_local_releases_max a host-local release counts, but it was requeued
    with no backoff and no avoid entry, so the same host re-leased it at once and burned every
    attempt within a second. It now counts AND backs off (host_local_backoff_max_s) and avoids."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=3))
    busy = Classification(kind=ClassKind.INFRA, reason="credential-unavailable", retryable=True)
    leases = env.plane.config.leases
    for n in range(leases.host_local_releases_max + 1):
        env.clock.advance(leases.host_avoid_s + leases.host_local_backoff_max_s + 1)
        assignment = env.lease(host)
        assert assignment is not None, n
        env.api(WORKER).release_trial(
            assignment.trial.id, assignment.lease.id, assignment.lease.epoch, busy, env.op()
        )
    trial = env.plane.repo.require_trial(assignment.trial.id)
    assert trial.history[-1].counted and trial.state is TrialState.QUEUED
    assert trial.attempt_base == leases.host_local_releases_max  # this attempt counted
    now = env.clock.now()
    assert trial.not_before is not None and trial.not_before > now
    assert trial.avoid[host] > now
    assert env.lease(host) is None  # backed off, and kept off this host afterwards
    env.clock.advance(leases.host_local_backoff_max_s + 1)
    assert env.lease(host) is None
    other = env.lease(env.host("host-b"))
    assert other is not None and other.trial.id == trial.id


def _release_on(env: Env, host: str, reason: str = "credential-unavailable"):  # type: ignore[no-untyped-def]
    assignment = env.lease(host)
    assert assignment is not None
    missing = Classification(kind=ClassKind.INFRA, reason=reason, retryable=True)
    env.api(WORKER).release_trial(
        assignment.trial.id, assignment.lease.id, assignment.lease.epoch, missing, env.op()
    )
    return env.plane.repo.require_trial(assignment.trial.id)


def test_re_registering_a_host_clears_its_avoid_entries(env: Env) -> None:
    env.task("t1")
    a = env.host("host-a")
    env.apply(spec(k=1, max_attempts=1))
    trial = _release_on(env, a)
    assert a in trial.avoid and trial.attempt == 2 and trial.attempt - trial.attempt_base == 1
    env.clock.advance(16)  # past the backoff: only the avoid entry holds it now
    assert env.lease(a) is None
    held = [i for i in env.api(ALICE).brief(budget_tokens=20000).attention if i.kind == "held"]
    assert len(held) == 1 and "core.avoid" in held[0].summary and held[0].subject == "camp"
    # trials get shows the release reasons and the host (explain does not), with an MCP form (C25)
    assert "results_query on attempts" in held[0].summary and "nacra trials get <trial>" in held[0].summary
    env.api(WORKER).register_host(host_facts("host-a"), env.op("host.register"))  # the worker restarts
    assert env.plane.repo.require_trial(trial.id).avoid == {}
    assert not [i for i in env.api(ALICE).brief(budget_tokens=20000).attention if i.kind == "held"]
    assignment = env.lease(a)
    assert assignment is not None and assignment.trial.id == trial.id
    # a resume of the host clears them as well
    env.api(WORKER).release_trial(
        trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        Classification(kind=ClassKind.INFRA, reason="worker-shutdown", retryable=True),
        env.op(),
    )
    assert a in env.plane.repo.require_trial(trial.id).avoid
    env.api(ALICE).host_drain(a, env.op())
    env.api(ALICE).host_resume(a, env.op())
    assert env.plane.repo.require_trial(trial.id).avoid == {}
    replayed = env.plane.projector.rebuild(env.plane.db)
    assert replayed > 0 and env.plane.repo.require_trial(trial.id).avoid == {}


def test_resuming_an_undrained_host_clears_its_avoid_entries(env: Env) -> None:
    """brief, explain and INTERFACES say resuming the host ends its avoid window; that holds for a
    host that was never drained too (no drain, no state change: only the avoid entries go)."""
    env.task("t1")
    a = env.host("host-a")
    env.apply(spec(k=1, max_attempts=1))
    trial = _release_on(env, a)
    assert a in trial.avoid
    resumed = env.api(ALICE).host_resume(a, env.op())
    assert env.plane.repo.require_trial(trial.id).avoid == {}
    assert resumed.result.state.value == "active" and not resumed.result.drained
    assert any("cleared the avoid window of 1 queued trial(s)" in w for w in resumed.warnings)
    env.clock.advance(16)  # past the backoff
    assignment = env.lease(a)
    assert assignment is not None and assignment.trial.id == trial.id
    # nothing to clear and nothing drained: no event
    before = len(env.events(["host.resumed"]))
    assert env.api(ALICE).host_resume(a, env.op()).warnings == []
    assert len(env.events(["host.resumed"])) == before
    assert env.plane.projector.rebuild(env.plane.db) > 0
    assert env.plane.repo.require_host(a).state.value == "active"


def test_host_avoid_window_is_configurable(env: Env) -> None:
    env.plane.config = env.plane.config.model_copy(
        update={
            "leases": env.plane.config.leases.model_copy(
                update={"host_avoid_s": 0, "host_local_backoff_s": 5, "host_local_backoff_max_s": 5}
            )
        }
    )
    env.task("t1")
    a = env.host("host-a")
    env.apply(spec(k=1, max_attempts=1))
    trial = _release_on(env, a)
    assert trial.avoid == {} and trial.not_before is not None
    assert (trial.not_before - env.clock.now()).total_seconds() == 5
    (placement,) = env.api(ALICE).explain_placement(trial=trial.id).hosts
    assert placement.violated == ["core.backoff"]
    env.clock.advance(6)
    assignment = env.lease(a)  # no avoid window: the only host takes it again
    assert assignment is not None and assignment.trial.id == trial.id


@pytest.mark.parametrize("reason", ["work-dir-full", "work-dir-gone", "version-skew"])
def test_a_full_work_dir_is_a_host_local_release(env: Env, reason: str) -> None:
    """work-dir-full (the worker could not write in its work dir) and work-dir-gone (its attempt
    directory was moved away while the trial ran, R5 C12) keep the attempt and avoid that host,
    like the other host-local releases (R4 C34); so does version-skew (the worker could not read a
    newer nacrad's assignment, R7 review A8)."""
    env.task("t1")
    a = env.host("host-a")
    env.apply(spec(k=1, max_attempts=1))
    first = env.lease(a)
    full = Classification(kind=ClassKind.INFRA, reason=reason, retryable=True)
    env.api(WORKER).release_trial(first.trial.id, first.lease.id, first.lease.epoch, full, env.op())
    trial = env.plane.repo.require_trial(first.trial.id)
    # max_attempts is 1: a counted release would have failed the trial
    assert trial.state is TrialState.QUEUED and trial.attempt == 2 and trial.attempt_base == 1
    assert trial.not_before is not None and a in trial.avoid


# ------------------------------------------------- R6 C05: per-trial policies across polls


def test_a_per_trial_placement_policy_is_not_reevaluated_on_later_polls(env: Env) -> None:
    """A placement policy that names `trial` and refuses every queued trial is evaluated once per
    (trial, host): later polls of the same host skip the refused trials while nothing changed."""
    env.task("t1")
    host = env.host()
    env.policy("never_here", "placement", "trial.attempt < 0")  # names trial; always false
    env.apply(spec(k=20, policies={"placement": ["never_here"]}))
    scheduler = env.plane.scheduler
    deltas = []
    for _ in range(3):
        before = scheduler.policy_evaluations
        assert env.lease(host) is None
        deltas.append(scheduler.policy_evaluations - before)
    assert deltas == [20, 0, 0]
    # explain_placement answers from the per-trial memo (the same trial on the same host)
    (first, *_) = env.plane.repo.trials(campaign="camp")
    evaluations = env.engine.evaluations
    (placement,) = env.api(ALICE).explain_placement(trial=first.id).hosts
    assert placement.violated == ["never_here"] and env.engine.evaluations == evaluations


def test_a_per_trial_refusal_is_forgotten_when_the_trial_or_host_changes(env: Env) -> None:
    env.task("t1")
    a = env.host("host-a")
    b = env.host("host-b")
    # host-a takes a trial on its second attempt only, or once it has a gpu label; host-b any
    env.policy(
        "retry_here", "placement", "trial.attempt > 1 or host.name == 'host-b' or 'gpu' in host.labels"
    )
    env.apply(spec(k=2, max_attempts=2, policies={"placement": ["retry_here"]}))
    assert env.lease(a) is None
    evaluated = env.engine.evaluations
    assert env.lease(a) is None and env.engine.evaluations == evaluated  # remembered: no evaluation
    # the trial changes (a host-local release on host-b requeues it as attempt 2): placed again on a
    taken = env.lease(b)
    assert taken is not None
    first = taken.trial
    (second,) = [t for t in env.plane.repo.trials(campaign="camp") if t.id != first.id]
    busy = Classification(kind=ClassKind.INFRA, reason="credential-unavailable", retryable=True)
    env.api(WORKER).release_trial(first.id, taken.lease.id, taken.lease.epoch, busy, env.op())
    assert env.plane.repo.require_trial(first.id).attempt == 2
    env.clock.advance(env.plane.config.leases.host_local_backoff_s + 1)
    again = env.lease(a)
    assert again is not None and again.trial.id == first.id  # not skipped as refused
    # the host changes (it gets a gpu label, so its refusal stamp changes): the other trial is placed
    facts = env.plane.repo.require_host(a).facts
    assert facts is not None
    env.api(WORKER).register_host(facts, env.op(), slots=2, labels={"gpu": "yes"})
    other = env.lease(a)
    assert other is not None and other.trial.id == second.id


def test_a_per_trial_policy_that_ran_out_of_time_is_evaluated_again(env: Env) -> None:
    """An evaluation that ran past limits.policy_eval_timeout_s may pass on a less busy poll: it is
    neither kept in the per-trial memo nor remembered as a refusal."""
    env.task("t1")
    host = env.host()
    # the fake engine reports the KeyError's text, which names the limit as the CEL timeout does
    env.policy("slow", "placement", "trial.attempt < 0 or {}['limits.policy_eval_timeout_s']")
    env.apply(spec(k=2, policies={"placement": ["slow"]}))
    scheduler = env.plane.scheduler
    deltas = []
    for _ in range(2):
        before = scheduler.policy_evaluations
        assert env.lease(host) is None
        deltas.append(scheduler.policy_evaluations - before)
    assert deltas == [2, 2]


def test_a_shared_placement_policy_that_ran_out_of_time_is_evaluated_again(env: Env) -> None:
    """Round-6 merge (G5 follow-up): a placement policy that does not name `trial` and ran past
    limits.policy_eval_timeout_s may pass on a less busy poll, so its result is neither kept in the
    memo nor remembered as its group's refusal (an idle host's refusal stamp may hold for good);
    a policy that is plainly false still refuses its group once."""
    from nacra.core.models import PolicyHook

    env.task("t1")
    host = env.host()
    # the fake engine reports the KeyError's text, which names the limit as the CEL timeout does
    env.policy("slow", "placement", "{}['limits.policy_eval_timeout_s']")
    env.apply(spec(k=2, policies={"placement": ["slow"]}))
    scheduler = env.plane.scheduler

    def deltas() -> list[int]:
        out = []
        for _ in range(2):
            before = scheduler.policy_evaluations
            assert env.lease(host) is None
            out.append(scheduler.policy_evaluations - before)
        return out

    first = deltas()
    assert first[1] >= 1  # evaluated again on the next poll
    # the same policy, now plainly false (its fix naming the setting does not make it a timeout)
    env.api(ALICE).policy_put(
        "slow",
        PolicyHook.PLACEMENT,
        "False",
        env.op("policy.put"),
        fix="ask for limits.policy_eval_timeout_s to be raised",
        if_version=1,
    )
    assert deltas()[1] == 0


def test_a_priority_change_on_re_apply_reaches_the_campaigns_queued_trials(env: Env) -> None:
    """Re-applying a spec with another priority re-prioritises the campaign's queued trials (running
    and ended ones keep theirs); a rebuild from the event log gives the same rows."""
    env.task("t1")
    host = env.host(slots=3)
    env.apply(spec("first", k=1, priority=1))
    env.apply(spec("later", k=3, priority=0))
    running = env.lease(host)
    assert running is not None and running.trial.spec.campaign == "first"
    running = env.lease(host)
    assert running is not None and running.trial.spec.campaign == "later"
    env.apply(spec("other", k=1, priority=3))
    env.apply(spec("later", k=3, priority=5))
    rows = env.plane.db.query("SELECT state, priority FROM trials WHERE campaign = 'later' ORDER BY state")
    assert sorted((r["state"], r["priority"]) for r in rows) == [
        ("leased", 0),
        ("queued", 5),
        ("queued", 5),
    ]
    before = [tuple(r) for r in env.plane.db.query("SELECT * FROM trials ORDER BY id")]
    env.plane.projector.rebuild(env.plane.db)
    assert [tuple(r) for r in env.plane.db.query("SELECT * FROM trials ORDER BY id")] == before
    nxt = env.lease(host)
    assert nxt is not None and nxt.trial.spec.campaign == "later"  # 5 now comes before "other" (3)
    busy = Classification(kind=ClassKind.INFRA, reason="account-busy", retryable=True)
    env.api(WORKER).release_trial(running.trial.id, running.lease.id, running.lease.epoch, busy, env.op())
    (row,) = env.plane.db.query("SELECT state, priority FROM trials WHERE id = ?", (running.trial.id,))
    assert (row["state"], row["priority"]) == ("queued", 5)  # queued again: the campaign's priority now
