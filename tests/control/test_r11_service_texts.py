"""Round 11, G5 texts on the lease, retry and ratify paths: the holder of an expired trial lease is
told it expired (C19), trial_retry warns when a budget holds the requeued trials (C21), and a
ratify conflict on a trial without a committed outcome does not suggest a GENUINE proposal (C22)."""

from __future__ import annotations

from typing import Any

import pytest
from control_fakes import ALICE, ALICE_AGENT, WORKER, Env, host_facts, spec

from nacra.core.bundle import ScrubReport
from nacra.core.errors import Conflict, LeaseLost
from nacra.core.models import (
    Classification,
    ClassKind,
    Outcome,
    OutcomeStatus,
    Principal,
    Role,
    TrialState,
    Verdict,
)
from nacra.worker.heartbeat import lost_reason

# ======================================================================================= C19


def test_the_holder_of_an_expired_trial_lease_is_told_it_expired(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial, lease = assignment.trial, assignment.lease
    env.api(WORKER).heartbeat(trial.id, lease.id, lease.epoch)  # it ran
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)
    with pytest.raises(LeaseLost) as err:
        env.api(WORKER).heartbeat(trial.id, lease.id, lease.epoch)
    assert "expired at" in err.value.message and "TTL" in err.value.message
    assert "the trial was requeued" in err.value.message
    assert err.value.details["lease_state"] == "expired"
    assert "expired" in lost_reason(err.value)
    # another caller still learns nothing about the lease
    with pytest.raises(LeaseLost) as err:
        env.api(Principal(user="bob", role=Role.WORKER)).heartbeat(trial.id, lease.id, lease.epoch)
    assert "expired" not in err.value.message and "lease_state" not in err.value.details
    assert "unknown lease" in err.value.message


def test_the_holder_of_a_lease_past_due_before_any_sweep_is_told_it_expired(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    lease = assignment.lease
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)
    with pytest.raises(LeaseLost) as err:  # the lease table alone, no sweep first
        env.plane.leases.check(lease.id, lease.epoch, holder=lease.holder)
    assert "expired at" in err.value.message and err.value.details["lease_state"] == "expired"
    # round 11 review: nothing requeued the trial yet, so the holder is not told it was
    assert "was requeued" not in err.value.message
    will = "the trial will be requeued, or failed when out of attempts, by the next sweep"
    assert will in err.value.message
    assert env.plane.repo.require_trial(assignment.trial.id).state is not TrialState.QUEUED
    with pytest.raises(LeaseLost) as err:
        env.plane.leases.check(lease.id, lease.epoch)
    assert err.value.message == "lease expired"


# ======================================================================================= C21


def _commit_with_cost(env: Env, assignment: Any, usd: float) -> None:
    ref = env.upload(assignment)
    env.api(WORKER).commit_trial(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0, metrics={"cost_usd": usd}),
        classification=Classification(kind=ClassKind.OK),
        bundle=ref,
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
        op_id=env.op(),
    )


def _lapse(env: Env, assignment: Any) -> str:
    env.clock.advance(1)  # its worker started it (a lease never renewed lapses uncounted) ...
    env.api(WORKER).heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch)
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)  # ... and then went away
    env.plane.sweep()
    trial = env.plane.repo.require_trial(assignment.trial.id)
    assert trial.state is TrialState.FAILED
    return trial.id


def test_trial_retry_warns_when_the_campaigns_budget_holds_the_requeued_trials(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=3, max_attempts=1, budget={"max_usd": 1.0}))
    env.apply(spec("free", k=1, max_attempts=1))
    paid, lapsing = env.lease(host), env.lease(host)
    assert paid is not None and lapsing is not None
    assert {paid.trial.spec.campaign, lapsing.trial.spec.campaign} == {"camp"}
    _commit_with_cost(env, paid, 1.5)  # camp reported 1.5 USD: its budget of 1 holds it
    failed = _lapse(env, lapsing)
    retried = env.api(ALICE_AGENT).trial_retry([failed], "worker fixed", env.op("trial.retry"))
    assert retried.result == [failed]
    held = [w for w in retried.warnings if "core.budget.usd" in w]
    assert len(held) == 1 and held[0].startswith(f"{failed} stay queued: the budget holds them")
    assert "reported 1.5 USD" in held[0] and "budget.max_usd is 1" in held[0]
    assert "raises or removes budget.max_usd" in held[0]
    # a campaign without a budget hold: no such warning
    other = env.lease(host)
    assert other is not None and other.trial.spec.campaign == "free"
    quiet = env.api(ALICE_AGENT).trial_retry([_lapse(env, other)], "worker fixed", env.op("trial.retry"))
    assert not [w for w in quiet.warnings if "core.budget.usd" in w]


# ======================================================================================= C22


def test_a_ratify_conflict_on_a_trial_without_an_outcome_does_not_suggest_a_genuine_proposal(
    env: Env,
) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=2, max_attempts=1))
    assignment = env.lease(host)
    assert assignment is not None
    failed = _lapse(env, assignment)
    trial = env.plane.repo.require_trial(failed)
    assert trial.proposal is not None and trial.proposal.verdict is Verdict.INFRA
    with pytest.raises(Conflict) as err:
        env.api(ALICE).verdict_ratify(failed, Verdict.GENUINE_PASS, env.op("verdict.ratify"))
    fix = err.value.details["fix"]
    assert "verdict propose" not in fix and "GENUINE_PASS needs a committed outcome" in fix
    assert f"nacra trials retry {failed}" in fix and "trial_retry" in fix
    assert f"--verdict {Verdict.INFRA.value}" in fix  # or ratify the open proposal
    # a committed trial still gets the propose-yours-first fix
    infra = Classification(kind=ClassKind.INFRA, reason="proxy", retryable=False)
    committed = env.commit(env.lease(host), classification=infra)
    assert committed.proposal is not None and committed.proposal.verdict is Verdict.INFRA
    with pytest.raises(Conflict) as err:
        env.api(ALICE).verdict_ratify(committed.id, Verdict.GENUINE_PASS, env.op("verdict.ratify"))
    assert f"nacra verdict propose {committed.id} GENUINE_PASS" in err.value.details["fix"]
