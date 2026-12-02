"""Round 8, C01: an adapter-reported ``outcome.metrics.cost_usd`` is untrusted input. A huge finite
cost used to overflow ``token_spend.nano_usd`` inside the commit transaction (every retry), and rows
that each fit 64 bits overflowed SQLite's ``SUM`` once a restarted plane summed them together, so
every lease poll and brief failed. Now a cost above ``COST_USD_MAX`` is recorded at that bound (it
still counts toward the budgets) with an outcome warning, and the sums are overflow-proof, which
also repairs a home that already holds such rows."""

from __future__ import annotations

from control_fakes import ALICE, WORKER, Env, host_facts, make_env, spec

from nacra.control.db import COST_USD_MAX
from nacra.control.repo import CampaignSpend, SpendWindow
from nacra.core.bundle import ScrubReport
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, TrialState


def _commit_with_cost(env: Env, assignment, usd: float):  # type: ignore[no-untyped-def]
    return env.api(WORKER).commit_trial(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0, metrics={"cost_usd": usd}),
        classification=Classification(kind=ClassKind.OK),
        bundle=env.upload(assignment),
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
        op_id=env.op(),
    )


def _nano(env: Env) -> list[int]:
    return [int(r["nano_usd"]) for r in env.plane.db.query("SELECT nano_usd FROM token_spend ORDER BY seq")]


def test_a_huge_reported_cost_is_recorded_at_the_bound_with_a_warning(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=3))
    for usd in (1e10, 1e300):
        assignment = env.lease(host)
        committed = _commit_with_cost(env, assignment, usd)
        warned = [w for w in committed.warnings if "cost_usd" in w]
        assert len(warned) == 1 and f"{usd:g}" in warned[0] and f"{COST_USD_MAX:g} USD" in warned[0]
        trial = env.plane.repo.require_trial(assignment.trial.id)
        assert trial.state is TrialState.COMMITTED and warned[0] in trial.outcome_warnings
    assert _nano(env) == [10**18, 10**18]
    # a cost inside the bound is recorded exactly and warns about nothing
    assignment = env.lease(host)
    assert not [w for w in _commit_with_cost(env, assignment, 2.5).warnings if "cost_usd" in w]
    assert _nano(env)[-1] == 2_500_000_000
    # the clamped costs count toward the campaign's total
    assert CampaignSpend(env.plane.db).totals() == {"camp": 2e9 + 2.5}


def test_rows_that_overflow_a_sql_sum_together_are_summed_exactly_after_a_restart(env: Env) -> None:
    """A home written before the bound may hold rows of 5e18 units each (5e9 USD): each fits 64
    bits, two do not. A fresh plane (a restart) sums them, holds the campaign by its budget and
    answers lease polls and brief instead of failing with 'integer overflow'."""
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=4, budget={"max_usd": 1e9}))
    for _ in range(2):
        _commit_with_cost(env, env.lease(host), 1.0)
    with env.plane.db.tx() as conn:
        conn.execute("UPDATE token_spend SET nano_usd = ?", (5 * 10**18,))
    assert CampaignSpend(env.plane.db).totals() == {"camp": 1e10}
    window = SpendWindow(env.plane.db).totals(env.clock.now())
    assert list(window.values()) == [1e10]
    env.plane.close()
    second = make_env(env.plane.config, env.clock)
    try:
        assert second.lease(host) is None  # held by budget.max_usd, not an internal error
        held = [a for a in second.api(ALICE).brief().attention if a.kind == "held" and a.subject == "camp"]
        assert len(held) == 1 and "reported 1e+10 USD" in held[0].summary
    finally:
        second.plane.close()


def test_an_integer_cost_above_the_float_range_is_recorded_at_the_bound(env: Env) -> None:
    """Round 8 review: ``metrics`` keeps a JSON integer as a Python ``int``, so an adapter's
    ``"cost_usd": 1`` followed by 400 zeros passed validation and then raised ``OverflowError`` when
    the commit formatted its warning and when the projector converted it to a float, on every retry.
    It is now recorded at the bound like any other cost above it."""
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    assignment = env.lease(host)
    outcome = Outcome.model_validate_json(
        '{"status":"completed","passed":true,"reward":1.0,"metrics":{"cost_usd":1' + "0" * 400 + "}}"
    )
    assert outcome.metrics["cost_usd"] == 10**400
    committed = env.api(WORKER).commit_trial(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        outcome=outcome,
        classification=Classification(kind=ClassKind.OK),
        bundle=env.upload(assignment),
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
        op_id=env.op(),
    )
    warned = [w for w in committed.warnings if "outcome metrics cost_usd" in w]
    assert len(warned) == 1 and f"{COST_USD_MAX:g} USD" in warned[0] and len(warned[0]) < 400
    # round 10, C04: policies cannot read it either, which another warning names
    assert [w for w in committed.warnings if "64-bit" in w and w.endswith('"outcome.metrics.cost_usd"')]
    assert env.plane.repo.require_trial(assignment.trial.id).state is TrialState.COMMITTED
    assert _nano(env) == [10**18]
    assert CampaignSpend(env.plane.db).totals() == {"camp": 1e9}
    assert env.api(ALICE).brief() is not None


def test_a_cost_that_counts_nothing_is_named_in_a_warning(env: Env) -> None:
    """Round 9, C18: a cost_usd that is a string, a bool or a negative number counts nothing toward
    budget.max_usd and max_usd_per_day; the commit used to say nothing about it."""
    env.task("t1")
    host = env.host(slots=5)
    env.apply(spec(k=5))
    for usd, shown in (("1e10", '"1e10"'), (True, "true"), (-5, "-5"), (0, None), (0.0, None)):
        assignment = env.lease(host)
        committed = _commit_with_cost(env, assignment, usd)
        warned = [w for w in committed.warnings if "cost_usd" in w]
        if shown is None:
            assert warned == [], usd  # zero is a cost of nothing, said plainly
            continue
        assert len(warned) == 1, usd
        assert "cost_usd is not a positive finite number" in warned[0]
        assert "budget.max_usd and max_usd_per_day count nothing for it" in warned[0]
        # round 10, C20: the adapter's value is quoted last, after an untrusted marker
        assert warned[0].endswith(f"(value, untrusted adapter text): {shown}")
    assert _nano(env) == []
