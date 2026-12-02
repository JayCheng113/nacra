"""Round 11, G5 on the commit path: the warning naming the verdict policies that kept an
outcome-derived verdict a proposal is an outcome warning (C07), and the int64 warning covers only
the outcome parts policies read (C13)."""

from __future__ import annotations

from control_fakes import Env, spec
from test_r10_verdicts import _commit, _example, real_env

from nacra.control.service import _outcome_warnings
from nacra.core.models import Outcome, OutcomeStatus, TrialState, Verdict

__all__ = ["real_env"]  # the fixture, imported for this module's tests


# ======================================================================================= C07


def test_the_confirm_refused_warning_is_stored_on_the_trial_and_in_the_commit_event(real_env: Env) -> None:
    env = real_env
    env.task("t1")
    _example(env, "genuine_needs_ok_outcome")
    _example(env, "confirm_completed")
    env.apply_as_human(
        spec(k=1, policies={"verdict": ["genuine_needs_ok_outcome"], "confirm": ["confirm_completed"]})
    )
    host = env.host(slots=1)
    done = _commit(env, Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=None), host)
    refused = [w for w in done.warnings if "the outcome-derived GENUINE_PASS stays a proposal" in w]
    assert len(refused) == 1 and done.warnings.count(refused[0]) == 1
    trial = env.plane.repo.require_trial(done.result.id)
    assert trial.verdict is Verdict.PENDING
    assert refused[0] in trial.outcome_warnings
    assert "genuine_needs_ok_outcome" in refused[0]
    (event,) = env.plane.events.read(0, ["trial.committed"])
    assert refused[0] in event.data["outcome_warnings"]


# ======================================================================================= C13


def test_an_int64_overflow_in_an_extra_outcome_key_does_not_keep_a_verdict_a_proposal(real_env: Env) -> None:
    env = real_env
    env.task("t1")
    _example(env, "confirm_completed")
    env.apply_as_human(spec(k=1, policies={"confirm": ["confirm_completed"]}))
    host = env.host(slots=1)
    outcome = Outcome.model_validate(
        {"status": "completed", "passed": True, "reward": 1.0, "x": {"y": 10**29}}
    )
    done = _commit(env, outcome, host)
    trial = env.plane.repo.require_trial(done.result.id)
    assert trial.state is TrialState.COMMITTED
    assert trial.verdict is Verdict.GENUINE_PASS  # confirm_completed ratified it
    assert not [w for w in done.warnings if "stays a proposal" in w]
    found = [w for w in done.warnings if "64-bit" in w]
    assert len(found) == 1 and "policies do not read this key" in found[0]
    assert found[0].endswith('"outcome.x.y"')


def test_the_int64_warning_on_a_policy_visible_value_is_unchanged() -> None:
    metric = _outcome_warnings("t", Outcome(status=OutcomeStatus.COMPLETED, metrics={"n": 10**29}))
    assert len(metric) == 1 and "stays a proposal" in metric[0] and metric[0].endswith('"outcome.metrics.n"')
    code = _outcome_warnings("t", Outcome(status=OutcomeStatus.COMPLETED, exit_code=2**70))
    assert len(code) == 1 and "stays a proposal" in code[0]
    # both: only the one policies read is named
    both = _outcome_warnings(
        "t", Outcome.model_validate({"status": "completed", "metrics": {"n": 10**29}, "x": 10**29})
    )
    assert len(both) == 1 and both[0].endswith('"outcome.metrics.n"')
