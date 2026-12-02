"""Round 11 (C15): `nacra trials get` prints the outcome's error (escaped, bounded): the reason an
attempt gave no result was only in --json or the bundle."""

from __future__ import annotations

from nacra.core.ids import digest_json
from nacra.core.models import HarnessSpec, Outcome, OutcomeStatus, Trial, TrialSpec
from nacra.core.text import unsafe_problem

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"


def _trial(fx, error: str) -> Trial:
    spec = TrialSpec(
        campaign="example",
        arm="model-a",
        task="hello",
        task_version="a" * 40,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    return Trial(
        id=TRIAL,
        spec=spec,
        key=spec.key(),
        launched_by=fx.alice,
        created_at=fx.now,
        updated_at=fx.now,
        outcome=Outcome(status=OutcomeStatus.ERROR, error=error),
    )


def test_trials_get_shows_the_outcome_error_on_one_escaped_line(cli, fx) -> None:
    cli.api.responses["trial_get"] = _trial(fx, "result.json invalid: not UTF-8 text\nforged \x1b[2J‮")
    shown = cli("trials", "get", TRIAL).stdout
    assert unsafe_problem(shown, allow="\n") is None
    assert "outcome error: result.json invalid: not UTF-8 text\\nforged \\x1b[2J\\u202e\n" in shown


def test_a_long_outcome_error_is_cut_with_an_ellipsis(cli, fx) -> None:
    cli.api.responses["trial_get"] = _trial(fx, "x" * 3000)
    line = next(
        ln for ln in cli("trials", "get", TRIAL).stdout.splitlines() if ln.startswith("outcome error:")
    )
    assert line == "outcome error: " + "x" * 500 + "…"
