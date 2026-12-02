"""Round 6 (C36): changing a ratified verdict names the whole path, the ratified decision included
where the verdict transitions need one. Round 7 (C32a): ratify of a trial that takes no verdict
gives propose's own fix."""

from __future__ import annotations

from nacra.core.ids import digest_json
from nacra.core.models import HarnessSpec, Outcome, OutcomeStatus, Trial, TrialSpec, TrialState, Verdict

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"


def _ratified(fx, verdict: Verdict) -> Trial:
    spec = TrialSpec(
        campaign="example",
        arm="model-a",
        task="hello",
        task_version="a" * 40,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    trial = Trial(
        id=TRIAL, spec=spec, key=spec.key(), launched_by=fx.alice, created_at=fx.now, updated_at=fx.now
    )
    return trial.model_copy(update={"verdict": verdict, "verdict_by": fx.alice})


def test_overturn_conflict_names_the_decision_path(cli, fx) -> None:
    cli.api.responses["trial_get"] = _ratified(fx, Verdict.GENUINE_PASS)
    shown = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_FAIL")
    assert shown.exit_code == 1 and "verdict_ratify" not in cli.api.names()
    fix = next(line for line in shown.stderr.splitlines() if line.strip().startswith("fix:"))
    steps = [
        "nacra decision propose '<why>' --scope campaign:example",
        "nacra decision ratify D-n",
        f"nacra verdict propose {TRIAL} GENUINE_FAIL --reason <why> --decision D-n",
        f"nacra verdict ratify {TRIAL} --verdict GENUINE_FAIL --decision D-n",
    ]
    positions = [fix.index(step) for step in steps]
    assert positions == sorted(positions), fix


def test_a_change_without_a_decision_and_one_not_allowed(cli, fx) -> None:
    cli.api.responses["trial_get"] = _ratified(fx, Verdict.GENUINE_PASS)
    stale = cli("verdict", "ratify", TRIAL, "--verdict", "STALE")
    assert f"propose STALE first (nacra verdict propose {TRIAL} STALE --reason <why>)" in stale.stderr
    assert "decision" not in stale.stderr.split("fix:")[1]
    cli.api.responses["trial_get"] = _ratified(fx, Verdict.VOID)
    refused = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert "a VOID verdict can only change to: PENDING" in refused.stderr


def _pending(fx, state: TrialState, *, ran: bool = False) -> Trial:
    trial = _ratified(fx, Verdict.PENDING).model_copy(update={"verdict_by": None, "state": state})
    if ran:
        outcome = Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0)
        trial = trial.model_copy(update={"outcome": outcome})
    return trial


def test_ratify_of_a_cancelled_trial_gives_the_propose_fix(cli, fx) -> None:
    """Round 7 (C32a): ratify of a trial cancelled before it produced an outcome said 'propose one
    first', which core.verdict.evidence then denies. It now says that the trial takes no verdict,
    with propose's own fix (re-apply the campaign); a GENUINE verdict for a trial that has not
    committed says it needs a committed outcome. Neither reaches the server."""
    cli.api.responses["trial_get"] = _pending(fx, TrialState.CANCELLED)
    shown = cli("verdict", "ratify", TRIAL, "--verdict", "VOID")
    assert shown.exit_code == 1 and "verdict_ratify" not in cli.api.names()
    assert "none can be made: it was cancelled before it produced an outcome" in shown.stderr
    fix = next(line for line in shown.stderr.splitlines() if line.strip().startswith("fix:"))
    assert "re-apply campaign example" in fix and "nacra campaign apply <campaign.yaml> --apply" in fix
    assert "propose one first" not in shown.stderr
    cli.api.responses["trial_get"] = _pending(fx, TrialState.FAILED)
    genuine = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert genuine.exit_code == 1 and "needs a committed outcome" in genuine.stderr
    assert f"nacra trials retry {TRIAL}" in genuine.stderr and "propose one first" not in genuine.stderr
    cli.api.responses["trial_get"] = _pending(fx, TrialState.RUNNING)  # still in progress
    running = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert running.exit_code == 1 and "it is running, and a GENUINE verdict needs" in running.stderr
    wait = f"wait until it commits, then propose (nacra verdict propose {TRIAL} GENUINE_PASS"
    assert wait in running.stderr
    # a committed trial with no proposal still needs one first
    cli.api.responses["trial_get"] = _pending(fx, TrialState.COMMITTED, ran=True)
    committed = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert committed.exit_code == 1 and "propose one first" in committed.stderr


def test_ratify_of_a_trial_stop_when_cancelled_says_the_task_is_decided(cli, fx) -> None:
    """Round 8 (C29): a trial that stop_when cancelled (a campaign.decided event lists it) is not
    told to re-apply the campaign, which would plan no trial of a decided task: the task is decided
    and its other trials carry the verdicts."""
    from nacra.core.models import Event

    decided = Event(
        seq=7,
        kind="campaign.decided",
        ts=fx.now,
        principal=fx.alice,
        campaign="example",
        data={"campaign": "example", "task": "hello", "qualified": True, "cancelled": [TRIAL]},
        hash=digest_json(7),
    )
    cli.api.responses["events_wait"] = _event_log(decided)
    cli.api.responses["trial_get"] = _pending(fx, TrialState.CANCELLED)
    shown = cli("verdict", "ratify", TRIAL, "--verdict", "VOID")
    assert shown.exit_code == 1 and "verdict_ratify" not in cli.api.names()
    fix = next(line for line in shown.stderr.splitlines() if line.strip().startswith("fix:"))
    assert "nothing to judge: task hello is decided by stop_when (campaign.decided, seq 7)" in fix
    assert "its other trials carry the verdicts" in fix
    assert "re-apply" not in fix and "campaign apply" not in fix
    assert cli.api.last("events_wait")["kinds"] == ["campaign.decided"]


def _event_log(*events):  # type: ignore[no-untyped-def]
    """A fake ``events_wait`` over ``events``: those of the asked kinds after ``since``, at most
    ``limit``, as the control plane pages them."""
    from nacra.core.api import EventPage

    def wait(**kw):  # type: ignore[no-untyped-def]
        since, kinds, limit = kw["arg0"], kw.get("kinds") or (), kw.get("limit", 200)
        found = [e for e in events if e.seq > since and (not kinds or e.kind in kinds)][:limit]
        return EventPage(events=found, next_seq=found[-1].seq if found else since, timed_out=not found)

    return wait


def _decided(fx, seq: int, cancelled: list[str]):  # type: ignore[no-untyped-def]
    from nacra.core.models import Event

    return Event(
        seq=seq,
        kind="campaign.decided",
        ts=fx.now,
        principal=fx.alice,
        campaign="example",
        data={"campaign": "example", "task": f"task-{seq}", "qualified": True, "cancelled": cancelled},
        hash=digest_json(seq),
    )


def test_ratify_finds_a_recent_decided_event_on_a_large_home(cli, fx) -> None:
    """Round 8 review: the decided-task lookup paged forward from the start of the log for at most
    40 pages of 500, so on a home with more than 20,000 campaign.decided events a recent one was
    never read and the fix fell back to 're-apply'. The log is now read newest first."""
    older = [_decided(fx, seq, [f"tr_other{seq}"]) for seq in range(1, 25_001)]
    mine = _decided(fx, 25_003, [TRIAL])
    cli.api.responses["events_wait"] = _event_log(*older, mine)
    cli.api.responses["trial_get"] = _pending(fx, TrialState.CANCELLED)
    shown = cli("verdict", "ratify", TRIAL, "--verdict", "VOID")
    assert shown.exit_code == 1
    fix = next(line for line in shown.stderr.splitlines() if line.strip().startswith("fix:"))
    assert "task task-25003 is decided by stop_when (campaign.decided, seq 25003)" in fix
    reads = [kw for name, kw in cli.api.calls if name == "events_wait"]
    assert len(reads) <= 80 and all(kw["kinds"] == ["campaign.decided"] for kw in reads)
    # an older one is still found, by reading further back
    cli.api.calls.clear()
    cli.api.responses["events_wait"] = _event_log(_decided(fx, 2, [TRIAL]), *older[2:])
    shown = cli("verdict", "ratify", TRIAL, "--verdict", "VOID")
    assert "(campaign.decided, seq 2)" in shown.stderr
