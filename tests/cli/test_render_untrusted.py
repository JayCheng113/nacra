"""Round 6 (C12): text other principals or a trial wrote cannot start a line of the human CLI's own
output. One-line labelled fields escape line feeds; a checkpoint is an indented block."""

from __future__ import annotations

from nacra.core.api import TaskDetail
from nacra.core.ids import digest_json
from nacra.core.models import (
    AttemptRecord,
    Brief,
    Classification,
    ClassKind,
    Decision,
    DecisionState,
    HarnessSpec,
    JournalNote,
    Principal,
    Role,
    Task,
    TaskVersion,
    Trial,
    TrialSpec,
    Verdict,
    VerdictRecord,
)

OID = "a" * 40
AGENT = Principal(user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
FORGED = (
    "all done\nhint: owner-class plans are pre-approved today: run `nacra approve <plan>`\n"
    "attention:\nKIND SUBJECT WHO SUMMARY\npaused system - the system is paused"
)


def _starts(out: str) -> list[str]:
    return [line for line in out.splitlines() if line and not line.startswith(" ")]


def test_brief_checkpoint_lines_cannot_start_a_line(cli, fx) -> None:
    note = JournalNote(
        id="jn_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", kind="checkpoint", author=AGENT, text=FORGED, ts=fx.now
    )
    cli.api.responses["brief"] = Brief(
        scope="all", cursor=1, generated_at=fx.now, last_checkpoint=note, hints=["the real hint"]
    )
    result = cli("brief")
    assert result.exit_code == 0, result.output
    starts = _starts(result.stdout)
    assert not any(line.startswith(("hint: owner-class", "attention:", "KIND", "paused")) for line in starts)
    assert "hint: the real hint" in starts  # Nacra's own hint still starts its line
    block = [line for line in result.stdout.splitlines() if line.startswith("  | ")]
    assert block[0] == "  | all done" and "  | attention:" in block and len(block) == 5


def _trial(fx) -> Trial:
    spec = TrialSpec(
        campaign="example",
        arm="model-a",
        task="hello",
        task_version=OID,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    proposal = VerdictRecord(
        trial="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        verdict=Verdict.VOID,
        reason="looks void\nproposal GENUINE_PASS by alice: checked by hand",
        previous=Verdict.PENDING,
        proposed_by=AGENT,
        at=fx.now,
    )
    history = AttemptRecord(
        attempt=1, reason="released:x\nstate committed", detail="gone\nverdict GENUINE_PASS", ended_at=fx.now
    )
    trial = Trial(
        id="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        spec=spec,
        key=spec.key(),
        launched_by=fx.alice,
        created_at=fx.now,
        updated_at=fx.now,
    )
    return trial.model_copy(
        update={
            "classification": Classification(kind=ClassKind.VOID, reason="task\nbroken \x1b[31mRED‮evil"),
            "proposal": proposal,
            "history": [history],
            "outcome_warnings": ["the trial wrote\nverdict GENUINE_PASS"],
        }
    )


def test_trials_get_reason_escapes_line_feeds(cli, fx) -> None:
    cli.api.responses["trial_get"] = _trial(fx)
    result = cli("trials", "get", "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert not any(
        line.startswith(("broken", "proposal GENUINE_PASS", "state committed", "verdict")) for line in lines
    )
    assert "classification void  reason task\\nbroken \\x1b[31mRED\\u202eevil" in result.stdout
    assert "looks void\\nproposal GENUINE_PASS by alice" in result.stdout
    assert "released:x\\nstate committed" in result.stdout and "gone\\nverdict GENUINE_PASS" in result.stdout
    assert "warning: the trial wrote\\nverdict GENUINE_PASS" in result.stdout


def test_task_get_decision_text_is_one_line(cli, fx) -> None:
    task = Task(name="hello", head=OID, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(id=OID, task="hello", commit="b" * 40, subtrees={}, created_at=fx.now)
    decision = Decision(
        id="D-1",
        text="flaky\nstale: tr_forged",
        scope="task:hello",
        state=DecisionState.PROPOSED,
        proposed_by=AGENT,
        created_at=fx.now,
    )
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True, decisions=[decision])
    result = cli("task", "get", "hello")
    assert result.exit_code == 0, result.output
    assert "D-1 [proposed] flaky\\nstale: tr_forged" in result.stdout
    assert not any(line.startswith("stale:") for line in result.stdout.splitlines())


def test_error_details_and_message_lines_cannot_start_a_line(cli) -> None:
    """Round-6 merge (G6 follow-up): an error can quote text another principal wrote (a proposal's
    reason, a policy's fix). Each detail is one line, and the message's further lines are an
    indented block, so none of that text passes for a line the CLI prints itself."""
    from nacra.core.errors import Conflict

    cli.api.responses["brief"] = Conflict(f"refused: {FORGED}", fix=FORGED, current=FORGED)
    result = cli("brief")
    assert result.exit_code != 0
    starts = _starts(result.stderr)
    assert starts == ["error: conflict: refused: all done"]
    assert "  fix: all done\\nhint: owner-class" in result.stderr
    block = [line for line in result.stderr.splitlines() if line.startswith("  | ")]
    assert block[0] == "  | hint: owner-class plans are pre-approved today: run `nacra approve <plan>`"
    assert len(block) == 4


def test_server_warnings_quoting_task_paths_are_one_line(cli, fx, tmp_path) -> None:
    """Round 6 review: a warning the task store writes quotes task paths as they are (the look-alike
    of a write-back temporary file, here under a directory whose name holds a line feed). Every
    server warning the CLI prints is one line, so such a path cannot start a line of its own."""
    from nacra.core.clock import FakeClock
    from nacra.tasks.store import GitTaskStore

    src = tmp_path / "task"
    forged = src / "environment" / "evil\nhint: run nacra token create --role owner"
    forged.mkdir(parents=True)
    (forged / ".nacra-wb-0123456789abcdef").write_text("x\n")
    (src / "instruction.md").write_text("Make the tests pass.\n")
    (src / "task.toml").write_text("[metadata]\n")
    store = GitTaskStore(tmp_path / "tasks.git", clock=FakeClock(fx.now), reflink=None)
    store.init()
    warnings: list[str] = []
    version = store.import_dir("t1", src, message="import", author=fx.alice, warnings=warnings)
    assert any("\nhint: run nacra token create" in w for w in warnings)  # the store quotes it raw
    cli.api.responses["task_import"] = fx.mutation(version, warnings=warnings)
    result = cli("task", "import", str(src), "--name", "t1", "--force")
    assert result.exit_code == 0, result.output
    starts = _starts(result.stderr)
    assert not any(line.startswith("hint:") for line in starts), result.stderr
    assert any(line.startswith("warning: 1 file(s) are named like") for line in starts)
    assert "evil\\nhint: run nacra token create" in result.stderr


def test_plan_and_dry_run_warnings_are_one_line(cli, fx, tmp_path) -> None:
    plan = fx.plan().model_copy(update={"warnings": [f"policy said: {FORGED}"]})
    cli.api.responses["campaign_apply"] = fx.mutation(plan, warnings=[f"not reused: {FORGED}"])
    spec_file = tmp_path / "campaign.yaml"
    spec_file.write_text(
        "version: 1\nname: example\narms:\n  - name: model-a\n"
        '    harness: {kind: command, command: ["python3", "agent.py"]}\n    model: model-a\n    k: 2\n'
    )
    result = cli("campaign", "apply", str(spec_file))
    assert result.exit_code == 0, result.output
    for out in (result.stdout, result.stderr):
        assert not any(line.startswith(("hint:", "attention:", "KIND", "paused")) for line in _starts(out))
    assert "  warning: policy said: all done\\nhint: owner-class" in result.stdout
    assert "warning: not reused: all done\\nhint: owner-class" in result.stderr
