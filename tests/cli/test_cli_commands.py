"""Control-plane commands: arguments, derived op_ids, the campaign apply flow, output and errors."""

from __future__ import annotations

import base64
import json
import stat
from datetime import timedelta
from pathlib import Path

import pytest

from nacra.core.api import EventPage, Health, QueryResult, RolloutChunk, TaskDetail
from nacra.core.errors import CampaignControlled, LeaseLost, PolicyDenied
from nacra.core.ids import digest_json, make_op_id
from nacra.core.models import (
    ApprovalClass,
    Brief,
    CredentialSource,
    Decision,
    DecisionState,
    HarnessSpec,
    Host,
    HostPlacement,
    HostState,
    LeaseKind,
    Outcome,
    OutcomeStatus,
    PlacementExplanation,
    Policy,
    PolicyHook,
    Principal,
    Role,
    Task,
    TaskSubtree,
    TaskVersion,
    Trial,
    TrialSpec,
    TrialState,
    Verdict,
    VerdictRecord,
    Workspace,
)

OID = "a" * 40
TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
SPEC = """\
version: 1
name: example
arms:
  - name: model-a
    harness: {kind: command, command: ["python3", "agent.py"]}
    model: model-a
    k: 2
"""


def op_of(cli, name: str) -> str:
    return cli.api.last(name)["op_id"]


@pytest.fixture
def spec_file(tmp_path: Path) -> Path:
    path = tmp_path / "campaign.yaml"
    path.write_text(SPEC)
    return path


def make_trial(fx, proposal: VerdictRecord | None = None) -> Trial:
    spec = TrialSpec(
        campaign="example",
        arm="model-a",
        task="hello",
        task_version=OID,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    return Trial(
        id=TRIAL,
        spec=spec,
        key=spec.key(),
        launched_by=fx.alice,
        proposal=proposal,
        created_at=fx.now,
        updated_at=fx.now,
    )


# ===================================================================================== tasks


def test_task_import_op_id_follows_directory_content(cli, fx, tmp_path: Path) -> None:
    task_dir = tmp_path / "hello"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Say hello.")
    version = TaskVersion(id=OID, task="hello", commit="b" * 40, subtrees={}, created_at=fx.now)
    cli.api.responses["task_import"] = fx.mutation(version)

    first = cli("task", "import", str(task_dir), "--label", "suite=toy")
    assert first.exit_code == 0, first.output
    call = cli.api.last("task_import")
    assert (call["arg0"], call["arg1"], call["labels"]) == (
        "hello",
        str(task_dir.resolve()),
        {"suite": "toy"},
    )
    op1 = call["op_id"]
    assert op1.startswith("task.import:")
    cli("task", "import", str(task_dir), "--label", "suite=toy")
    assert op_of(cli, "task_import") == op1
    (task_dir / "instruction.md").write_text("Say hello twice.")
    cli("task", "import", str(task_dir), "--label", "suite=toy")
    assert op_of(cli, "task_import") != op1
    assert "imported hello" in first.stdout


def test_task_import_reimport_after_a_move_is_a_new_request(cli, fx, tmp_path: Path) -> None:
    """The server reports a recorded import stale once the head moved (content A, then B, then A
    again); the command re-imports under a fresh op_id instead of printing A's old result."""
    from nacra.core.errors import OpIdReused

    task_dir = tmp_path / "hello"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Say hello.")
    version = TaskVersion(id=OID, task="hello", commit="b" * 40, subtrees={}, created_at=fx.now)
    used: list[str] = []

    def task_import(*args, **kw):
        if kw["op_id"] in used:
            raise OpIdReused(kw["op_id"], "stale", stale="the head of task 'hello' moved since this import")
        used.append(kw["op_id"])
        return fx.mutation(version, op_id=kw["op_id"])

    cli.api.responses["task_import"] = task_import
    first = cli("task", "import", str(task_dir))
    again = cli("task", "import", str(task_dir))
    assert first.exit_code == 0 and again.exit_code == 0, again.output
    keys = [kw["op_id"] for name, kw in cli.api.calls if name == "task_import"]
    assert len(keys) == 3 and keys[0] == keys[1] != keys[2]  # re-keyed once, on the event head
    assert "imported hello" in again.stdout
    # a replay that still holds: the head already is that version, which is what was asked for
    cli.api.responses["task_import"] = fx.mutation(version, replayed=True)
    replay = cli("task", "import", str(task_dir))
    assert (
        replay.exit_code == 0
        and f"replayed: the head of hello is already version {OID} (head commit" in replay.stdout
    )


def test_task_import_resent_after_another_users_import_is_not_re_keyed(cli, fx, tmp_path: Path) -> None:
    """Running the same import again after someone else moved the head (the server's conflict, not a
    stale op_id) shows the conflict and its fix, and never imports again under a fresh op_id."""
    from nacra.core.errors import Conflict

    task_dir = tmp_path / "hello"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Say hello.")

    def task_import(*args, **kw):
        raise Conflict(
            "this import of 'hello' was applied and carol has moved its head since",
            current="c" * 40,
            moved_by="carol",
            reason="task_moved",
            fix="read `nacra task get hello` first; to replace that version anyway, import again with "
            "if_base=<head commit> (CLI --if-base cccccccccccc)",
        )

    cli.api.responses["task_import"] = task_import
    result = cli("task", "import", str(task_dir))
    assert result.exit_code != 0 and "carol has moved its head" in result.output
    assert "--if-base cccccccccccc" in result.output
    assert len([1 for name, _ in cli.api.calls if name == "task_import"]) == 1


def test_task_import_if_base_accepts_the_short_head_and_force(cli, fx, tmp_path: Path) -> None:
    task_dir = tmp_path / "hello"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Say hello.")
    head = "b" * 12 + "c" * 28
    task = Task(name="hello", head=OID, head_commit=head, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(id=OID, task="hello", commit=head, subtrees={}, created_at=fx.now)
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True)
    cli.api.responses["task_import"] = fx.mutation(version)

    shown = cli("task", "import", str(task_dir), "--if-base", head[:12])
    assert shown.exit_code == 0, shown.output
    call = cli.api.last("task_import")
    assert (call["if_base"], call["force"]) == (head, False)
    assert head in shown.stdout  # the full commit, usable as the next --if-base

    wrong = cli("task", "import", str(task_dir), "--if-base", "dddddddddddd")
    assert wrong.exit_code == 1 and head in wrong.output
    cli("task", "import", str(task_dir), "--force")
    assert (cli.api.last("task_import")["if_base"], cli.api.last("task_import")["force"]) == (None, True)


def test_task_get_and_labels(cli, fx) -> None:
    task = Task(name="hello", head=OID, labels={"suite": "toy"}, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(
        id=OID,
        task="hello",
        commit="b" * 40,
        subtrees={TaskSubtree.TESTS: "c" * 40},
        labels={"timing": "sensitive"},
        created_at=fx.now,
    )
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True, stale=[TRIAL])
    shown = cli("task", "get", "hello")
    assert "(head)" in shown.stdout and "stale: " + TRIAL in shown.stdout
    assert "evidence: the first" not in shown.stdout
    cli.api.responses["task_get"] = TaskDetail(
        task=task, version=version, is_head=True, evidence_total=2500, truncated=True
    )
    assert "evidence: the first 0 of 2500 committed trials" in cli("task", "get", "hello").stdout
    labels = cli("task", "labels", "hello")
    assert labels.stdout.splitlines() == ["suite=toy", "timing=sensitive"]


def test_task_get_names_the_commit_if_base_takes(cli, fx) -> None:
    """After a revert the head version names the head commit; the first commit is labelled apart."""
    task = Task(name="hello", head=OID, head_commit="b" * 40, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(
        id=OID, task="hello", commit="b" * 40, first_commit="d" * 40, subtrees={}, created_at=fx.now
    )
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True)
    lines = cli("task", "get", "hello").stdout.splitlines()
    assert lines[0].endswith("commit " + "b" * 40 + "  (the head commit: --if-base takes it)")
    assert lines[1] == "first commit: " + "d" * 40 + " (this tree first appeared there)"
    old = version.model_copy(update={"commit": "e" * 40, "first_commit": "e" * 40})
    cli.api.responses["task_get"] = TaskDetail(task=task, version=old, is_head=False)
    lines = cli("task", "get", "hello", "--version", OID).stdout.splitlines()
    assert "--if-base" not in lines[0] and lines[1] == "head commit: " + "b" * 40 + " (--if-base takes it)"


def test_ws_open_commit_close(cli, fx) -> None:
    task = Task(name="hello", head=OID, head_commit="b" * 40, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(id=OID, task="hello", commit="b" * 40, subtrees={}, created_at=fx.now)
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True)
    ws = Workspace(
        id="ws_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        task="hello",
        base_commit="b" * 40,
        base_version=OID,
        path="/home/u/.nacra/ws/ws_1",
        holder=fx.alice,
        lease_id="ls_1",
        opened_at=fx.now,
    )
    cli.api.responses["workspace_open"] = fx.mutation(ws)
    opened = cli("ws", "open", "hello")
    assert "base_commit: " + "b" * 40 in opened.stdout
    assert op_of(cli, "workspace_open") == make_op_id("workspace.open", "hello", "b" * 40, 11)
    cli.api.responses["workspace_close"] = fx.mutation(None)
    assert cli("ws", "close", ws.id).exit_code == 0
    assert op_of(cli, "workspace_close") == make_op_id("workspace.close", ws.id)


def _ws_fixture(cli, fx, *, base: str, head: str):
    from nacra.core.api import WorkspaceInfo

    task = Task(name="hello", head=OID, head_commit=head, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(id=OID, task="hello", commit=head, subtrees={}, created_at=fx.now)
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True)
    ws = Workspace(
        id="ws_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        task="hello",
        base_commit=base,
        base_version=OID,
        path="/home/u/.nacra/ws/ws_1",
        holder=fx.alice,
        lease_id="ls_1",
        opened_at=fx.now,
    )
    cli.api.responses["workspace_list"] = [WorkspaceInfo(workspace=ws, lease="active")]
    return ws


def test_ws_commit_accepts_the_short_ids_the_cli_prints(cli, fx) -> None:
    from nacra.core.models import WorkspaceCommit

    head = "b" * 12 + "1" * 28
    new_head = "c" * 40
    ws = _ws_fixture(cli, fx, base=head, head=head)
    commit = WorkspaceCommit(
        workspace=ws.id,
        task="hello",
        commit=new_head,
        version="d" * 40,
        previous_version=OID,
        changed=[TaskSubtree.TESTS],
    )
    cli.api.responses["workspace_commit"] = fx.mutation(commit)
    shown = cli("ws", "commit", ws.id, "-m", "harder tests", "--if-base", head[:12])
    assert shown.exit_code == 0, shown.output
    call = cli.api.last("workspace_commit")
    assert call["arg2"] == head
    assert call["op_id"] == make_op_id("workspace.commit", ws.id, head, "harder tests", head)
    assert new_head in shown.stdout  # the full new head, for the next --if-base

    unknown = cli("ws", "commit", ws.id, "-m", "x", "--if-base", "eeeeeeeeeeee")
    assert unknown.exit_code == 1 and head in unknown.output

    noop = commit.model_copy(update={"commit": head, "version": OID, "changed": []})
    cli.api.responses["workspace_commit"] = fx.mutation(noop)
    assert "nothing to commit" in cli("ws", "commit", ws.id, "-m", "x", "--if-base", head).stdout

    landed = commit.model_copy(update={"already_landed": True})  # an earlier request committed it
    cli.api.responses["workspace_commit"] = fx.mutation(landed)
    shown = cli("ws", "commit", ws.id, "-m", "again", "--if-base", head)
    assert (
        shown.exit_code == 0
        and f"already committed: the head is this workspace's commit {new_head}" in shown.stdout
    )
    assert "not recorded" in shown.stdout and "changed:" not in shown.stdout


def test_ws_list_and_rebase(cli, fx) -> None:
    from nacra.core.models import UnmergedPath, WorkspaceRebase

    head = "f" * 40
    ws = _ws_fixture(cli, fx, base="b" * 40, head=head)
    listed = cli("ws", "list")
    assert ws.id in listed.stdout and "active" in listed.stdout
    moved = ws.model_copy(update={"base_commit": head})
    rebase = WorkspaceRebase(workspace=moved, clean=False, conflicts=["tests/test.sh"])
    cli.api.responses["workspace_rebase"] = fx.mutation(rebase)
    shown = cli("ws", "rebase", ws.id)
    assert shown.exit_code == 0, shown.output
    assert op_of(cli, "workspace_rebase") == make_op_id("workspace.rebase", ws.id, head)
    assert "tests/test.sh" in shown.stdout and f"--if-base {head}" in shown.stdout
    assert "kept your version" not in shown.stdout
    # paths git cannot mark keep the workspace's version: the output names them and their kind
    binary = WorkspaceRebase(
        workspace=moved, clean=False, unmerged=[UnmergedPath(path="environment/blob.bin", kind="binary")]
    )
    cli.api.responses["workspace_rebase"] = fx.mutation(binary)
    shown = cli("ws", "rebase", ws.id)
    assert "conflict markers" not in shown.stdout
    assert (
        f"kept your version (the head's is in commit {head}): environment/blob.bin (binary)" in shown.stdout
    )


# ================================================================================= campaigns


def test_campaign_apply_is_a_dry_run_by_default(cli, fx, spec_file: Path) -> None:
    cli.api.responses["campaign_apply"] = fx.mutation(fx.plan())
    result = cli("campaign", "apply", str(spec_file))
    assert result.exit_code == 0, result.output
    assert cli.api.names() == ["campaign_apply"]
    call = cli.api.last("campaign_apply")
    assert call["dry_run"] is True and call["op_id"].startswith("campaign.plan:")
    assert "create 2" in result.stdout and "dry run" in result.stdout
    cli("campaign", "apply", str(spec_file))
    assert op_of(cli, "campaign_apply") == call["op_id"]  # same plan window -> same op_id
    # R4-NC-10 (C25): the per-arm line names the tasks the new trials run, not only a count
    assert "+ model-a: 2 trial(s) of 1 task(s): hello" in result.stdout


def test_campaign_apply_flow_under_the_controller_lease(cli, fx, spec_file: Path) -> None:
    plan = fx.plan()
    cli.api.responses.update(
        campaign_apply=lambda **kw: fx.mutation(plan.model_copy(update={"applied": not kw["dry_run"]})),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0, result.output
    assert cli.api.names() == ["campaign_apply", "controller_acquire", "campaign_apply", "controller_release"]
    acquire = cli.api.last("controller_acquire")
    assert acquire["op_id"] == make_op_id("controller.acquire", "example", plan.id)
    applied = cli.api.last("campaign_apply")
    assert applied["dry_run"] is False and applied["plan_id"] == plan.id
    assert applied["op_id"].startswith("campaign.apply:")
    assert cli.api.last("controller_release")["arg1"] == fx.lease().id
    assert "applied plan" in result.stdout


def test_a_controller_release_failure_after_apply_is_shown_escaped(cli, fx, spec_file: Path) -> None:
    """R5 review: the warning that the controller lease could not be released printed the server's
    error text raw (typer.echo); it goes through the escaping echo like every other line."""
    from nacra.core.errors import Conflict

    plan = fx.plan()
    cli.api.responses.update(
        campaign_apply=lambda **kw: fx.mutation(plan.model_copy(update={"applied": not kw["dry_run"]})),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=Conflict("held by \x1b]0;owned\x07mallory"),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0, result.output
    assert "warning: could not release the controller lease: conflict: held by \\x1b]0;owned\\x07mallory" in (
        result.stderr
    )
    assert "\x1b" not in result.stderr


def test_apply_reuse_note(cli, fx, spec_file: Path) -> None:
    """--apply right after the dry run reuses its plan and says so; only a repeated dry run says it
    replayed the stored result; both give the plan's age (R3 C42)."""
    from nacra.core.clock import utcnow

    plan = fx.plan().model_copy(update={"created_at": utcnow() - timedelta(seconds=90)})
    cli.api.responses.update(
        campaign_apply=lambda **kw: fx.mutation(
            plan.model_copy(update={"applied": not kw["dry_run"]}), replayed=kw["dry_run"]
        ),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    applied = cli("campaign", "apply", str(spec_file), "--apply")
    assert applied.exit_code == 0, applied.output
    assert f"using plan {plan.id} from the dry run made at " in applied.stderr
    assert "(9" in applied.stderr and " s ago)" in applied.stderr
    assert "replayed" not in applied.stderr
    again = cli("campaign", "apply", str(spec_file))
    assert again.exit_code == 0, again.output
    assert "note: replayed the stored result of op_id x:y: plan " in again.stderr
    assert "from the dry run made at " in again.stderr and " s ago)" in again.stderr
    plan = plan.model_copy(update={"created_at": utcnow() - timedelta(minutes=50)})
    old = cli("campaign", "apply", str(spec_file))
    assert "(50 min ago)" in old.stderr


def test_campaign_apply_after_a_task_edit_plans_afresh(cli, fx, spec_file: Path) -> None:
    from nacra.core.errors import OpIdReused

    old = fx.plan()
    fresh = old.model_copy(update={"id": "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D"})
    moved = OpIdReused("campaign.plan:x", "stale", stale="task 'hello' moved since the plan was made")
    dry_runs = iter([moved, fx.mutation(fresh)])

    def campaign_apply(**kw):
        if not kw["dry_run"]:
            return fx.mutation(fresh.model_copy(update={"applied": True}))
        item = next(dry_runs)
        if isinstance(item, BaseException):
            raise item
        return item

    cli.api.responses.update(
        campaign_apply=campaign_apply,
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0, result.output
    first, second, applied = [kw for name, kw in cli.api.calls if name == "campaign_apply"]
    assert first["dry_run"] and second["dry_run"] and second["op_id"] != first["op_id"]  # re-keyed
    assert applied["plan_id"] == fresh.id  # the fresh plan, never the one made before the edit


def test_campaign_apply_owner_class_plan_needs_approval(cli, fx, spec_file: Path) -> None:
    cli.api.responses["campaign_apply"] = fx.mutation(fx.plan(approval=ApprovalClass.OWNER))
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 4
    assert "nacra approve pl_" in result.stdout and "--plan pl_" in result.stdout
    assert cli.api.names() == ["campaign_apply"]


def test_campaign_apply_with_an_approved_plan_skips_planning(cli, fx, spec_file: Path) -> None:
    cli.api.responses.update(
        campaign_apply=fx.mutation(fx.plan()),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply", "--plan", "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    assert result.exit_code == 0, result.output
    assert cli.api.names() == ["controller_acquire", "campaign_apply", "controller_release"]


def _applied_status(fx, spec_hash: str):
    from nacra.core.models import CampaignSpec, CampaignStatus

    return CampaignStatus(
        name="example",
        spec=CampaignSpec.model_validate(
            {"name": "example", "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}]}
        ),
        spec_hash=spec_hash,
        created_by=fx.alice,
        created_at=fx.now,
        updated_at=fx.now,
    )


def test_campaign_apply_nothing_to_do(cli, fx, spec_file: Path) -> None:
    plan = fx.plan(create=0)
    cli.api.responses.update(
        campaign_apply=fx.mutation(plan), campaign_get=_applied_status(fx, plan.spec_hash)
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0 and "nothing to apply: the applied spec is the same" in result.stdout
    assert cli.api.names() == ["campaign_apply", "campaign_get"]


@pytest.mark.parametrize("applied", ["other spec", None])
def test_campaign_apply_of_a_spec_only_change_stores_the_spec(cli, fx, spec_file: Path, applied) -> None:
    """A plan that creates and cancels no trial still applies a changed spec (a raised budget, new
    params, bindings, members or priority), and a first apply of a campaign with no trial."""
    from nacra.core.errors import NotFound

    plan = fx.plan(create=0)
    cli.api.responses.update(
        campaign_apply=fx.mutation(plan),
        campaign_get=NotFound("campaign", "example")
        if applied is None
        else _applied_status(fx, digest_json(applied)),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0, result.output
    names = cli.api.names()
    assert names == [
        "campaign_apply",
        "campaign_get",
        "controller_acquire",
        "campaign_apply",
        "controller_release",
    ]
    assert cli.api.last("campaign_apply")["dry_run"] is False
    assert cli.api.last("campaign_apply")["plan_id"] == plan.id
    assert f"applied plan {plan.id}: spec updated (no trials created or cancelled)" in result.stdout


def test_campaign_apply_when_another_session_controls(cli, fx, spec_file: Path) -> None:
    cli.api.responses.update(
        campaign_apply=fx.mutation(fx.plan()),
        controller_acquire=CampaignControlled("example", "bob/codex:ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 1
    assert "error: campaign_controlled" in result.stderr and "holder: bob/codex:ses_" in result.stderr
    assert cli.api.names() == ["campaign_apply", "controller_acquire"]


def test_campaign_apply_release_failure_is_only_a_warning(cli, fx, spec_file: Path) -> None:
    cli.api.responses.update(
        campaign_apply=fx.mutation(fx.plan()),
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=LeaseLost("ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 0
    assert "could not release" in result.stderr


def test_invalid_spec_file(cli, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\narms: []\n")
    result = cli("campaign", "apply", str(bad))
    assert result.exit_code == 1 and "error: invalid" in result.stderr and "arms" in result.stderr


# ============================================================================ trials, verdicts


def test_trials_cancel_op_id_ignores_id_order(cli, fx) -> None:
    cli.api.responses["trial_cancel"] = lambda **kw: fx.mutation(list(kw["arg0"]))
    cli("trials", "cancel", "tr_b", "tr_a", "--reason", "duplicate")
    first = op_of(cli, "trial_cancel")
    result = cli("trials", "cancel", "tr_a", "tr_b", "--reason", "duplicate")
    assert op_of(cli, "trial_cancel") == first == make_op_id("trial.cancel", ["tr_a", "tr_b"], "duplicate")
    assert "cancelled 2 trial(s)" in result.stdout


def test_trials_cancel_of_ended_trials_warns_and_exits_1(cli, fx) -> None:
    warning = "skipped 1 trial(s) that already ended, nothing to cancel: tr_a (committed)"
    cli.api.responses["trial_cancel"] = fx.mutation([], warnings=[warning])
    result = cli("trials", "cancel", "tr_a", "--reason", "duplicate")
    assert result.exit_code == 1
    assert "cancelled 0 trial(s)" in result.stdout and "tr_a (committed)" in result.stderr


def test_trials_retry_twice_retries_twice(cli, fx) -> None:
    """The server reports a recorded retry stale once the trial failed again; the command then
    re-keys on the event head instead of printing the old result."""
    from nacra.core.errors import OpIdReused

    used: list[str] = []

    def trial_retry(**kw):
        if kw["op_id"] in used:
            raise OpIdReused(kw["op_id"], "stale", stale=f"trial(s) {TRIAL} (failed) can be retried again")
        used.append(kw["op_id"])
        return fx.mutation([TRIAL], op_id=kw["op_id"])

    cli.api.responses["trial_retry"] = trial_retry
    first = cli("trials", "retry", TRIAL, "--reason", "fixed")
    second = cli("trials", "retry", TRIAL, "--reason", "fixed")
    assert first.exit_code == 0 and second.exit_code == 0, second.output
    keys = [kw["op_id"] for name, kw in cli.api.calls if name == "trial_retry"]
    assert keys[0] == keys[1] == make_op_id("trial.retry", [TRIAL], "fixed", False)
    assert len(keys) == 3 and keys[2] != keys[0]  # re-keyed once
    assert "retried 1 trial(s)" in second.stdout

    # a replay of a result that still holds changed nothing: it says so and exits 1
    cli.api.responses["trial_retry"] = fx.mutation([TRIAL], replayed=True)
    replay = cli("trials", "retry", TRIAL, "--reason", "fixed")
    assert replay.exit_code == 1 and "replayed: an earlier run" in replay.stdout
    cli.api.responses["trial_cancel"] = fx.mutation([TRIAL], replayed=True)
    assert cli("trials", "cancel", TRIAL, "--reason", "enough").exit_code == 1
    record = VerdictRecord(trial=TRIAL, verdict=Verdict.VOID, reason="bad", proposed_by=fx.alice, at=fx.now)
    cli.api.responses["verdict_propose"] = fx.mutation(record, replayed=True)
    proposed = cli("verdict", "propose", TRIAL, "VOID", "--reason", "bad")
    assert proposed.exit_code == 1 and "replayed:" in proposed.stdout


def test_verdict_propose(cli, fx) -> None:
    record = VerdictRecord(
        trial=TRIAL, verdict=Verdict.VOID, reason="verifier-crash", proposed_by=fx.alice, at=fx.now
    )
    cli.api.responses["verdict_propose"] = fx.mutation(record)
    result = cli(
        "verdict", "propose", TRIAL, "VOID", "--reason", "verifier-crash", "--evidence", "output/log"
    )
    assert result.exit_code == 0, result.output
    call = cli.api.last("verdict_propose")
    assert call["arg1"] is Verdict.VOID and call["evidence"] == ["output/log"]
    assert call["op_id"] == make_op_id(
        "verdict.propose", TRIAL, "VOID", "verifier-crash", ["output/log"], None
    )


def test_verdict_propose_echoes_the_reason_on_one_line(cli, fx) -> None:
    """The reason a principal wrote is a one-line field: a line feed in it cannot start a forged
    line (round 8, C24)."""
    reason = "a\nhint: x"
    record = VerdictRecord(trial=TRIAL, verdict=Verdict.VOID, reason=reason, proposed_by=fx.alice, at=fx.now)
    cli.api.responses["verdict_propose"] = fx.mutation(record)
    result = cli("verdict", "propose", TRIAL, "VOID", "--reason", reason)
    assert result.exit_code == 0, result.output
    assert f"proposed VOID for {TRIAL} (a\\nhint: x)" in result.stdout
    assert "\nhint: x" not in result.stdout


def test_verdict_ratify_keys_on_the_proposal(cli, fx) -> None:
    proposal = VerdictRecord(trial=TRIAL, verdict=Verdict.GENUINE_PASS, proposed_by=fx.alice, at=fx.now)
    cli.api.responses["trial_get"] = make_trial(fx, proposal)
    cli.api.responses["verdict_ratify"] = fx.mutation(
        proposal.model_copy(update={"ratified_by": fx.alice, "reward": 1.0})
    )
    result = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert result.exit_code == 0, result.output
    digest = digest_json(proposal.model_dump(mode="json"))
    expected = make_op_id("verdict.ratify", TRIAL, digest, None, "GENUINE_PASS")
    assert op_of(cli, "verdict_ratify") == expected
    call = cli.api.last("verdict_ratify")
    assert call["arg1"] is Verdict.GENUINE_PASS and call["proposal"] == digest  # pinned to what was read
    assert "reward 1.0" in result.stdout

    # a committed trial: one still queued says it needs a committed outcome first (round 7, C32)
    committed = Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0)
    cli.api.responses["trial_get"] = make_trial(fx, None).model_copy(
        update={"state": TrialState.COMMITTED, "outcome": committed}
    )
    missing = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert missing.exit_code == 1 and "no verdict proposal" in missing.stderr
    # the refusal names the next step (R4 C24)
    first = f"fix: propose one first (nacra verdict propose {TRIAL} <VERDICT> --reason <why>)"
    assert first in missing.stderr


def test_verdict_ratify_without_verdict_shows_the_proposal(cli, fx) -> None:
    proposal = VerdictRecord(
        trial=TRIAL, verdict=Verdict.VOID, reason="verifier-broken", proposed_by=fx.alice, at=fx.now
    )
    cli.api.responses["trial_get"] = make_trial(fx, proposal)
    result = cli("verdict", "ratify", TRIAL)  # stdin is not a terminal: no prompt
    assert result.exit_code == 1
    assert "open proposal: VOID" in result.stderr and "verifier-broken" in result.stderr
    assert "--verdict VOID" in result.stderr
    assert "verdict_ratify" not in cli.api.names()


def test_verdict_ratify_on_a_pending_proposal_says_propose_first(cli, fx) -> None:
    proposal = VerdictRecord(trial=TRIAL, verdict=Verdict.PENDING, proposed_by=fx.alice, at=fx.now)
    cli.api.responses["trial_get"] = make_trial(fx, proposal)
    for args in ((), ("--verdict", "PENDING"), ("--verdict", "GENUINE_FAIL")):
        result = cli("verdict", "ratify", TRIAL, *args)
        assert result.exit_code == 1, result.output
        assert "is PENDING (no verdict yet): propose a verdict first" in result.stderr
        assert (
            f"nacra verdict propose {TRIAL} <VERDICT> --reason <why> --supersedes PENDING" in result.stderr
        )
        assert "--verdict PENDING to ratify" not in result.stderr
    assert "verdict_ratify" not in cli.api.names()  # refused before the server is asked


def test_verdict_propose_supersedes(cli, fx) -> None:
    record = VerdictRecord(trial=TRIAL, verdict=Verdict.GENUINE_PASS, proposed_by=fx.alice, at=fx.now)
    cli.api.responses["verdict_propose"] = fx.mutation(record)
    result = cli("verdict", "propose", TRIAL, "GENUINE_PASS", "--supersedes", "VOID")
    assert result.exit_code == 0, result.output
    call = cli.api.last("verdict_propose")
    assert call["supersedes"] is Verdict.VOID
    assert call["op_id"] == make_op_id("verdict.propose", TRIAL, "GENUINE_PASS", None, [], None, "VOID")


def test_policy_denied_shows_rule_and_fix(cli) -> None:
    cli.api.responses["verdict_propose"] = PolicyDenied(
        rule="core.verdict.decision", fix="ratify a decision first"
    )
    result = cli("verdict", "propose", TRIAL, "GENUINE_FAIL")
    assert result.exit_code == 1
    assert "error: policy_denied" in result.stderr
    assert "rule: core.verdict.decision" in result.stderr and "fix: ratify a decision first" in result.stderr


def test_trials_list_and_get(cli, fx) -> None:
    trial = make_trial(fx)
    cli.api.responses.update(trial_list=[trial], trial_get=trial)
    listed = cli("trials", "list", "--campaign", "example", "--verdict", "PENDING")
    assert TRIAL in listed.stdout
    assert cli.api.last("trial_list")["verdict"] is Verdict.PENDING
    shown = cli("--json", "trials", "get", TRIAL)
    assert json.loads(shown.stdout)["id"] == TRIAL


def test_trials_list_reports_truncation(cli, fx) -> None:
    """A full page says how to continue; --json has the same {trials, truncated, next_after} shape as
    the MCP trial_list (R3 C39)."""
    trials = [make_trial(fx).model_copy(update={"id": f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0{c}"}) for c in "CDEFG"]

    def page(**kw):  # creation order after ``after``, at most ``limit`` (a server capping at 3)
        start = 0 if kw["after"] is None else [t.id for t in trials].index(kw["after"]) + 1
        return trials[start : start + min(kw["limit"], 3)]

    cli.api.responses["trial_list"] = page
    two = cli("trials", "list", "--limit", "2")
    assert two.exit_code == 0 and trials[1].id in two.stdout and trials[2].id not in two.stdout
    assert f"more trials match: continue with --after {trials[1].id}" in two.stderr
    data = json.loads(cli("--json", "trials", "list", "--limit", "2").stdout)
    assert [t["id"] for t in data["trials"]] == [trials[0].id, trials[1].id]
    assert (data["truncated"], data["next_after"]) == (True, trials[1].id)
    capped = json.loads(cli("--json", "trials", "list", "--limit", "50").stdout)  # the server cut it
    assert len(capped["trials"]) == 3 and (capped["truncated"], capped["next_after"]) == (True, trials[2].id)
    last = json.loads(cli("--json", "trials", "list", "--after", trials[2].id).stdout)
    assert [t["id"] for t in last["trials"]] == [trials[3].id, trials[4].id]
    assert (last["truncated"], last["next_after"]) == (False, None)
    tail = cli("trials", "list", "--after", trials[2].id)
    assert "more trials match" not in tail.stderr


def test_trials_get_shows_the_release_detail_of_each_attempt(cli, fx) -> None:
    from nacra.core.models import AttemptRecord

    record = AttemptRecord(
        attempt=1,
        reason="released:stage-refused",
        detail="task archive member 'a\\\\b' has an unsafe path",
        ended_at=fx.now,
    )
    cli.api.responses["trial_get"] = make_trial(fx).model_copy(update={"history": [record]})
    shown = cli("trials", "get", TRIAL)
    assert "released:stage-refused" in shown.stdout and "unsafe path" in shown.stdout


def test_trials_get_separates_counted_attempts_from_host_local_releases(cli, fx) -> None:
    from datetime import timedelta

    trial = make_trial(fx).model_copy(
        update={
            "attempt": 3,
            "attempt_base": 2,
            "not_before": fx.now + timedelta(seconds=30),
            "avoid": {"h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C": fx.now + timedelta(seconds=600)},
        }
    )
    cli.api.responses["trial_get"] = trial
    out = cli("trials", "get", TRIAL).stdout
    assert f"attempt 3 (1 of max_attempts {trial.spec.max_attempts} counted; 2 not counted" in out
    assert "backed off until" in out and "kept off host h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C" in out


def test_trials_get_shows_outcome_warnings(cli, fx) -> None:
    warned = make_trial(fx).model_copy(
        update={"outcome_warnings": [f"{TRIAL}: outcome passed=True disagrees"]}
    )
    cli.api.responses["trial_get"] = warned
    assert f"warning: {TRIAL}: outcome passed=True disagrees" in cli("trials", "get", TRIAL).stdout


# ======================================================================= decisions, policies


def test_decision_propose_and_ratify(cli, fx) -> None:
    decision = Decision(id="D-4", text="Use X", proposed_by=fx.alice, created_at=fx.now)
    cli.api.responses["decision_propose"] = fx.mutation(decision)
    assert "proposed D-4" in cli("decision", "propose", "Use X", "--link", "policy:p").stdout
    assert cli.api.last("decision_propose")["links"] == ["policy:p"]
    cli.api.responses["decision_ratify"] = fx.mutation(
        decision.model_copy(update={"state": DecisionState.REJECTED})
    )
    result = cli("decision", "ratify", "D-4", "--reject")
    assert "D-4: rejected" in result.stdout
    call = cli.api.last("decision_ratify")
    assert call["accept"] is False and call["op_id"] == make_op_id("decision.ratify", "D-4", False)


def test_policy_put_reads_the_header(cli, fx, tmp_path: Path) -> None:
    path = tmp_path / "needs_ssd.cel"
    path.write_text(
        "// hook: placement\n// fix: run on an ssd host\n// decision: D-2\n"
        "host.facts.work_disk.kind == 'ssd'\n"
    )
    policy = Policy(
        name="needs_ssd", hook=PolicyHook.PLACEMENT, source=path.read_text(), hash=digest_json("p")
    )
    cli.api.responses["policy_put"] = fx.mutation(policy)
    result = cli("policy", "put", str(path))
    assert result.exit_code == 0, result.output
    call = cli.api.last("policy_put")
    assert (call["arg0"], call["arg1"]) == ("needs_ssd", PolicyHook.PLACEMENT)
    assert call["fix"] == "run on an ssd host" and call["decisions"] == ["D-2"]
    assert call["arg2"] == "host.facts.work_disk.kind == 'ssd'"  # the CEL, as a policies/ file stores it

    plain = tmp_path / "plain.cel"
    plain.write_text("true\n")
    missing = cli("policy", "put", str(plain))
    assert missing.exit_code == 1 and "--hook" in missing.stderr
    assert cli("policy", "put", str(plain), "--hook", "confirm").exit_code == 0
    assert cli.api.last("policy_put")["arg1"] is PolicyHook.CONFIRM


def test_policy_put_joins_header_lines_and_takes_many_files(cli, fx, tmp_path: Path) -> None:
    from nacra.policy.files import load_policy_file

    first = tmp_path / "void_cites.cel"
    first.write_text(
        "// hook: verdict\n// description: An agent that proposes VOID must cite a decision,\n"
        "// description: even for a PENDING trial.\n// fix: Propose a decision first,\n"
        "// fix: then propose again.\n!(principal.is_agent) || true\n"
    )
    second = tmp_path / "confirm_it.cel"
    second.write_text("// hook: confirm\noutcome.status == 'completed'\n")
    broken = tmp_path / "broken.cel"
    broken.write_text("no header at all\n")
    policy = Policy(name="x", hook=PolicyHook.VERDICT, source="true", hash=digest_json("p"))
    cli.api.responses["policy_put"] = fx.mutation(policy)
    result = cli("policy", "put", str(first), str(second), str(broken))
    assert result.exit_code == 1 and "broken.cel" in result.stderr  # the others are still put
    calls = [kw for name, kw in cli.api.calls if name == "policy_put"]
    assert [c["arg0"] for c in calls] == ["void_cites", "confirm_it"]
    by_file = load_policy_file(first)  # what nacrad loads from policies/void_cites.cel
    assert calls[0]["description"] == by_file.description
    assert calls[0]["description"].endswith("even for a PENDING trial.")
    assert calls[0]["fix"] == "Propose a decision first, then propose again."
    assert calls[0]["arg2"] == by_file.source
    assert cli("policy", "put", str(first), str(second), "--hook", "verdict").exit_code == 1


def test_policy_sync(cli) -> None:
    from nacra.core.api import PolicySync

    cli.api.responses["policy_sync"] = PolicySync(recorded=["late"])
    assert "recorded: late" in cli("policy", "sync").stdout
    cli.api.responses["policy_sync"] = PolicySync(errors={"bad.cel": "parse error"})
    bad = cli("policy", "sync")
    assert bad.exit_code == 1 and "bad.cel: parse error" in bad.stderr


# ================================================================================== accounts


def test_account_add_references_credentials(cli, fx) -> None:
    cli.api.responses["account_put"] = lambda **kw: fx.mutation(kw["arg0"])
    result = cli("account", "add", "my-key", "--provider", "openrouter", "--env", "OPENROUTER_API_KEY")
    assert result.exit_code == 0, result.output
    account = cli.api.last("account_put")["arg0"]
    assert account.owner == "alice"
    assert account.credential.source is CredentialSource.ENV
    assert (account.credential.locator, account.credential.inject_env) == (
        "OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY",
    )

    cli("account", "add", "codex-login", "--provider", "codex", "--file", "~/.codex/auth.json", "--writeback")
    cred = cli.api.last("account_put")["arg0"].credential
    assert (cred.inject_file, cred.writeback) == ("auth.json", True)

    keyring = cli("account", "add", "k", "--provider", "anthropic-api", "--keyring", "svc/item")
    assert keyring.exit_code == 1 and "--inject-env" in keyring.stderr


def test_account_add_refuses_a_pasted_secret_without_echoing_it(cli, fx) -> None:
    cli.api.responses["account_put"] = lambda **kw: fx.mutation(kw["arg0"])
    secret = "sk-test-FAKE-pasted-0123456789"
    result = cli("account", "add", "k", "--provider", "openai-api", "--env", secret)
    assert result.exit_code == 1
    assert "error: invalid" in result.stderr and secret not in result.output
    assert "account_put" not in cli.api.names()


# ============================================================================ users & tokens


def test_token_create_prints_once_or_writes_a_file(cli, fx, tmp_path: Path) -> None:
    cli.api.responses["token_create"] = fx.mutation(fx.issued())
    shown = cli("token", "create", "--role", "controller", "--agent", "planner", "--harness", "claude-code")
    assert shown.exit_code == 0, shown.output
    assert shown.stdout.count(fx.token) == 1
    call = cli.api.last("token_create")
    assert call["arg0"] is Role.CONTROLLER and (call["agent"], call["harness"]) == ("planner", "claude-code")

    target = tmp_path / "agent.token"
    written = cli("--json", "token", "create", "--role", "controller", "--token-file", str(target))
    assert fx.token not in written.output
    assert json.loads(written.stdout)["result"]["token"] is None
    assert target.read_text().strip() == fx.token and stat.S_IMODE(target.stat().st_mode) == 0o600

    cli.api.responses["token_create"] = fx.mutation(fx.issued(token=None), replayed=True)
    replay = cli("token", "create", "--role", "controller")
    assert replay.exit_code == 1  # no token came back: the command did not do what was asked
    assert "replayed" in replay.stderr and "cannot be shown again" in replay.stderr
    forced = cli("token", "create", "--role", "controller", "--token-file", str(tmp_path / "x.token"))
    assert forced.exit_code == 1 and "new --token-file" in forced.stderr
    assert not (tmp_path / "x.token").exists()


def test_token_create_keys_on_the_file_and_mints_again_after_a_revoke(cli, fx, tmp_path: Path) -> None:
    from nacra.core.errors import OpIdReused

    cli.api.responses["token_create"] = fx.mutation(fx.issued())
    first, second = tmp_path / "a.token", tmp_path / "b.token"
    assert cli("token", "create", "--role", "controller", "--token-file", str(first)).exit_code == 0
    op_a = op_of(cli, "token_create")
    assert cli("token", "create", "--role", "controller", "--token-file", str(second)).exit_code == 0
    assert op_of(cli, "token_create") != op_a  # another file is another token
    assert stat.S_IMODE(second.stat().st_mode) == 0o600
    calls = len(cli.api.calls)
    existing = cli("token", "create", "--role", "controller", "--token-file", str(first))
    assert existing.exit_code == 1 and "already exists" in existing.stderr
    assert len(cli.api.calls) == calls  # refused before anything was minted

    # the token the op_id issued was revoked: the server says stale, the CLI mints once more
    first.unlink()
    attempts = iter(
        [OpIdReused(op_a, "revoked", stale="the token it issued was revoked"), fx.mutation(fx.issued())]
    )

    def create(*args, **kwargs):
        item = next(attempts)
        if isinstance(item, BaseException):
            raise item
        return item

    cli.api.responses["token_create"] = create
    again = cli("token", "create", "--role", "controller", "--token-file", str(first))
    assert again.exit_code == 0, again.output
    assert first.read_text().strip() == fx.token
    assert op_of(cli, "token_create") != op_a


def test_token_revoke_passes_force(cli, fx) -> None:
    info = fx.issued().info.model_copy(update={"revoked": True})
    cli.api.responses["token_revoke"] = fx.mutation(info)
    assert cli("token", "revoke", info.id).exit_code == 0
    assert cli.api.last("token_revoke")["force"] is False
    assert cli("token", "revoke", info.id, "--force").exit_code == 0
    assert cli.api.last("token_revoke")["force"] is True


def test_host_drain_and_resume_by_name(cli, fx) -> None:
    from nacra.core.models import Host, HostState

    host = Host(id="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", name="gpu-box", version=3)
    drained = host.model_copy(update={"state": HostState.DRAINING, "version": 4})
    cli.api.responses.update(host_list=[host], host_drain=fx.mutation(drained), host_resume=fx.mutation(host))
    result = cli("host", "drain", "gpu-box")
    assert result.exit_code == 0 and "draining" in result.stdout
    call = cli.api.last("host_drain")
    assert call["arg0"] == host.id and call["op_id"] == make_op_id("host.drain", host.id, 3)
    cli.api.responses["host_list"] = [drained]
    assert cli("host", "resume", host.id).exit_code == 0
    assert cli.api.last("host_resume")["op_id"] == make_op_id("host.resume", host.id, 4)
    cli.api.responses["trial_list"] = []
    assert "gpu-box" in cli("host", "list").stdout
    assert cli("host", "drain", "nope").exit_code == 1


def test_user_add_and_lists(cli, fx) -> None:
    from nacra.core.models import User

    user = User(id="bob", roles=[Role.AUDITOR, Role.BUILDER], created_at=fx.now)
    cli.api.responses.update(user_create=fx.mutation(user), user_list=[user], token_list=[], decision_list=[])
    result = cli("user", "add", "bob", "--role", "builder", "--role", "auditor")
    assert result.exit_code == 0, result.output
    assert cli.api.last("user_create")["arg1"] == [Role.AUDITOR, Role.BUILDER]
    assert "bob" in cli("user", "list").stdout
    assert cli("token", "list").exit_code == 0
    assert cli("decision", "list", "--state", "proposed").exit_code == 0


# ============================================================================== system & misc


def test_pause_and_resume_check_the_current_state(cli, fx) -> None:
    cli.api.responses["health"] = Health(version="0", seq=11, paused=True, now=fx.now)
    assert "already paused" in cli("pause").stdout
    assert "pause" not in cli.api.names()

    cli.api.responses.update(health=Health(version="0", seq=12, now=fx.now), pause=fx.mutation(None))
    result = cli("pause", "--reason", "maintenance")
    assert result.exit_code == 0 and "paused" in result.stdout
    assert op_of(cli, "pause") == make_op_id("system.pause", "maintenance", 12)
    assert "not paused" in cli("resume").stdout


def test_approve(cli, fx) -> None:
    cli.api.responses["plan_approve"] = fx.mutation(fx.plan())
    result = cli("approve", "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    assert result.exit_code == 0 and "approved pl_" in result.stdout
    assert op_of(cli, "plan_approve") == make_op_id("plan.approve", "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")


def test_op_id_override_and_replay_notice(cli, fx) -> None:
    cli.api.responses["plan_approve"] = fx.mutation(
        fx.plan(), replayed=True, warnings=["op_id has no prefix"]
    )
    result = cli("approve", "pl_x", "--op-id", "custom")
    assert op_of(cli, "plan_approve") == "custom"
    assert "replayed" in result.stderr and "warning: op_id has no prefix" in result.stderr


def test_query_prints_a_table(cli) -> None:
    cli.api.responses["results_query"] = QueryResult(
        columns=["arm", "n"], rows=[["model-a", 3]], truncated=True, elapsed_ms=4
    )
    result = cli("query", "select arm, count(*) n from trials group by all", "--max-rows", "10")
    assert result.stdout.splitlines() == ["ARM      N", "model-a  3"]
    assert "(truncated)" in result.stderr
    assert cli.api.last("results_query")["max_rows"] == 10


def test_explain(cli) -> None:
    host = HostPlacement(host="h_1", name="box-1", eligible=False, violated=["needs_ssd"], reasons=["hdd"])
    cli.api.responses["explain_placement"] = PlacementExplanation(task="hello", arm="model-a", hosts=[host])
    assert cli("explain").exit_code == 1
    result = cli("explain", "--task", "hello", "--arm", "model-a")
    assert "box-1" in result.stdout and "needs_ssd" in result.stdout
    request = cli.api.last("explain_placement")["request"]
    assert (request.task, request.arm) == ("hello", "model-a")


def test_explain_names_hosts_and_where_a_trial_ran(cli) -> None:
    hosts = [
        HostPlacement(host="h_1", name="box-1", state=HostState.OFFLINE, eligible=False),
        HostPlacement(host="h_2", name="box-2", state=HostState.ACTIVE, eligible=True, score=1.0),
    ]
    cli.api.responses["explain_placement"] = PlacementExplanation(
        trial=TRIAL,
        task="hello",
        arm="model-a",
        campaign="example",
        hosts=hosts,
        would_choose="h_2",
        ran_on="h_1",
    )
    result = cli("explain", TRIAL)
    header = result.stdout.splitlines()[0]
    assert "ran on box-1" in header and "would choose box-2" in header and "h_2" not in header
    assert "offline" in result.stdout


def test_host_list_shows_state_last_contact_and_running_trials(cli, fx) -> None:
    host = Host(id="h_1", name="box-1", state=HostState.OFFLINE, slots=2, last_seen=fx.now)
    running = make_trial(fx).model_copy(update={"state": TrialState.RUNNING, "host": "h_1"})
    cli.api.responses["host_list"] = [host]
    cli.api.responses["trial_list"] = lambda **kw: (
        [running] if kw.get("state") == "running" and kw.get("after") is None else []
    )
    result = cli("host", "list")
    assert result.exit_code == 0, result.output
    row = result.stdout.splitlines()[1].split()
    assert row[:3] == ["box-1", "h_1", "offline"] and row[4:6] == ["2", "1"]


def test_brief_shows_who_holds_what(cli, fx) -> None:
    bob = Principal(
        user="bob", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", harness="codex"
    )
    lease = fx.lease().model_copy(update={"holder": bob, "kind": LeaseKind.CONTROLLER})
    cli.api.responses["brief"] = Brief(
        scope="all", cursor=5, generated_at=fx.now, others_leases=[lease], hints=["start here"]
    )
    result = cli("brief", "--budget", "500")
    assert (
        "cursor 5" in result.stdout
        and "bob/codex:ses_" in result.stdout
        and "hint: start here" in result.stdout
    )
    assert cli.api.last("brief") == {"scope": "all", "budget_tokens": 500}


def test_events_once_and_follow(cli, fx) -> None:
    from nacra.core.models import Event, event_hash

    fields = {
        "seq": 3,
        "kind": "trial.committed",
        "ts": fx.now,
        "op_id": None,
        "principal": fx.alice,
        "subject": TRIAL,
        "campaign": None,
        "data": {},
        "prev_hash": digest_json("prev"),
    }
    event = Event(**fields, hash=event_hash(**fields))
    cli.api.responses["events_wait"] = EventPage(events=[event], next_seq=3)
    once = cli("events", "--kind", "trial.")
    assert "trial.committed" in once.stdout
    assert cli.api.last("events_wait")["timeout_s"] == 0 and cli.api.last("events_wait")["kinds"] == [
        "trial."
    ]

    pages = iter([EventPage(events=[event], next_seq=3), KeyboardInterrupt()])

    def wait(**kw):
        item = next(pages)
        if isinstance(item, BaseException):
            raise item
        return item

    cli.api.responses["events_wait"] = wait
    followed = cli("--json", "events", "--follow", "--timeout", "20")
    assert followed.exit_code == 0
    assert json.loads(followed.stdout.splitlines()[0])["seq"] == 3
    assert "stopped at seq 3" in followed.stderr
    assert cli.api.last("events_wait")["arg0"] == 3 and cli.api.last("events_wait")["timeout_s"] == 20
    assert cli.api.last("events_wait")["linger_s"] == 0.5  # R4-soak-1 (C06): a follower collects batches


def test_events_follow_linger_is_adjustable(cli, fx) -> None:
    """C06: one-shot `events` answers at once (linger 0); --follow lingers 0.5 s unless --linger says
    otherwise, within the server's 0..2 s clamp."""
    from nacra.core.api import EventPage

    cli.api.responses["events_wait"] = EventPage(events=[], next_seq=0)
    assert cli("events").exit_code == 0
    assert cli.api.last("events_wait")["linger_s"] == 0
    pages = iter([EventPage(events=[], next_seq=0), KeyboardInterrupt()])

    def wait(**kw):
        item = next(pages)
        if isinstance(item, BaseException):
            raise item
        return item

    cli.api.responses["events_wait"] = wait
    assert cli("events", "--follow", "--linger", "0").exit_code == 0
    assert cli.api.last("events_wait")["linger_s"] == 0
    assert cli("events", "--follow", "--linger", "3").exit_code == 2  # above the clamp: usage error


def test_events_verify(cli) -> None:
    from nacra.core.api import EventsVerify

    cli.api.responses["events_verify"] = EventsVerify(ok=True, head_seq=42, verified_seq=42)
    ok = cli("events", "verify")
    assert ok.exit_code == 0 and "verified through seq 42" in ok.stdout
    cli.api.responses["events_verify"] = EventsVerify(
        ok=False, head_seq=42, verified_seq=6, bad_seq=7, problem="event 7 was modified"
    )
    broken = cli("--json", "events", "verify")
    assert broken.exit_code == 1 and json.loads(broken.stdout)["bad_seq"] == 7
    assert "BROKEN at seq 7" in cli("events", "verify").stdout


def test_rollout_read_to_file_across_chunks(cli, fx, tmp_path: Path) -> None:
    payload = bytes(range(256)) * 3

    def read(**kw):
        offset, limit = kw["offset"], kw["limit"]
        part = payload[offset : offset + limit]
        return RolloutChunk(
            trial=TRIAL,
            path="output/a.bin",
            offset=offset,
            size=len(payload),
            encoding="base64",
            data=base64.b64encode(part).decode(),
            eof=offset + len(part) >= len(payload),
        )

    cli.api.responses["rollout_read"] = read
    out = tmp_path / "a.bin"
    result = cli("rollout", "read", TRIAL, "output/a.bin", "--limit", "100", "--out", str(out))
    assert result.exit_code == 0, result.output
    assert out.read_bytes() == payload
    shown = cli("rollout", "read", TRIAL, "output/a.bin", "--limit", "10")
    assert "untrusted content" in shown.stderr
    assert shown.stdout_bytes == payload[:10]


def test_rollout_read_all_asks_for_the_largest_chunk(cli, fx, tmp_path: Path) -> None:
    """--all and --out ask for as many bytes per request as the server allows (it caps them at
    limits.rollout_read_max_bytes), so a raised limit means fewer round trips (R6-ST-2); a plain
    read asks for 64 KiB, and --limit is kept as given."""
    payload = bytes(range(256)) * 3
    asked: list[int] = []

    def read(**kw):
        asked.append(kw["limit"])
        part = payload[kw["offset"] : kw["offset"] + min(kw["limit"], 300)]  # the server's cap
        return RolloutChunk(
            trial=TRIAL,
            path="output/a.bin",
            offset=kw["offset"],
            size=len(payload),
            encoding="base64",
            data=base64.b64encode(part).decode(),
            eof=kw["offset"] + len(part) >= len(payload),
        )

    cli.api.responses["rollout_read"] = read
    out = tmp_path / "a.bin"
    assert cli("rollout", "read", TRIAL, "output/a.bin", "--out", str(out)).exit_code == 0
    assert out.read_bytes() == payload and asked == [8 << 20] * 3
    asked.clear()
    assert (
        cli("rollout", "read", TRIAL, "output/a.bin", "--all", "--limit", "100", "--out", str(out)).exit_code
        == 0
    )
    assert out.read_bytes() == payload and asked == [100] * 8
    asked.clear()
    assert cli("rollout", "read", TRIAL, "output/a.bin").exit_code == 0
    assert asked == [65536]


def test_campaign_get_lists_stats(cli, fx) -> None:
    from nacra.core.models import ArmStats, CampaignSpec, CampaignStatus

    status = CampaignStatus(
        name="example",
        spec=CampaignSpec.model_validate(
            {"name": "example", "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}]}
        ),
        spec_hash=digest_json("s"),
        created_by=fx.alice,
        stats=[ArmStats(arm="a", task="hello", planned=4, genuine_pass=1, void=1)],
        qualified={"hello": None},
        created_at=fx.now,
        updated_at=fx.now + timedelta(seconds=1),
    )
    cli.api.responses.update(campaign_get=status, campaign_list=[status])
    result = cli("campaign", "get", "example")
    assert "controller none" in result.stdout and "qualified hello: -" in result.stdout
    assert "example" in cli("campaign", "list").stdout


def test_campaign_release_ends_the_controller_lease(cli, fx) -> None:
    """`campaign release` finds the campaign's controller lease (in the brief for a name nobody
    applied) and releases it; the server decides who may (holder, creator as a human, owner)."""
    from nacra.core.errors import NotFound
    from nacra.core.models import CampaignSpec, CampaignStatus

    lease = fx.lease()
    status = CampaignStatus(
        name="example",
        spec=CampaignSpec.model_validate(
            {"name": "example", "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}]}
        ),
        spec_hash=digest_json("s"),
        created_by=fx.alice,
        controller=lease,
        created_at=fx.now,
        updated_at=fx.now,
    )
    cli.api.responses.update(campaign_get=status, controller_release=fx.mutation(None))
    result = cli("campaign", "release", "example")
    assert result.exit_code == 0, result.output
    call = cli.api.last("controller_release")
    assert (call["arg0"], call["arg1"]) == ("example", lease.id)
    assert call["op_id"] == make_op_id("controller.release", lease.id)
    assert "released the controller lease of example held by alice" in result.stdout
    # a squatted name nobody applied: the lease is found in the brief
    squat = fx.lease("campaign:free")
    brief = Brief(scope="all", cursor=1, generated_at=fx.now, others_leases=[squat])
    cli.api.responses.update(campaign_get=NotFound("campaign", "free"), brief=brief)
    assert cli("campaign", "release", "free").exit_code == 0
    assert cli.api.last("controller_release")["arg1"] == squat.id
    cli.api.responses["brief"] = Brief(scope="all", cursor=1, generated_at=fx.now)
    nothing = cli("campaign", "release", "free")
    assert nothing.exit_code == 0 and "has no controller lease" in nothing.stdout


def test_json_campaign_release_without_a_lease(cli, fx) -> None:
    """--json gets an object when there is nothing to release, not a line of text (R4 C22)."""
    from nacra.core.errors import NotFound

    cli.api.responses.update(
        campaign_get=NotFound("campaign", "free"), brief=Brief(scope="all", cursor=1, generated_at=fx.now)
    )
    nothing = cli("--json", "campaign", "release", "free")
    assert nothing.exit_code == 0, nothing.output
    assert json.loads(nothing.stdout) == {
        "campaign": "free",
        "released": False,
        "lease": None,
        "op_id": None,
        "replayed": False,
        "warnings": [],
    }  # the shape of a release (R5 C29)
    assert "controller_release" not in [name for name, _ in cli.api.calls]


def test_rollout_read_all_checks_the_member_digest(cli, fx, tmp_path: Path) -> None:
    from nacra.core.ids import digest_bytes

    payload = b"0123456789" * 30
    served = payload[:100] + b"X" + payload[101:]  # one corrupt byte in the stored copy

    def read(**kw):
        offset, limit = kw["offset"], kw["limit"]
        part = served[offset : offset + limit]
        return RolloutChunk(
            trial=TRIAL,
            path="output/a.txt",
            offset=offset,
            size=len(served),
            data=part.decode(),
            eof=offset + len(part) >= len(served),
            digest=digest_bytes(payload),
        )

    cli.api.responses["rollout_read"] = read
    out = tmp_path / "a.txt"
    result = cli("rollout", "read", TRIAL, "output/a.txt", "--limit", "64", "--out", str(out))
    assert result.exit_code == 1 and "does not match its digest" in result.output
    assert not out.exists()
    served = payload
    ok = cli("rollout", "read", TRIAL, "output/a.txt", "--limit", "64", "--out", str(out))
    assert ok.exit_code == 0 and out.read_bytes() == payload


def test_rollout_read_digest_mismatch_names_verify_deep(cli, fx, tmp_path: Path) -> None:
    from nacra.core.ids import digest_bytes

    payload = b"0123456789" * 30
    member = digest_bytes(b"what the index recorded")
    cli.api.responses["rollout_read"] = lambda **kw: RolloutChunk(
        trial=TRIAL,
        path="output/a.txt",
        offset=kw["offset"],
        size=len(payload),
        data=payload[kw["offset"] :].decode(),
        eof=True,
        digest=member,
    )
    result = cli("rollout", "read", TRIAL, "output/a.txt", "--all", "--out", str(tmp_path / "a.txt"))
    assert result.exit_code == 1
    text = " ".join(result.output.split())
    assert f"{TRIAL}:output/a.txt" in text and member in text
    assert f"nacra store verify --trial {TRIAL} --deep" in text
    fix = result.stderr.split("fix: ", 1)[1]  # its own fix, not the generic "do not resend" one
    assert f"nacra store verify --trial {TRIAL} --deep" in fix and "do not resend" not in fix


def test_store_verify_help_states_the_cache(cli) -> None:
    """The help says what a plain verify does not re-hash, and which options do (R3 C47)."""
    result = cli("store", "verify", "--help")
    text = " ".join(result.stdout.split())
    assert result.exit_code == 0 and "Re-hash every stored object" not in text
    assert "Without --deep or --trial, CAS blobs this nacrad verified before" in text
    assert "are not re-hashed" in text and "--trial (that trial's CAS blobs) or --deep" in text


def test_store_verify_pages_and_fails_on_findings(cli, fx) -> None:
    from nacra.core.api import StoreVerifyFailure, StoreVerifyReport

    pages = {
        None: StoreVerifyReport(checked=2, ok=2, next_after="tr_b", elapsed_ms=1),
        "tr_b": StoreVerifyReport(
            checked=1,
            ok=0,
            failed=[StoreVerifyFailure(trial="tr_c", reason="cas_mismatch", error="CAS blob does not match")],
            elapsed_ms=1,
        ),
    }
    cli.api.responses["store_verify"] = lambda **kw: pages[kw["after"]]
    result = cli("store", "verify", "--deep", "--batch", "2")
    assert result.exit_code == 1
    assert "3 trial(s) checked (deep): 2 ok, 1 failed" in result.stdout and "tr_c" in result.stdout
    assert [c["after"] for n, c in cli.api.calls if n == "store_verify"] == [None, "tr_b"]
    assert cli.api.last("store_verify")["deep"] is True
    pages["tr_b"] = StoreVerifyReport(checked=1, ok=1, elapsed_ms=1)
    assert cli("store", "verify").exit_code == 0


def test_store_tiers_and_catalog_rebuild(cli, fx) -> None:
    from nacra.core.api import CatalogRebuild, TierStatus

    cli.api.responses["store_tiers"] = [
        TierStatus(name="local", scheme="fs", role="hot", hot=True, ok=True),
        TierStatus(name="old", scheme="s3", role="warm", hot=False, ok=False, error="timed out"),
    ]
    tiers = cli("store", "tiers")
    assert tiers.exit_code == 0 and "timed out" in tiers.stdout and "NO" in tiers.stdout
    cli.api.responses["catalog_rebuild"] = CatalogRebuild(trials=85, verdicts=68, elapsed_ms=1130)
    rebuilt = cli("catalog", "rebuild")
    assert rebuilt.exit_code == 0 and "85 trial(s), 68 verdict record(s)" in rebuilt.stdout


def test_rollout_ls_pages(cli, fx) -> None:
    from nacra.cli import commands
    from nacra.core.bundle import BundleEntry
    from nacra.core.ids import digest_bytes

    entries = [
        BundleEntry(path=f"output/f{i:03d}", size=1, digest=digest_bytes(b"x"), offset=i) for i in range(7)
    ]
    cli.api.responses["rollout_list"] = lambda **kw: entries[kw["offset"] : kw["offset"] + kw["limit"]]
    commands._LIST_PAGE, saved = 3, commands._LIST_PAGE
    try:
        result = cli("rollout", "ls", TRIAL)
    finally:
        commands._LIST_PAGE = saved
    assert result.exit_code == 0 and "output/f006" in result.stdout
    assert [c["offset"] for n, c in cli.api.calls if n == "rollout_list"] == [0, 3, 6, 7]


def test_rollout_ls_pages_past_a_server_cap(cli, fx) -> None:
    from nacra.core.bundle import BundleEntry
    from nacra.core.ids import digest_bytes

    entries = [
        BundleEntry(path=f"output/f{i:03d}", size=1, digest=digest_bytes(b"x"), offset=i) for i in range(7)
    ]
    # the server caps every page at 2 entries (limits.rollout_list_max), below what the CLI asks for
    cli.api.responses["rollout_list"] = lambda **kw: entries[kw["offset"] : kw["offset"] + 2]
    result = cli("rollout", "ls", TRIAL)
    assert result.exit_code == 0 and "output/f006" in result.stdout


def test_rollout_commands_take_an_attempt(cli, fx) -> None:
    from nacra.core.bundle import BundleEntry

    cli.api.responses["rollout_read"] = lambda **kw: RolloutChunk(
        trial=TRIAL, path="result.json", attempt=kw["attempt"], offset=0, size=2, data="{}", eof=True
    )
    cli.api.responses["rollout_list"] = lambda **kw: (
        [BundleEntry(path="result.json", size=2, digest="blake3:" + "0" * 64, offset=0)]
        if not kw["offset"]
        else []
    )
    assert cli("rollout", "read", TRIAL, "result.json", "--attempt", "1").exit_code == 0
    assert cli.api.last("rollout_read")["attempt"] == 1
    listed = cli("rollout", "ls", TRIAL, "--attempt", "2")
    assert listed.exit_code == 0, listed.output
    assert cli.api.last("rollout_list")["attempt"] == 2
    assert cli("rollout", "read", TRIAL, "result.json").exit_code == 0
    assert cli.api.last("rollout_read")["attempt"] is None  # the server's default


def test_query_help_lists_every_view(cli) -> None:
    """`nacra query --help` names the five catalog views and how to see a view's columns (R5-NC-8)."""
    result = cli("query", "--help")
    text = " ".join(result.stdout.split())
    assert result.exit_code == 0
    for view in ("trials", "attempts", "grades", "verdicts", "files"):
        assert view in text, view
    assert 'nacra query "describe trials"' in text and "describe <view>" in text


@pytest.mark.parametrize("value", [".inf", ".nan"])
def test_campaign_apply_refuses_a_non_finite_budget(cli, tmp_path: Path, value: str) -> None:
    """Round 8, C23: budget.max_usd: .inf crashed apply with a traceback (spec_hash), .nan was
    refused as 'greater than or equal to 0'. Both are now the CLI's invalid-spec error (exit 1, as
    for every other schema error of a spec) naming the field and 'finite number'."""
    path = tmp_path / "campaign.yaml"
    path.write_text(SPEC + f"budget: {{max_usd: {value}}}\n")
    result = cli("campaign", "apply", str(path))
    assert result.exit_code == 1, result.stdout + result.stderr
    assert (
        "error: invalid" in result.stderr
        and "budget.max_usd" in result.stderr
        and "finite number" in result.stderr
    )
    assert "Traceback" not in result.stderr and cli.api.names() == []


@pytest.mark.parametrize(
    "url",
    [
        "https://u:pw@x.invalid/v1",
        "https://x.invalid/v1/sk-proj-" + "Ab3dE" * 8,
        "https://x.invalid/v1?key=sk-proj-" + "Ab3dE" * 8,
    ],
)
def test_account_add_refuses_a_credential_base_url_before_sending(cli, fx, url: str) -> None:
    """Round 10 (C02): the CLI sent the URL redacted, so the server stored .../REDACTED instead of
    refusing it; it is refused locally now, with the server's field and text."""
    cli.api.responses["account_put"] = lambda **kw: fx.mutation(kw["arg0"])
    result = cli("account", "add", "bu1", "--provider", "openai-compatible", "--env", "X", "--base-url", url)
    assert result.exit_code == 1
    assert "error: invalid" in result.stderr and "base_url" in result.stderr
    assert "Ab3dE" not in result.output and ":pw@" not in result.output
    assert "account_put" not in cli.api.names()
