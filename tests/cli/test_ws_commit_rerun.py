"""Round 6 (C23): rerunning `nacra ws commit` or `task import` with the same short --if-base after
the command succeeded (or its answer was lost) reaches the server, which answers what happened."""

from __future__ import annotations

from pathlib import Path

from nacra.core.api import EventPage, TaskDetail, WorkspaceInfo
from nacra.core.errors import Conflict, Unavailable
from nacra.core.ids import digest_json
from nacra.core.models import Event, Task, TaskSubtree, TaskVersion, Workspace, WorkspaceCommit

OLD = "3c1c54f00a92" + "1" * 28  # the base the first run committed on
NEW = "25f78bb4" + "2" * 32  # the commit it made: now the head and the workspace's base
VERSION = "8ec004edf9df" + "3" * 28  # the head's version (tree) id
WS = "ws_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"


def _event(fx, seq: int, kind: str, data: dict, subject: str | None = None) -> Event:
    return Event(
        seq=seq, kind=kind, ts=fx.now, principal=fx.alice, subject=subject, data=data, hash=digest_json(seq)
    )


def _history(cli, fx, *, mine: bool = True) -> None:
    events = [
        _event(fx, 3, "task.version_created", {"task": "hello", "version": "4" * 40, "commit": OLD}),
        _event(
            fx, 5, "task.version_created", {"task": "other", "version": "5" * 40, "commit": "3c1c" + "9" * 36}
        ),
    ]
    if mine:
        commit = {"workspace": WS, "task": "hello", "commit": NEW, "version": VERSION}
        events.append(_event(fx, 9, "workspace.committed", {"commit": commit}, subject=WS))
    pages = {0: EventPage(events=events, next_seq=events[-1].seq)}
    cli.api.responses["events_wait"] = lambda **kw: pages.get(
        kw["arg0"], EventPage(next_seq=11, timed_out=True)
    )


def _workspace(cli, fx) -> Workspace:
    task = Task(name="hello", head=VERSION, head_commit=NEW, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(id=VERSION, task="hello", commit=NEW, subtrees={}, created_at=fx.now)
    cli.api.responses["task_get"] = TaskDetail(task=task, version=version, is_head=True)
    ws = Workspace(
        id=WS,
        task="hello",
        base_commit=NEW,
        base_version=VERSION,
        path="/home/u/.nacra/ws/ws_1",
        holder=fx.alice,
        lease_id="ls_1",
        opened_at=fx.now,
    )
    cli.api.responses["workspace_list"] = [WorkspaceInfo(workspace=ws, lease="active")]
    return ws


def test_a_rerun_with_a_short_if_base_after_success_says_already_committed(cli, fx) -> None:
    _workspace(cli, fx)
    _history(cli, fx)
    landed = WorkspaceCommit(
        workspace=WS,
        task="hello",
        commit=NEW,
        version=VERSION,
        previous_version="4" * 40,
        changed=[TaskSubtree.INSTRUCTION],
        already_landed=True,
    )
    cli.api.responses["workspace_commit"] = fx.mutation(landed)
    shown = cli("ws", "commit", WS, "-m", "lab: edit instruction", "--if-base", OLD[:12])
    assert shown.exit_code == 0, shown.output
    assert cli.api.last("workspace_commit")["arg2"] == OLD  # the short id resolved against the history
    assert "already committed" in shown.stdout


def test_a_rerun_after_a_lost_answer_names_the_workspaces_own_commit(cli, fx) -> None:
    _workspace(cli, fx)
    _history(cli, fx)
    cli.api.responses["workspace_commit"] = Conflict(
        f"task 'hello' moved: head is {NEW}, not {OLD[:12]}; read the preview",
        current=NEW,
        expected=OLD,
        preview={"clean": True},
        workspace=WS,
        task="hello",
    )
    shown = cli("ws", "commit", WS, "-m", "merge v3", "--if-base", OLD[:12])
    assert shown.exit_code == 1
    assert f"your earlier commit {NEW[:12]} of {WS} landed" in shown.stderr
    assert "files changed since; they are kept" in shown.stderr
    assert f"--if-base {NEW[:12]}" in shown.stderr and "moved: head is" not in shown.stderr
    # a workspace rebased onto the head (no commit of its own there) is told so instead
    _history(cli, fx, mine=False)
    shown = cli("ws", "commit", WS, "-m", "merge v3", "--if-base", OLD)
    assert shown.exit_code == 1 and "a rebase moved it there" in shown.stderr
    assert f"--if-base {NEW[:12]}" in shown.stderr


def test_a_short_version_id_gets_the_version_id_hint(cli, fx) -> None:
    _workspace(cli, fx)
    shown = cli("ws", "commit", WS, "-m", "m", "--if-base", VERSION[:12])
    assert shown.exit_code == 1 and "workspace_commit" not in cli.api.names()
    assert f"if_base takes the head commit {NEW}, not the version id {VERSION[:12]}" in shown.stderr
    assert f"fix: nacra ws commit {WS} -m <message> --if-base {NEW[:12]}" in shown.stderr


def test_a_lost_ws_commit_answer_says_how_to_check_whether_it_landed(cli, fx) -> None:
    from nacra.control.client import CLI_RESEND_FIX

    _workspace(cli, fx)
    cli.api.responses["workspace_commit"] = Unavailable(
        "control-plane",
        "the connection broke before it answered (RemoteProtocolError); the request may have been applied",
        transport=True,
        fix=CLI_RESEND_FIX,
    )
    shown = cli("ws", "commit", WS, "-m", "m", "--if-base", NEW)
    assert shown.exit_code == 3
    assert "nacra ws list" in shown.stderr and "already committed" in shown.stderr
    assert "replays the result" not in shown.stderr


def test_a_task_import_rerun_with_a_short_if_base_replays(cli, fx, tmp_path: Path) -> None:
    root = tmp_path / "hello"
    (root / "tests").mkdir(parents=True)
    (root / "instruction.md").write_text("hi\n")
    _workspace(cli, fx)  # the head is the import's own commit now
    _history(cli, fx)
    version = TaskVersion(id=VERSION, task="hello", commit=NEW, subtrees={}, created_at=fx.now)
    cli.api.responses["task_import"] = fx.mutation(version, replayed=True)
    shown = cli("task", "import", str(root), "--name", "hello", "--if-base", OLD[:12])
    assert shown.exit_code == 0, shown.output
    assert cli.api.last("task_import")["if_base"] == OLD and "replayed" in shown.stdout
    shown = cli("task", "import", str(root), "--name", "hello", "--if-base", VERSION[:12])
    assert shown.exit_code == 1 and f"not the version id {VERSION[:12]}" in shown.stderr
    assert f"--name hello --if-base {NEW[:12]}" in shown.stderr
