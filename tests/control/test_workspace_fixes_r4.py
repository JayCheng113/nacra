"""Round-4 fixes of workspaces through the control plane: a landed commit is reported once (C41),
the expired-workspace warning of workspace_open is for its own session only (C42)."""

from __future__ import annotations

from pathlib import Path

import pytest
from control_fakes import ALICE, DEFAULT_FILES, Env

from nacra.core.events import EventKind as K
from nacra.core.models import Principal, Role
from nacra.tasks import GitTaskStore

BUILDER = Principal(
    user="alice", role=Role.BUILDER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1A", harness="claude-code"
)
BUILDER_2 = Principal(
    user="alice", role=Role.BUILDER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1B", harness="codex"
)


@pytest.fixture
def genv(env: Env) -> Env:
    """``env`` with the real git task store."""
    store = GitTaskStore(env.plane.config.tasks_repo, clock=env.clock, reflink=None)
    store.init()
    env.plane.components.tasks = store
    return env


def write_task(root: Path, **files: str | None) -> Path:
    for rel, text in {**DEFAULT_FILES, **files}.items():
        path = root / rel
        if text is None:
            path.unlink(missing_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _committed(env: Env, commit: str) -> list[int]:
    return [
        e.seq
        for e in env.plane.events.read(0, kinds=[K.WORKSPACE_COMMITTED], limit=1000)
        if e.data["commit"]["commit"] == commit
    ]


def test_a_landed_workspace_commit_is_reported_once(genv: Env, tmp_path: Path) -> None:
    """R4-MCP-7 / R4-T6: a new request (new op_id, other message) with the old if_base whose files
    are already this workspace's commit on the head is flagged already_landed with the trials the
    first commit marked STALE: no second workspace.committed event, and it is not recorded (the same
    op_id after an edit commits for real)."""
    api = genv.api(ALICE)
    genv.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    api.task_import("t1", str(write_task(tmp_path / "t1", **{"agent.py": "print('v1')\n"})), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('v2')\n")
    first = api.workspace_commit(ws.id, "short", ws.base_commit, genv.op())
    assert not first.result.already_landed and _committed(genv, first.result.commit) == [first.seq]

    op_id = genv.op()
    again = api.workspace_commit(ws.id, "ok", ws.base_commit, op_id)  # the pre-commit if_base again
    assert again.result.already_landed and not again.replayed
    assert again.result.commit == first.result.commit and again.result.version == first.result.version
    assert again.result.changed == first.result.changed
    assert again.result.invalidated == first.result.invalidated
    assert again.seq is None and _committed(genv, first.result.commit) == [first.seq]
    assert any("nothing new was committed" in w and "not recorded" in w for w in again.warnings)
    # not recorded: once the files change, the same op_id is a real commit, not a replay
    (Path(ws.path) / "agent.py").write_text("print('v3')\n")
    real = api.workspace_commit(ws.id, "ok", first.result.commit, op_id)
    assert not real.replayed and not real.result.already_landed and real.result.commit != first.result.commit


def test_expired_workspace_warning_only_for_its_own_session(genv: Env, tmp_path: Path) -> None:
    """R4-MCP-10: an expired workspace of another agent session of the same user is not 'your earlier
    workspace': the warning names whose it is and does not tell this session to copy from or close it."""
    api = genv.api(ALICE)
    api.task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    builder = genv.api(BUILDER)
    old = builder.workspace_open("t1", genv.op()).result
    genv.clock.advance(genv.plane.config.leases.task_edit_ttl_s + 5)
    genv.plane.sweep()

    opened = genv.api(BUILDER_2).workspace_open("t1", genv.op())
    (note,) = [w for w in opened.warnings if old.id in w]
    assert "your earlier workspace" not in note and BUILDER.label in note
    assert "close it" not in note and "copy" not in note and old.path in note
    genv.api(BUILDER_2).workspace_close(opened.result.id, genv.op())

    mine = builder.workspace_open("t1", genv.op())  # the session that held it gets the full advice
    (note,) = [w for w in mine.warnings if old.id in w]
    assert note.startswith(f"your earlier workspace {old.id}") and "then close it" in note


def test_a_commit_retried_after_its_transaction_failed_is_reported_as_new(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store moved the head, then the transaction failed (no event, nothing recorded): the retry
    with the same op_id finds that commit and reports it as the commit's first report (an event,
    recorded), not as already landed."""
    api = genv.api(ALICE)
    api.task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('v2')\n")
    renew = genv.plane.leases.renew

    def fail(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("database gone")

    monkeypatch.setattr(genv.plane.leases, "renew", fail)
    op_id = genv.op()
    with pytest.raises(RuntimeError):
        api.workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    head = genv.plane.components.tasks.version("t1")
    assert head.id != ws.base_version and _committed(genv, head.commit) == []  # git moved, the log did not
    monkeypatch.setattr(genv.plane.leases, "renew", renew)
    retry = api.workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    assert not retry.result.already_landed and retry.result.commit == head.commit
    assert _committed(genv, head.commit) == [retry.seq]
    assert api.workspace_commit(ws.id, "edit", ws.base_commit, op_id).replayed  # recorded


def test_brief_tells_only_the_holding_session_to_close_an_expired_workspace(
    genv: Env, tmp_path: Path
) -> None:
    """G3 follow-up of C42: brief's expired-workspace item had the same flaw as the warning of
    workspace_open, addressing 'your workspace ... then close it' to every session of the user."""
    api = genv.api(ALICE)
    api.task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    old = genv.api(BUILDER).workspace_open("t1", genv.op()).result
    genv.clock.advance(genv.plane.config.leases.task_edit_ttl_s + 5)
    genv.plane.sweep()

    def item(principal: Principal) -> str:
        (found,) = [
            a for a in genv.api(principal).brief(budget_tokens=100000).attention if a.subject == old.id
        ]
        return found.summary

    holder = item(BUILDER)
    assert holder.startswith(f"your workspace {old.id}") and f"nacra ws close {old.id}" in holder
    other = item(BUILDER_2)
    assert "your workspace" not in other and "close it" not in other and "copy" not in other
    assert BUILDER.label in other and old.path in other
    assert "your workspace" not in item(ALICE)  # the user's own token is another session too
