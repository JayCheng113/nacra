"""Task versions through the control plane: dep keys of top-level files, imports and workspaces."""

from __future__ import annotations

import io
import os
import tarfile
import threading
from pathlib import Path

import pytest
from control_fakes import ALICE, ALICE_AGENT, CAROL, DEFAULT_FILES, WORKER, Env, host_facts, spec

from nacra.control.db import PROJECTION_TABLES
from nacra.control.plane import ControlPlane
from nacra.core.bundle import ScrubReport
from nacra.core.errors import Conflict, InvalidRequest, LeaseLost, OpIdReused
from nacra.core.models import (
    Classification,
    ClassKind,
    Outcome,
    OutcomeStatus,
    Role,
    TrialState,
    Verdict,
)
from nacra.tasks import GitTaskStore


@pytest.fixture
def genv(env: Env) -> Env:
    """``env`` with the real git task store (import through the API with :func:`write_task`)."""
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


def _snapshot(env: Env) -> dict[str, list[tuple]]:
    return {
        table: [tuple(row) for row in env.plane.db.query(f"SELECT * FROM {table} ORDER BY 1")]
        for table in PROJECTION_TABLES
    }


def _passed(env: Env, k: int = 2, **spec_kw):
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.task("t1", **{"agent.py": "print('v1')\n"})
    host = env.host()
    env.apply_as_human(spec(k=k, policies={"confirm": ["confirm_completed"]}, **spec_kw))
    trials = [env.commit(env.lease(host), passed=True, reward=1.0) for _ in range(k)]
    assert {t.verdict for t in trials} == {Verdict.GENUINE_PASS}
    return trials


def test_top_level_program_edit_marks_agent_evidence_stale(env: Env) -> None:
    trials = _passed(env)
    builder = env.api(ALICE)
    ws = builder.workspace_open("t1", env.op()).result
    root = env.plane.config.workspaces_dir / ws.id

    # solution/ is not an agent dependency: agent evidence stays current
    (root / "solution" / "solve.sh").write_text("echo better\n")
    first = builder.workspace_commit(ws.id, "better solution", ws.base_commit, env.op()).result
    assert first.changed == ["solution"] and first.invalidated == []
    assert all(e.current for e in env.api(ALICE).task_get("t1").evidence)

    # the program the command harness runs lives at the top level: the "other" subtree
    (root / "agent.py").write_text("print('v2')\n")
    second = builder.workspace_commit(ws.id, "new program", first.commit, env.op()).result
    assert second.changed == ["other"]
    assert sorted(second.invalidated) == sorted(t.id for t in trials)
    for t in trials:
        assert env.plane.repo.require_trial(t.id).verdict is Verdict.STALE
    detail = env.api(ALICE).task_get("t1")
    assert not any(e.current for e in detail.evidence)

    # a re-apply plans new trials for the new program
    plan = env.api(ALICE_AGENT).campaign_apply(
        spec(k=2, policies={"confirm": ["confirm_completed"]}), env.op(), dry_run=True
    )
    assert len(plan.result.create) == 2


def test_release_detail_is_kept_in_the_attempt_record(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    a = env.lease(host)
    refused = Classification(kind=ClassKind.INFRA, reason="stage-refused", retryable=False)
    detail = "task archive member 'environment/back\\\\slash.txt' has an unsafe path"
    trial = env.api(WORKER).release_trial(
        a.trial.id, a.lease.id, a.lease.epoch, refused, env.op(), detail=detail
    )
    assert trial.result.state is TrialState.FAILED  # released once, never retried
    (record,) = env.plane.repo.require_trial(a.trial.id).history
    assert record.reason == "released:stage-refused" and record.detail == detail


def test_import_warns_about_skipped_git_metadata_and_refuses_what_it_cannot_store(
    genv: Env, tmp_path: Path
) -> None:
    src = write_task(tmp_path / "t1", **{".gitignore": "*.log\n", "tests/important.log": "kept"})
    (src / "environment" / "junk" / ".git").mkdir(parents=True)
    (src / "environment" / "junk" / "a.txt").write_text("a")
    result = genv.api(ALICE).task_import("t1", str(src), genv.op())
    assert any("environment/junk/.git" in w for w in result.warnings)
    archive = genv.plane.components.tasks.archive("t1", result.result.id)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        names = set(tar.getnames())
    assert {"tests/important.log", "environment/junk/a.txt"} <= names

    os.mkfifo(src / "tests" / "pipe")
    (src / "solution" / "empty").mkdir()
    with pytest.raises(InvalidRequest) as err:
        genv.api(ALICE).task_import("t1", str(src), genv.op())
    assert set(err.value.details["paths"]) == {"tests/pipe", "solution/empty"}


def _writes_while_hashing(env: Env, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Wrap the task store's snapshot (reading and hashing the files) so that, while it runs,
    another thread commits a database write; the list gets whether that write finished during the
    snapshot (it could not while the snapshot held the write transaction)."""
    store = env.plane.components.tasks
    original = store._snapshot
    during: list[bool] = []

    def hashing(*args, **kwargs):  # type: ignore[no-untyped-def]
        done = threading.Event()

        def write() -> None:
            with env.plane.db.tx() as conn:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('probe', '1')")
            done.set()

        other = threading.Thread(target=write, daemon=True)
        other.start()
        during.append(done.wait(3))
        result = original(*args, **kwargs)
        other.join(10)
        return result

    monkeypatch.setattr(store, "_snapshot", hashing)
    return during


def test_a_slow_import_does_not_hold_the_write_transaction(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = genv.plane.components.tasks
    during = _writes_while_hashing(genv, monkeypatch)
    src = write_task(tmp_path / "t1")
    first = genv.api(ALICE).task_import("t1", str(src), genv.op()).result
    assert during == [True]  # another writer committed while the files were hashed
    assert store.version("t1").id == first.id
    # the ref move still checks if_base in the transaction
    write_task(src, **{"agent.py": "print('v2')\n"})
    with pytest.raises(Conflict):
        genv.api(ALICE).task_import("t1", str(src), genv.op(), if_base="0" * 40)
    assert store.version("t1").id == first.id


def test_reimporting_earlier_content_moves_the_head_back(genv: Env, tmp_path: Path) -> None:
    """A -> B -> A with the op_id a client derives from the content (as `nacra task import` does):
    the recorded import of A no longer holds once the head is B, so it is stale, not replayed."""
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "rv")
    a_op = "task.import:content-a"
    first = genv.api(ALICE).task_import("rv", str(src), a_op).result
    write_task(src, **{"tests/check.py": "#x\n"})
    second = genv.api(ALICE).task_import("rv", str(src), "task.import:content-b").result
    assert second.id != first.id and store.version("rv").id == second.id
    write_task(src, **{"tests/check.py": None})  # back to content A: the same op_id again
    with pytest.raises(OpIdReused) as err:
        genv.api(ALICE).task_import("rv", str(src), a_op)
    assert "moved since this import" in err.value.details["stale"] and second.id[:12] in err.value.message
    assert store.version("rv").id == second.id
    third = genv.api(ALICE).task_import("rv", str(src), "task.import:content-a-again")
    assert not third.replayed and third.result.id == first.id and store.version("rv").id == first.id
    assert third.result.commit != first.commit  # a new commit with A's tree on top of B
    # a replay that still holds (the head is the version it made) is replayed as before
    again = genv.api(ALICE).task_import("rv", str(src), a_op)
    assert again.replayed and again.result.id == store.version("rv").id


def test_a_replayed_import_reports_the_current_head_commit(genv: Env, tmp_path: Path) -> None:
    """R4-T5 / R4-NC-8: A, B, then A again makes a new head commit of A's tree; replaying the first
    import of A (it still holds: the head is its version) names that head commit, which if_base
    takes, not the first import's commit."""
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "rv")
    a_op = "task.import:content-a"
    first = genv.api(ALICE).task_import("rv", str(src), a_op).result
    write_task(src, **{"tests/check.py": "#x\n"})
    genv.api(ALICE).task_import("rv", str(src), "task.import:content-b")
    write_task(src, **{"tests/check.py": None})
    third = genv.api(ALICE).task_import("rv", str(src), "task.import:content-a-again").result
    assert third.id == first.id and third.commit != first.commit
    replay = genv.api(ALICE).task_import("rv", str(src), a_op)
    assert replay.replayed and replay.result.id == first.id
    assert replay.result.commit == third.commit == store.version("rv").commit
    write_task(src, **{"tests/check.py": "#y\n"})  # that commit is what --if-base needs
    moved = genv.api(ALICE).task_import("rv", str(src), genv.op(), if_base=replay.result.commit)
    assert not moved.replayed and store.version("rv").id == moved.result.id


def test_resending_an_import_after_another_user_moved_the_head_is_refused(genv: Env, tmp_path: Path) -> None:
    """alice's import was applied but its answer was lost; carol imported since. Sending alice's
    import again (its op_id, as the CLI's resend advice says) must not silently move the head back
    over carol's version and turn her evidence STALE: it is a conflict naming carol, and an import
    that names carol's head (if_base) replaces it deliberately."""
    store = genv.plane.components.tasks
    a_dir, b_dir = write_task(tmp_path / "a"), write_task(tmp_path / "b", **{"tests/check.py": "#b\n"})
    a_op = "task.import:alice-a"
    first = genv.api(ALICE).task_import("t", str(a_dir), a_op).result  # the answer is lost
    theirs = genv.api(CAROL).task_import("t", str(b_dir), "task.import:carol-b").result
    with pytest.raises(Conflict) as err:
        genv.api(ALICE).task_import("t", str(a_dir), a_op)
    assert not isinstance(err.value, OpIdReused)  # not stale: a client must not re-send it re-keyed
    assert err.value.details["moved_by"] == "carol" and err.value.details["reason"] == "task_moved"
    assert err.value.details["current"] == theirs.commit and "--if-base" in err.value.details["fix"]
    assert store.version("t").id == theirs.id
    replaced = genv.api(ALICE).task_import("t", str(a_dir), "task.import:alice-a-2", if_base=theirs.commit)
    assert replaced.result.id == first.id and store.version("t").id == first.id


def test_a_slow_workspace_commit_does_not_hold_the_write_transaction(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = genv.plane.components.tasks
    genv.api(ALICE).task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    during = _writes_while_hashing(genv, monkeypatch)
    (Path(ws.path) / "agent.py").write_text("print('ws')\n")
    commit = genv.api(ALICE).workspace_commit(ws.id, "edit", ws.base_commit, genv.op()).result
    assert during == [True]
    assert store.version("t1").id == commit.version and commit.changed == ["other"]


def test_a_replayed_workspace_commit_does_not_hash_inside_the_write_transaction(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genv.api(ALICE).task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('ws')\n")
    op_id = genv.op()
    assert not genv.api(ALICE).workspace_commit(ws.id, "edit", ws.base_commit, op_id).replayed
    during = _writes_while_hashing(genv, monkeypatch)
    # a client whose commit timed out sends it again: the op_id's stale check hashes the files
    again = genv.api(ALICE).workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    assert again.replayed and during == [True]  # outside the transaction
    (Path(ws.path) / "agent.py").write_text("print('changed')\n")
    with pytest.raises(OpIdReused):  # the files changed since: still stale
        genv.api(ALICE).workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    assert during == [True, True]


def test_a_rebase_while_a_commit_hashes_does_not_revert_the_head(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1")
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('agent edit')\n")
    write_task(src, **{"tests/test.sh": "echo H2-CHANGE\n"})  # the head moves meanwhile
    h2 = genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True).result
    original = store.snapshot_workspace

    def slow_snapshot(workspace, **kwargs):  # type: ignore[no-untyped-def]
        snap = original(workspace, **kwargs)
        # while the commit hashes (outside the transaction), the holder's rebase request completes
        rebase = threading.Thread(target=lambda: genv.api(ALICE).workspace_rebase(ws.id, genv.op()))
        rebase.start()
        rebase.join(30)
        return snap

    monkeypatch.setattr(store, "snapshot_workspace", slow_snapshot)
    op_id = genv.op()
    with pytest.raises(Conflict) as err:  # the snapshot predates the rebase: never committed as is
        genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, op_id)
    assert err.value.details["workspace_moved"]["to"] == h2.commit == err.value.details["current"]
    assert store.version("t1").id == h2.id  # the head (and its change) is untouched
    monkeypatch.setattr(store, "snapshot_workspace", original)
    # the same request again commits the rebased files: the head's change and the agent's edit
    commit = genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, op_id).result
    head = store.version("t1")
    assert commit.version == head.id
    with tarfile.open(fileobj=io.BytesIO(store.archive("t1", head.id))) as tar:
        member = tar.extractfile("tests/test.sh")
        agent = tar.extractfile("agent.py")
        assert member is not None and agent is not None
        assert b"H2-CHANGE" in member.read() and b"agent edit" in agent.read()  # both changes kept


def _file_work_depths(env: Env, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[int]]:
    """Wrap the git task store's per-file work (writing a tree's files, hashing files into an index,
    writing a merge back, reading a file to compare it) so that each call records the database
    transaction depth it ran at (0: outside any transaction)."""
    store = env.plane.components.tasks
    depths: dict[str, list[int]] = {}
    for name in ("_write_tree", "_snapshot", "_index_workspace", "_sync_workspace", "_disk_entry"):
        original = getattr(store, name)

        def wrapped(*args, _name=name, _original=original, **kwargs):  # type: ignore[no-untyped-def]
            depths.setdefault(_name, []).append(env.plane.db._depth)
            return _original(*args, **kwargs)

        monkeypatch.setattr(store, name, wrapped)
    return depths


def test_workspace_open_and_rebase_do_no_file_work_in_the_transaction(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1")
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    depths = _file_work_depths(genv, monkeypatch)
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    assert {"_write_tree", "_index_workspace"} <= set(depths)
    assert all(d == 0 for found in depths.values() for d in found), depths
    assert not (genv.plane.config.workspaces_dir / ".staging").exists()  # adopted with a rename
    (Path(ws.path) / "agent.py").write_text("print('agent edit')\n")
    write_task(src, **{"tests/test.sh": "echo H2-CHANGE\n"})
    h2 = genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True).result
    depths.clear()
    rebased = genv.api(ALICE).workspace_rebase(ws.id, genv.op())
    assert {"_snapshot", "_sync_workspace"} <= set(depths)
    assert all(d == 0 for found in depths.values() for d in found), depths
    assert rebased.result.workspace.base_commit == h2.commit and not rebased.warnings
    assert "H2-CHANGE" in (Path(ws.path) / "tests/test.sh").read_text()  # written back
    assert (Path(ws.path) / "agent.py").read_text() == "print('agent edit')\n"
    commit = genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, genv.op()).result
    assert store.version("t1").id == commit.version


def test_a_merge_commit_and_an_open_on_a_moved_head_write_files_after_the_transaction(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-T3: a merge commit (the head changed files the workspace did not) and an open whose head
    moved while its files were staged write the head's files after the write transaction, so a big
    file never stalls other writers; an edit made before that write-back is kept and named."""
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1", **{"environment/big.bin": "a" * 4096})
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    (Path(ws.path) / "tests" / "wb.txt").write_text("mine\n")
    write_task(src, **{"environment/big.bin": "b" * 4096, "tests/test.sh": "echo H2\n"})
    h2 = genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True).result
    depths = _file_work_depths(genv, monkeypatch)
    original = store.commit_workspace

    def then_edit(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = original(*args, **kwargs)  # inside the transaction: the files are not written yet
        assert (Path(ws.path) / "environment" / "big.bin").read_text() == "a" * 4096
        (Path(ws.path) / "tests" / "test.sh").write_text("edited meanwhile\n")
        return result

    monkeypatch.setattr(store, "commit_workspace", then_edit)
    commit = genv.api(ALICE).workspace_commit(ws.id, "merge", h2.commit, genv.op())
    assert commit.result.version == store.version("t1").id
    assert depths["_sync_workspace"] and all(d == 0 for d in depths["_sync_workspace"]), depths
    assert all(d == 0 for d in depths.get("_disk_entry", [])), depths  # nothing hashed in the transaction
    assert (Path(ws.path) / "environment" / "big.bin").read_text() == "b" * 4096
    assert (Path(ws.path) / "tests" / "test.sh").read_text() == "edited meanwhile\n"  # kept
    assert any("tests/test.sh" in w and "left as you edited them" in w for w in commit.warnings)
    genv.api(ALICE).workspace_close(ws.id, genv.op())
    monkeypatch.setattr(store, "commit_workspace", original)

    staged = store.prepare_workspace

    def head_moves_meanwhile(task, **kwargs):  # type: ignore[no-untyped-def]
        stage = staged(task, **kwargs)
        write_task(src, **{"environment/big.bin": "c" * 4096})
        genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True)
        return stage

    monkeypatch.setattr(store, "prepare_workspace", head_moves_meanwhile)
    depths.clear()
    opened = genv.api(ALICE).workspace_open("t1", genv.op()).result
    assert depths["_sync_workspace"] and all(d == 0 for d in depths["_sync_workspace"]), depths
    assert (Path(opened.path) / "environment" / "big.bin").read_text() == "c" * 4096
    assert opened.base_commit == store.version("t1").commit


def test_a_rebase_write_back_that_failed_runs_before_the_next_read(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1")
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('agent edit')\n")
    write_task(src, **{"tests/test.sh": "echo H2-CHANGE\n"})
    h2 = genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True).result

    def disk_full(workspace):  # type: ignore[no-untyped-def]
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store, "sync_workspace_files", disk_full)
    rebased = genv.api(ALICE).workspace_rebase(ws.id, genv.op())
    assert rebased.result.workspace.base_commit == h2.commit
    note = next(w for w in rebased.warnings if "not on its new base yet" in w)
    assert "No space left on device" in note and "OSError" not in note  # in words, no class name
    assert "H2-CHANGE" not in (Path(ws.path) / "tests/test.sh").read_text()  # still owed
    monkeypatch.undo()
    # the commit's snapshot runs the owed write-back first: the head's change is not reverted
    commit = genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, genv.op()).result
    with tarfile.open(fileobj=io.BytesIO(store.archive("t1", commit.version))) as tar:
        member = tar.extractfile("tests/test.sh")
        agent = tar.extractfile("agent.py")
        assert member is not None and agent is not None
        assert b"H2-CHANGE" in member.read() and b"agent edit" in agent.read()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into read-only directories")
def test_a_write_back_the_workspace_refuses_is_a_conflict_with_a_fix(genv: Env, tmp_path: Path) -> None:
    """A write-back that fails for a reason no editor's change explains (a directory the agent made
    read-only) makes each later read of the workspace refuse with a Conflict that names the error
    and the directory, with a fix, instead of a raw PermissionError; once the directory is writable
    again the owed write-back runs and the commit takes it (R5, C01 follow-up)."""
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1")
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    (Path(ws.path) / "agent.py").write_text("print('agent edit')\n")
    write_task(src, **{"tests/test.sh": "echo H2-CHANGE\n"})
    h2 = genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True).result
    tests_dir = Path(ws.path) / "tests"
    tests_dir.chmod(0o555)  # the agent made it read-only
    try:
        rebased = genv.api(ALICE).workspace_rebase(ws.id, genv.op())
        note = next(w for w in rebased.warnings if "not on its new base yet" in w)
        assert "failed (Permission denied in tests)" in note and ".nacra-wb-" not in note
        for _ in range(2):  # every later read refuses the same way while the cause stays
            with pytest.raises(Conflict) as refused:
                genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, genv.op())
            err = refused.value
            assert "Permission denied in tests" in err.message and "stay owed" in err.message
            assert err.details["errno"] == "EACCES" and err.details["workspace"] == ws.id
            assert err.details["write_back_error"] == "Permission denied in tests"
            assert "chmod u+w" in err.details["fix"]
            assert ".nacra-wb-" not in str(err.to_dict())
        assert [p.name for p in tests_dir.iterdir()] == ["test.sh"]  # no temporary file left behind
    finally:
        tests_dir.chmod(0o755)
    commit = genv.api(ALICE).workspace_commit(ws.id, "edit", h2.commit, genv.op()).result
    with tarfile.open(fileobj=io.BytesIO(store.archive("t1", commit.version))) as tar:
        member = tar.extractfile("tests/test.sh")
        agent = tar.extractfile("agent.py")
        assert member is not None and agent is not None
        assert b"H2-CHANGE" in member.read() and b"agent edit" in agent.read()


def test_a_rebase_whose_workspace_moved_meanwhile_is_refused(
    genv: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge is made before the transaction; a commit of the same workspace that lands in
    between moves its base, and the rebase is then refused rather than recorded on the old base."""
    store = genv.plane.components.tasks
    src = write_task(tmp_path / "t1")
    genv.api(ALICE).task_import("t1", str(src), genv.op())
    ws = genv.api(ALICE).workspace_open("t1", genv.op()).result
    write_task(src, **{"tests/test.sh": "echo H2-CHANGE\n"})
    genv.api(ALICE).task_import("t1", str(src), genv.op(), force=True)
    original = store.prepare_rebase

    def slow_prepare(workspace, **kwargs):  # type: ignore[no-untyped-def]
        plan = original(workspace, **kwargs)
        # while the rebase merges (outside the transaction), the holder's own rebase lands first
        monkeypatch.setattr(store, "prepare_rebase", original)
        genv.api(ALICE).workspace_rebase(ws.id, genv.op())
        return plan

    monkeypatch.setattr(store, "prepare_rebase", slow_prepare)
    with pytest.raises(Conflict) as err:
        genv.api(ALICE).workspace_rebase(ws.id, genv.op())
    assert err.value.details["workspace_moved"]["from"] == ws.base_commit
    assert "H2-CHANGE" in (Path(ws.path) / "tests/test.sh").read_text()  # the first one's files


# ------------------------------------------------------------------------- crash between git and SQLite


class _Crash(RuntimeError):
    pass


def test_a_crash_after_the_head_moved_is_recovered_at_start(env: Env, tmp_path: Path) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    env.apply_as_human(spec(k=2, kinds=["agent", "oracle"], policies={"confirm": ["confirm_completed"]}))
    trials = [env.commit(env.lease(host), passed=True, reward=1.0) for _ in range(4)]
    assert {t.verdict for t in trials} == {Verdict.GENUINE_PASS}

    # the store moves the head, then the process dies before the SQLite transaction commits
    (src / "tests" / "test.sh").write_text("exit 1\n")
    append = env.plane.events.append

    def crash(kind, **kw):
        if kind == "task.version_created":
            raise _Crash("killed")
        return append(kind, **kw)

    env.plane.events.append = crash  # type: ignore[method-assign]
    op_id = env.op("task.import")
    with pytest.raises(_Crash):
        env.api(ALICE).task_import("t1", str(src), op_id, labels={"suite": "toy"})
    env.plane.events.append = append  # type: ignore[method-assign]
    moved = env.tasks.version("t1")
    assert env.plane.repo.task_head("t1")["version"] != moved.id  # git moved, the log did not
    assert all(env.plane.repo.require_trial(t.id).verdict is Verdict.GENUINE_PASS for t in trials)

    # restart: the start reconciles git heads with the event log
    env.plane.close()
    plane = ControlPlane(env.plane.config, env.plane.components, clock=env.clock)
    plane.start()
    try:
        (event,) = plane.events.read(0, ["task.version_created"])[-1:]
        assert event.data["origin"] == "recovered" and event.principal.role is Role.SYSTEM
        assert event.data["version"] == moved.id and event.data["changed"] == ["tests"]
        assert sorted(event.data["invalidated"]) == sorted(t.id for t in trials)
        for t in trials:
            stored = plane.repo.require_trial(t.id)
            assert stored.verdict is Verdict.STALE and stored.reward is None
            ingested = [x for x in env.catalog.ingested if x.id == t.id][-1]
            assert ingested.verdict is Verdict.STALE and ingested.reward is None
        assert plane.repo.task_head("t1")["version"] == moved.id

        # the client's retry with the same op_id runs again and marks nothing twice
        retry = plane.api(ALICE).task_import("t1", str(src), op_id, labels={"suite": "toy"})
        assert not retry.replayed and retry.result.id == moved.id
        last = plane.events.read(0, ["task.version_created"])[-1]
        assert last.data["previous"] == moved.id and last.data["invalidated"] == []
        stale_records = [v for v in env.catalog.verdicts if v.verdict is Verdict.STALE]
        assert sorted(v.trial for v in stale_records) == sorted(t.id for t in trials)
        assert plane.reconcile_task_heads() == []  # nothing left to recover
    finally:
        plane.close()


def test_stale_marking_catches_evidence_an_earlier_move_left_unmarked(env: Env, tmp_path: Path) -> None:
    trials = _passed(env)
    # the head moves outside any event (for example a push to tasks.git)
    env.task("t1", **{"agent.py": "print('v1')\n", "tests/test.sh": "exit 1\n"})
    ws = env.api(ALICE).workspace_open("t1", env.op()).result
    commit = env.api(ALICE).workspace_commit(ws.id, "no change", ws.base_commit, env.op()).result
    assert commit.tree_identical and sorted(commit.invalidated) == sorted(t.id for t in trials)


def test_task_heads_are_a_projection_of_the_log(env: Env, tmp_path: Path) -> None:
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op())
    ws = env.api(ALICE).workspace_open("t1", env.op()).result
    (env.plane.config.workspaces_dir / ws.id / "tests" / "test.sh").write_text("exit 1\n")
    commit = env.api(ALICE).workspace_commit(ws.id, "harder", ws.base_commit, env.op()).result
    noop = env.api(ALICE).workspace_commit(ws.id, "nothing", commit.commit, env.op()).result
    assert noop.tree_identical
    head = env.plane.repo.task_head("t1")
    assert (head["version"], head["origin"], head["workspace"]) == (commit.version, "workspace", ws.id)
    before = [tuple(r) for r in env.plane.db.query("SELECT * FROM task_heads ORDER BY task")]
    env.plane.projector.rebuild(env.plane.db)
    assert [tuple(r) for r in env.plane.db.query("SELECT * FROM task_heads ORDER BY task")] == before


# ------------------------------------------------------------------------------- imports and leases


def test_import_does_not_silently_revert_a_workspace_commit(env: Env, tmp_path: Path) -> None:
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op())
    ws = env.api(ALICE).workspace_open("t1", env.op()).result
    (env.plane.config.workspaces_dir / ws.id / "agent.py").write_text("print('fixed')\n")
    commit = env.api(ALICE).workspace_commit(ws.id, "fix", ws.base_commit, env.op()).result
    env.api(ALICE).workspace_close(ws.id, env.op())

    with pytest.raises(Conflict) as err:  # a plain re-import of the old directory would revert it
        env.api(ALICE).task_import("t1", str(src), env.op())
    assert err.value.details["workspace"] == ws.id and err.value.details["current"] == commit.commit
    assert env.tasks.version("t1").id == commit.version

    with pytest.raises(Conflict):  # if_base must be the head
        env.api(ALICE).task_import("t1", str(src), env.op(), if_base=ws.base_commit)
    forced = env.api(ALICE).task_import("t1", str(src), env.op(), force=True)
    assert any("last moved by workspace" in w and ws.id in w for w in forced.warnings)
    assert env.plane.repo.task_head("t1")["origin"] == "import"

    # once checked, if_base=<head> replaces a workspace-made head without force
    ws2 = env.api(ALICE).workspace_open("t1", env.op()).result
    (env.plane.config.workspaces_dir / ws2.id / "agent.py").write_text("print('again')\n")
    second = env.api(ALICE).workspace_commit(ws2.id, "again", ws2.base_commit, env.op()).result
    env.api(ALICE).workspace_close(ws2.id, env.op())
    replaced = env.api(ALICE).task_import("t1", str(src), env.op(), if_base=second.commit)
    assert replaced.warnings == [] and replaced.result.id != second.version


def test_after_a_revert_the_head_version_names_the_head_commit(genv: Env, tmp_path: Path) -> None:
    store, api = genv.plane.components.tasks, genv.api(ALICE)
    src = write_task(tmp_path / "t1", **{"agent.py": "print('v1')\n"})
    v1 = api.task_import("t1", str(src), genv.op()).result
    write_task(src, **{"agent.py": "print('v2')\n"})
    api.task_import("t1", str(src), genv.op())
    write_task(src, **{"agent.py": "print('v1')\n"})
    reverted = api.task_import("t1", str(src), genv.op()).result
    head = store.get("t1").head_commit
    assert reverted.id == v1.id and reverted.commit == head != v1.commit
    assert reverted.first_commit == v1.commit
    assert genv.plane.repo.task_head("t1")["commit"] == head  # the event and the projection agree
    shown = api.task_get("t1")
    assert shown.version.commit == head
    write_task(src, **{"agent.py": "print('v3')\n"})
    moved = api.task_import("t1", str(src), genv.op(), if_base=shown.version.commit)
    assert moved.result.commit == store.get("t1").head_commit != head


def test_import_respects_another_principals_task_edit_lease(env: Env, tmp_path: Path) -> None:
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op())
    carol_ws = env.api(CAROL).workspace_open("t1", env.op()).result
    (src / "tests" / "test.sh").write_text("exit 1\n")
    with pytest.raises(Conflict) as err:
        env.api(ALICE).task_import("t1", str(src), env.op(), force=True)  # force never overrides a lease
    details = err.value.details
    assert details["workspace"] == carol_ws.id and details["rule"] == "core.task.edit_lease"
    env.api(CAROL).workspace_close(carol_ws.id, env.op())
    assert env.api(ALICE).task_import("t1", str(src), env.op()).result.id == env.tasks.version("t1").id

    own = env.api(ALICE).workspace_open("t1", env.op()).result  # the importer's own workspace: a warning
    (src / "tests" / "test.sh").write_text("exit 2\n")
    result = env.api(ALICE).task_import("t1", str(src), env.op())
    assert any(own.id in w and "older head" in w for w in result.warnings)


# ------------------------------------------------------------------------------- workspace commits


def test_a_no_op_commit_is_not_recorded_so_the_same_op_id_commits_after_an_edit(env: Env) -> None:
    trials = _passed(env)
    api = env.api(ALICE)
    ws = api.workspace_open("t1", env.op()).result
    op_id = "workspace.commit:same-inputs"
    noop = api.workspace_commit(ws.id, "fix tests", ws.base_commit, op_id)
    assert noop.result.tree_identical and not noop.replayed
    assert env.tasks.head_commit["t1"] == ws.base_commit  # nothing was written

    (env.plane.config.workspaces_dir / ws.id / "tests" / "test.sh").write_text("exit 1\n")
    real = api.workspace_commit(ws.id, "fix tests", ws.base_commit, op_id)
    assert not real.replayed and not real.result.tree_identical
    assert real.result.changed == ["tests"]
    assert sorted(real.result.invalidated) == sorted(t.id for t in trials)
    again = api.workspace_commit(ws.id, "fix tests", ws.base_commit, op_id)  # a real commit replays
    assert again.replayed and again.result == real.result


def test_rebase_writes_conflict_markers_and_the_resolved_commit_succeeds(genv: Env, tmp_path: Path) -> None:
    api = genv.api(ALICE)
    src = write_task(tmp_path / "t1", **{"tests/test.sh": "line1\nline2\nline3\n"})
    api.task_import("t1", str(src), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    root = Path(ws.path)
    (root / "tests" / "test.sh").write_text("line1\nmine\nline3\n")
    (src / "tests" / "test.sh").write_text("line1\ntheirs\nline3\n")  # the head moves meanwhile
    head = api.task_import("t1", str(src), genv.op()).result

    with pytest.raises(Conflict) as err:
        api.workspace_commit(ws.id, "mine", ws.base_commit, genv.op())
    assert "workspace_rebase" in err.value.message and err.value.details["current"] == head.commit
    with pytest.raises(Conflict) as err:  # the 3-way merge conflicts
        api.workspace_commit(ws.id, "mine", head.commit, genv.op())
    assert "ws rebase" in err.value.details["preview"]["hint"]

    rebased = api.workspace_rebase(ws.id, genv.op())
    assert not rebased.result.clean and rebased.result.conflicts == ["tests/test.sh"]
    assert rebased.result.workspace.base_commit == head.commit and rebased.warnings
    text = (root / "tests" / "test.sh").read_text()
    assert "<<<<<<<" in text and "mine" in text and "theirs" in text
    (listed,) = api.workspace_list(task="t1")
    assert listed.workspace.base_commit == head.commit and listed.lease == "active"

    (root / "tests" / "test.sh").write_text("line1\nmine and theirs\nline3\n")
    commit = api.workspace_commit(ws.id, "resolved", head.commit, genv.op()).result
    assert commit.changed == ["tests"] and not commit.tree_identical
    assert genv.plane.components.tasks.version("t1").id == commit.version

    def rows() -> list[tuple]:
        db = genv.plane.db
        return [tuple(r) for t in ("workspaces", "task_heads") for r in db.query(f"SELECT * FROM {t}")]

    before = rows()
    genv.plane.projector.rebuild(genv.plane.db)
    assert rows() == before


def test_a_rebase_keeps_a_binary_edit_and_the_commit_warns_it_replaces_the_heads(
    genv: Env, tmp_path: Path
) -> None:
    """R4-T1 through the API: the rebase warning names the path git could not mark and where the
    head's version is; the commit that lands the workspace's version warns once."""
    api = genv.api(ALICE)
    src = write_task(tmp_path / "t1")
    (src / "tests" / "blob.bin").write_bytes(b"\x00BASE\x00" * 32)
    api.task_import("t1", str(src), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    root = Path(ws.path)
    (root / "tests" / "blob.bin").write_bytes(b"\x00OURS\x00" * 32)
    (src / "tests" / "blob.bin").write_bytes(b"\x00HEAD\x00" * 32)
    head = api.task_import("t1", str(src), genv.op(), force=True).result

    rebased = api.workspace_rebase(ws.id, genv.op())
    assert rebased.result.conflicts == [] and not rebased.result.clean
    assert [(u.path, u.kind) for u in rebased.result.unmerged] == [("tests/blob.bin", "binary")]
    assert (root / "tests" / "blob.bin").read_bytes() == b"\x00OURS\x00" * 32
    (unmerged,) = [w for w in rebased.warnings if "could not be merged" in w]
    assert "tests/blob.bin (binary)" in unmerged and f"commit {head.commit}" in unmerged
    assert any("from before this rebase stay in commit" in w for w in rebased.warnings)
    event = genv.plane.events.get(rebased.seq)
    assert event is not None and event.data["rebase"]["unmerged"] == [
        {"path": "tests/blob.bin", "kind": "binary"}
    ]

    commit = api.workspace_commit(ws.id, "mine", head.commit, genv.op())
    assert any(
        "tests/blob.bin (binary)" in w and "replacing the head's version" in w for w in commit.warnings
    )
    with tarfile.open(
        fileobj=io.BytesIO(genv.plane.components.tasks.archive("t1", commit.result.version))
    ) as tar:
        member = tar.extractfile("tests/blob.bin")
        assert member is not None and member.read() == b"\x00OURS\x00" * 32


def test_expired_workspaces_are_announced_listed_and_closable(genv: Env, tmp_path: Path) -> None:
    api = genv.api(ALICE)
    src = write_task(tmp_path / "t1")
    api.task_import("t1", str(src), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    (Path(ws.path) / "tests" / "test.sh").write_text("unsaved edit\n")
    genv.clock.advance(genv.plane.config.leases.task_edit_ttl_s + 1)
    genv.plane.sweep()

    (event,) = genv.plane.events.read(0, ["workspace.expired"])
    assert event.subject == ws.id and event.principal.role is Role.SYSTEM
    assert event.data["path"] == ws.path
    attention = [a for a in api.brief(budget_tokens=100000).attention if a.kind == "workspace"]
    assert [a.subject for a in attention] == [ws.id] and ws.path in attention[0].summary
    others = [a for a in genv.api(CAROL).brief(budget_tokens=100000).attention if a.kind == "workspace"]
    assert [a.summary for a in others] == ["1 expired workspace(s) of other users"]
    assert [(w.workspace.id, w.lease) for w in api.workspace_list()] == [(ws.id, "expired")]
    with pytest.raises(LeaseLost):
        api.workspace_commit(ws.id, "late", ws.base_commit, genv.op())

    reopened = api.workspace_open("t1", genv.op())
    assert reopened.result.id != ws.id
    assert any(ws.id in w and ws.path in w for w in reopened.warnings)
    assert (Path(ws.path) / "tests" / "test.sh").read_text() == "unsaved edit\n"  # kept for recovery

    api.workspace_close(ws.id, genv.op())
    assert not Path(ws.path).exists()
    store = genv.plane.components.tasks
    assert store._git.rev_parse(store.draft_ref("t1", ws.id)) is None
    assert [w.workspace.id for w in api.workspace_list()] == [reopened.result.id]


def test_an_expired_workspace_says_how_to_continue(genv: Env, tmp_path: Path) -> None:
    api = genv.api(ALICE)
    api.task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    genv.clock.advance(genv.plane.config.leases.task_edit_ttl_s + 1)
    for call in (
        lambda: api.workspace_commit(ws.id, "late", ws.base_commit, genv.op()),
        lambda: api.workspace_rebase(ws.id, genv.op()),
    ):
        with pytest.raises(LeaseLost) as err:
            call()
        assert f"workspace {ws.id} expired" in err.value.message
        fix = err.value.details["fix"]
        assert "workspace_open" in fix and "nacra ws open t1" in fix and ws.path in fix
        assert "workspace_close" in fix and f"nacra ws close {ws.id}" in fix
        assert err.value.details["workspace"] == ws.id
    reopened = api.workspace_open("t1", genv.op())
    (warning,) = [w for w in reopened.warnings if ws.id in w]
    assert f"workspace_close; CLI: nacra ws close {ws.id}" in warning


def test_maintain_tasks_runs_the_stores_gc_when_it_has_one(genv: Env, tmp_path: Path) -> None:
    store = genv.plane.components.tasks
    genv.api(ALICE).task_import("t1", str(write_task(tmp_path / "t1")), genv.op())
    assert genv.plane.maintain_tasks() is False  # under git's gc.auto
    store._git.run("config", "gc.auto", "1")
    assert genv.plane.maintain_tasks() is True and store.object_counts()["packs"] >= 1

    def broken() -> bool:
        raise RuntimeError("disk full")

    store.maintain = broken  # never raises into the sweeper
    assert genv.plane.maintain_tasks() is False


def test_workspace_routes_over_http(env: Env) -> None:
    from starlette.testclient import TestClient

    from nacra.control.app import create_app
    from nacra.control.client import HttpControlClient

    env.task("t1")
    owner = env.plane.repo.tokens("alice")[0]
    token = env.api(ALICE.model_copy(update={"token_id": owner.id})).token_create(Role.OWNER, env.op())
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        client = HttpControlClient("http://testserver", token.result.token, http=http)
        ws = client.workspace_open("t1", env.op()).result
        (listed,) = client.workspace_list(task="t1")
        assert listed.workspace.id == ws.id and listed.lease == "active"
        assert client.workspace_list(task="t2") == []
        rebased = client.workspace_rebase(ws.id, env.op()).result
        assert rebased.clean and rebased.workspace.base_commit == ws.base_commit


# ------------------------------------------------------------------- evidence of a task that moved


def _confirmed(**extra):  # type: ignore[no-untyped-def]
    return spec(k=1, policies={"confirm": ["confirm_completed"]}, **extra)


def _stats(env: Env, campaign: str = "camp"):  # type: ignore[no-untyped-def]
    (stats,) = env.api(ALICE).campaign_get(campaign).stats
    return stats


def test_a_trial_committed_after_its_task_moved_is_stale(env: Env, tmp_path: Path) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    env.apply_as_human(_confirmed())
    a = env.lease(host)
    assert a is not None
    (src / "tests" / "test.sh").write_text("test -s hello.txt\n")  # the task moves while it runs
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})

    committed = env.api(WORKER).commit_trial(
        a.trial.id,
        a.lease.id,
        a.lease.epoch,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
        classification=Classification(kind=ClassKind.OK),
        bundle=env.upload(a),
        scrub=ScrubReport(clean=True, scanned_files=2),
        facts_digest=host_facts().digest(),
        op_id=env.op("trial.commit"),
    )
    trial = committed.result
    assert trial.state is TrialState.COMMITTED and trial.verdict is Verdict.STALE and trial.reward is None
    assert any("STALE" in w and "tests" in w for w in committed.warnings)
    (event,) = env.plane.events.read(0, ["trial.committed"])
    assert [r["verdict"] for r in [event.data["record"], *event.data["stale"]]] == ["GENUINE_PASS", "STALE"]
    assert [v.verdict for v in env.catalog.verdicts if v.trial == trial.id] == [
        Verdict.GENUINE_PASS,
        Verdict.STALE,
    ]
    assert env.catalog.ingested[-1].verdict is Verdict.STALE
    stats = _stats(env)
    assert (stats.genuine_pass, stats.stale) == (0, 1)
    assert env.api(ALICE).task_get("t1").stale == [trial.id]

    # a re-apply creates exactly one trial for the head, which then counts once
    plan = env.api(ALICE_AGENT).campaign_apply(_confirmed(), env.op(), dry_run=False).result
    assert len(plan.create) == 1
    assert env.commit(env.lease(host)).verdict is Verdict.GENUINE_PASS
    stats = _stats(env)
    assert (stats.genuine_pass, stats.stale) == (1, 1)

    before = _snapshot(env)  # projections stay a function of the log
    env.plane.projector.rebuild(env.plane.db)
    assert _snapshot(env) == before


def test_ratifying_a_pending_trial_of_an_old_version_marks_it_stale(env: Env, tmp_path: Path) -> None:
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    env.apply(spec(k=1))
    trial = env.commit(env.lease(host))  # no confirm policy: an open GENUINE_PASS proposal
    assert trial.verdict is Verdict.PENDING and trial.proposal is not None
    (src / "tests" / "test.sh").write_text("test -s hello.txt\n")
    moved = env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    assert moved.result.id != trial.spec.task_version  # nothing to mark yet: the trial is PENDING

    ratified = env.api(ALICE).verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op())
    assert ratified.result.verdict is Verdict.GENUINE_PASS  # the ratified record ...
    assert any("STALE" in w for w in ratified.warnings)
    stored = env.plane.repo.require_trial(trial.id)
    assert stored.verdict is Verdict.STALE and stored.reward is None  # ... and the STALE it owes
    (event,) = env.plane.events.read(0, ["verdict.ratified"])
    assert [r["verdict"] for r in event.data["stale"]] == ["STALE"]
    assert (_stats(env).genuine_pass, _stats(env).stale) == (0, 1)


def test_an_agent_trial_committed_after_only_solution_changed_stays_genuine(env: Env, tmp_path: Path) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    env.apply_as_human(_confirmed())
    a = env.lease(host)
    (src / "solution" / "solve.sh").write_text("echo better > hello.txt\n")  # not an agent dependency
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    trial = env.commit(a)
    assert trial.verdict is Verdict.GENUINE_PASS and trial.reward == 1.0
    (event,) = env.plane.events.read(0, ["trial.committed"])
    assert event.data["stale"] == []


def test_reverting_a_task_replans_its_stale_evidence(env: Env, tmp_path: Path) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    env.apply_as_human(_confirmed())
    first = env.commit(env.lease(host))
    original = (src / "tests" / "test.sh").read_text()
    (src / "tests" / "test.sh").write_text("test -s hello.txt\n")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    assert env.plane.repo.require_trial(first.id).verdict is Verdict.STALE
    (src / "tests" / "test.sh").write_text(original)  # the revert: the dep key is the trial's again
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    assert env.tasks.version("t1").dep_key(first.spec.kind) == first.spec.dep_key

    plan = env.api(ALICE_AGENT).campaign_apply(_confirmed(), env.op(), dry_run=False).result
    assert [p.key for p in plan.create] == [first.key] and plan.keep == 0
    assert any("re-running 1 STALE" in w for w in plan.warnings)
    again = env.commit(env.lease(host))
    assert again.key == first.key and again.verdict is Verdict.GENUINE_PASS
    stats = _stats(env)
    assert (stats.genuine_pass, stats.stale) == (1, 1)
    assert env.api(ALICE_AGENT).campaign_apply(_confirmed(), env.op(), dry_run=True).result.create == []


def test_staling_the_evidence_of_a_decided_task_reopens_it(env: Env, tmp_path: Path) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.policy("passes", "qualify", "arm('model-a').genuine_pass >= 1")
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    host = env.host()
    decided = spec(
        k=2, policies={"confirm": ["confirm_completed"], "qualify": ["passes"]}, stop_when="decided"
    )
    env.apply_as_human(decided)
    first = env.commit(env.lease(host))
    assert env.plane.repo.campaign("camp").decided == {"t1": True}  # and the second trial is cancelled
    (event,) = env.plane.events.read(0, ["campaign.decided"])
    assert event.data["task_version"] == first.spec.task_version

    (src / "tests" / "test.sh").write_text("test -s hello.txt\n")
    env.api(ALICE).task_import("t1", str(src), env.op(), labels={"suite": "toy"})
    assert env.plane.repo.require_trial(first.id).verdict is Verdict.STALE
    assert env.plane.repo.campaign("camp").decided == {}  # the decision expired with its evidence
    assert env.api(ALICE).campaign_get("camp").qualified == {"t1": False}  # re-evaluated, not the old True

    plan = env.api(ALICE_AGENT).campaign_apply(decided, env.op(), dry_run=False).result
    assert len(plan.create) == 2 and not any("stop_when" in w for w in plan.warnings)
    second = env.commit(env.lease(host))
    assert env.plane.repo.campaign("camp").decided == {"t1": True}  # decided again, on the new version
    last = env.plane.events.read(0, ["campaign.decided"])[-1]
    assert last.data["task_version"] == second.spec.task_version != first.spec.task_version

    before = _snapshot(env)
    env.plane.projector.rebuild(env.plane.db)
    assert _snapshot(env) == before


def test_a_second_edit_committed_with_the_same_op_id_is_not_replayed(genv: Env, tmp_path: Path) -> None:
    env = genv
    builder = env.api(ALICE)
    builder.task_import("t1", str(write_task(tmp_path / "t1")), env.op("task.import"))
    ws = builder.workspace_open("t1", env.op("workspace.open")).result
    solve = env.plane.config.workspaces_dir / ws.id / "solution" / "solve.sh"
    op_id = "workspace.commit:edit"  # (workspace, if_base, message): the same for both edits
    solve.write_text("echo one > hello.txt\n")
    first = builder.workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    assert not first.replayed and not first.result.tree_identical
    assert builder.workspace_commit(ws.id, "edit", ws.base_commit, op_id).replayed  # files unchanged
    solve.write_text("echo two > hello.txt\n")
    with pytest.raises(OpIdReused) as err:  # never "committed" while the second edit is not
        builder.workspace_commit(ws.id, "edit", ws.base_commit, op_id)
    assert "files changed" in err.value.details["stale"]
    second = builder.workspace_commit(ws.id, "edit", first.result.commit, op_id + ":2").result
    assert second.previous_version == first.result.version and second.version != first.result.version
    assert env.plane.components.tasks.version("t1").id == second.version
    builder.workspace_close(ws.id, env.op("workspace.close"))
    assert builder.workspace_commit(ws.id, "edit", first.result.commit, op_id + ":2").replayed
