"""One-task workspaces: open, commit with if_base, 3-way previews, merge, rebase and close."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from nacra.core.errors import Conflict, InvalidRequest, NotFound
from nacra.core.models import TaskSubtree, Workspace
from nacra.tasks import MergePreview

TEST_SH = "#!/bin/sh\nline1\nline2\nline3\nexit 0\n"


@pytest.fixture
def task(store, make_task, alice):
    return store.import_dir("t1", make_task("t1"), message="import", author=alice)


@pytest.fixture
def ws_root(home: Path) -> Path:
    return home / "ws"


@pytest.fixture
def open_ws(store, task, ws_root, alice_agent):
    def _open(holder=alice_agent) -> Workspace:
        return store.open_workspace(
            "t1", holder=holder, lease_id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E", root=ws_root
        )

    return _open


def edit(ws: Workspace, files: dict[str, str | None]) -> None:
    root = Path(ws.path)
    for rel, content in files.items():
        p = root / rel
        if content is None:
            p.unlink()
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)


def test_open_materializes_only_that_task(store, task, open_ws, ws_root, sgit, alice_agent):
    ws = open_ws()
    path = Path(ws.path)
    assert path == ws_root / ws.id and ws.id.startswith("ws_")
    assert sorted(p.name for p in path.iterdir()) == [
        "environment",
        "instruction.md",
        "solution",
        "task.toml",
        "tests",
    ]
    assert (path / "tests/test.sh").read_text() == TEST_SH
    assert ws.base_commit == task.commit and ws.base_version == task.id
    assert ws.holder == alice_agent
    draft = sgit("rev-parse", f"refs/tasks/t1/drafts/{ws.id}")
    assert sgit("rev-parse", f"{draft}^1") == task.commit  # drafts are based on the head they started from


def test_open_unknown_task(store, ws_root, alice):
    with pytest.raises(NotFound):
        store.open_workspace("nope", holder=alice, lease_id="ls_x", root=ws_root)


def test_commit_moves_the_head_and_reports_changed_subtrees(store, task, open_ws, sgit, alice_agent):
    ws = open_ws()
    edit(ws, {"tests/test.sh": "#!/bin/sh\nexit 1\n", "tests/new_case.txt": "case\n"})
    result = store.commit_workspace(ws, message="harder tests", if_base=ws.base_commit, author=alice_agent)

    assert result.workspace == ws.id and result.task == "t1"
    assert result.previous_version == task.id and result.version != task.id
    assert result.changed == [TaskSubtree.TESTS]
    assert result.invalidated == []  # filled by the control plane
    head = store.version("t1")
    assert head.id == result.version and head.commit == result.commit
    assert head.author == alice_agent
    assert sgit("rev-parse", f"{result.commit}^1") == task.commit
    assert "harder tests" in sgit("log", "-1", "--format=%B", result.commit)


def test_add_delete_and_exec_bit_changes_are_committed(store, task, open_ws, sgit, alice):
    ws = open_ws()
    root = Path(ws.path)
    (root / "solution/solve.sh").unlink()
    (root / "solution/solve.py").write_text("print('ok')\n")
    (root / "tests/test.sh").chmod(0o644)
    result = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    listing = sgit("ls-tree", "-r", result.version)
    assert "solution/solve.py" in listing and "solution/solve.sh" not in listing
    assert "100644 blob" in next(line for line in listing.splitlines() if line.endswith("tests/test.sh"))
    assert set(result.changed) == {TaskSubtree.SOLUTION, TaskSubtree.TESTS}


def test_unchanged_workspace_commits_nothing(store, task, open_ws, sgit, alice):
    ws = open_ws()
    result = store.commit_workspace(ws, message="noop", if_base=ws.base_commit, author=alice)
    assert result.tree_identical and result.commit == task.commit and result.changed == []
    assert sgit("rev-list", "--count", "refs/tasks/t1/head") == "1"


def test_successive_commits_from_one_workspace(store, task, open_ws, alice):
    ws = open_ws()
    edit(ws, {"instruction.md": "First edit.\n"})
    first = store.commit_workspace(ws, message="1", if_base=ws.base_commit, author=alice)
    assert store.refresh_workspace(ws).base_commit == first.commit
    edit(ws, {"solution/solve.sh": "echo again\n"})
    second = store.commit_workspace(ws, message="2", if_base=first.commit, author=alice)
    assert second.previous_version == first.version
    assert second.changed == [TaskSubtree.SOLUTION]
    # the stale base in the caller's Workspace object does not matter: the store tracks it
    assert store.version("t1").id == second.version


def test_if_base_mismatch_returns_a_clean_preview_and_merges_on_acknowledged_head(
    store, task, open_ws, make_task, write, alice, bob
):
    ws = open_ws()
    edit(ws, {"instruction.md": "Agent's clearer wording.\n"})
    # meanwhile someone else moves the head, touching another subtree
    src = make_task("t1")
    write(src, {"solution/solve.sh": "echo from bob\n"})
    moved = store.import_dir("t1", src, message="bob's fix", author=bob)

    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="wording", if_base=ws.base_commit, author=alice)
    err = info.value
    assert err.details["current"] == moved.commit and err.details["expected"] == ws.base_commit
    preview = MergePreview.model_validate(err.details["preview"])
    assert preview.clean and preview.conflicts == []
    assert preview.head_commit == moved.commit and preview.base_commit == ws.base_commit
    assert preview.changed_on_head == [TaskSubtree.SOLUTION]
    assert preview.changed_in_workspace == [TaskSubtree.INSTRUCTION]
    assert preview.head_paths == ["solution/solve.sh"] and preview.workspace_paths == ["instruction.md"]
    assert preview.merged_version is not None and moved.commit in preview.hint
    assert store.version("t1").id == moved.id  # nothing was committed

    result = store.commit_workspace(ws, message="wording", if_base=moved.commit, author=alice)
    assert result.version == preview.merged_version
    assert result.changed == [TaskSubtree.INSTRUCTION]
    root = Path(ws.path)
    assert (root / "solution/solve.sh").read_text() == "echo from bob\n"  # head-side change synced in
    assert (root / "instruction.md").read_text() == "Agent's clearer wording.\n"
    again = store.commit_workspace(ws, message="noop", if_base=result.commit, author=alice)
    assert again.tree_identical  # the workspace now equals the head exactly


def test_conflicting_edits_preview_rebase_and_resolve(store, task, open_ws, make_task, write, alice, bob):
    ws = open_ws()
    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent")})
    src = make_task("t1")
    write(src, {"tests/test.sh": (TEST_SH.replace("line2", "human"), 0o755)})
    moved = store.import_dir("t1", src, message="human edit", author=bob)

    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    preview = MergePreview.model_validate(info.value.details["preview"])
    assert not preview.clean and preview.conflicts == ["tests/test.sh"]
    assert preview.merged_version is None
    assert any("tests/test.sh" in m for m in preview.messages)
    assert not any("tasks/t1/" in m for m in preview.messages)

    # acknowledging the head is not enough when the edits overlap
    with pytest.raises(Conflict, match="conflicts"):
        store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice)

    rebased = store.rebase_workspace(ws, author=alice)
    assert not rebased.clean and rebased.conflicts == ["tests/test.sh"]
    assert rebased.workspace.base_commit == moved.commit
    text = (Path(ws.path) / "tests/test.sh").read_text()
    assert "<<<<<<<" in text and "agent" in text and "human" in text

    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent and human")})
    result = store.commit_workspace(ws, message="resolved", if_base=moved.commit, author=alice)
    assert result.previous_version == moved.id
    head_text = (
        Path(store.materialize("t1", result.version, Path(ws.path).parent / "check")) / "tests/test.sh"
    )
    assert "agent and human" in head_text.read_text()


def test_commit_after_rebase_warns_about_unresolved_markers(
    store, task, open_ws, make_task, write, alice, bob
):
    ws = open_ws()
    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent"), "instruction.md": "Mine.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": (TEST_SH.replace("line2", "human"), 0o755)})
    moved = store.import_dir("t1", src, message="human edit", author=bob)
    rebased = store.rebase_workspace(ws, author=alice)
    assert rebased.conflicts == ["tests/test.sh"]

    warnings: list[str] = []  # committed as it is, with a warning naming the file
    first = store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, warnings=warnings)
    assert first.commit != moved.commit
    assert len(warnings) == 1 and "conflict markers" in warnings[0] and "tests/test.sh" in warnings[0]
    edit(ws, {"instruction.md": "Mine, again.\n"})  # still unresolved: the next commit warns again
    warnings = []
    second = store.commit_workspace(ws, message="m", if_base=first.commit, author=alice, warnings=warnings)
    assert any("tests/test.sh" in w for w in warnings)

    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent and human")})
    warnings = []
    third = store.commit_workspace(ws, message="m", if_base=second.commit, author=alice, warnings=warnings)
    assert warnings == []
    # once resolved, a marker line written later is content: it is not tracked any more
    edit(ws, {"tests/test.sh": TEST_SH + "<<<<<<< content\n"})
    store.commit_workspace(ws, message="m", if_base=third.commit, author=alice, warnings=warnings)
    assert warnings == []


def test_clean_rebase_moves_base_without_markers(store, task, open_ws, make_task, write, alice, bob):
    ws = open_ws()
    edit(ws, {"instruction.md": "Mine.\n"})
    src = make_task("t1")
    write(src, {"environment/Dockerfile": "FROM newer\n"})
    moved = store.import_dir("t1", src, message="env bump", author=bob)
    rebased = store.rebase_workspace(ws, author=alice)
    assert rebased.clean and rebased.workspace.base_commit == moved.commit
    root = Path(ws.path)
    assert (root / "environment/Dockerfile").read_text() == "FROM newer\n"
    assert (root / "instruction.md").read_text() == "Mine.\n"
    result = store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice)
    assert result.changed == [TaskSubtree.INSTRUCTION]
    # rebasing a workspace that is already on the head is a no-op
    assert store.rebase_workspace(ws, author=alice).clean


def test_two_workspaces_on_one_task(store, task, open_ws, alice, bob):
    a, b = open_ws(alice), open_ws(bob)
    edit(a, {"instruction.md": "A.\n"})
    edit(b, {"solution/solve.sh": "echo B\n"})
    first = store.commit_workspace(a, message="a", if_base=task.commit, author=alice)
    with pytest.raises(Conflict):
        store.commit_workspace(b, message="b", if_base=task.commit, author=bob)
    second = store.commit_workspace(b, message="b", if_base=first.commit, author=bob)
    head = store.materialize("t1", second.version, Path(a.path).parent / "check")
    assert (head / "instruction.md").read_text() == "A.\n"
    assert (head / "solution/solve.sh").read_text() == "echo B\n"


def test_an_invalid_workspace_is_not_committed(store, task, open_ws, alice):
    ws = open_ws()
    edit(ws, {"instruction.md": None, "task.toml": None})
    with pytest.raises(InvalidRequest, match="not a task directory"):
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    edit(ws, {"task.toml": "broken = ["})
    with pytest.raises(InvalidRequest, match="TOML"):
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert store.version("t1").id == task.id


def test_a_workspace_commit_refuses_names_git_would_ignore(store, task, open_ws, sgit, alice):
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"environment/GIT~1": "x", "environment/.git ": "x", "environment/git~1/data.txt": "x"})
    (root / "solution" / ".gitmodules").symlink_to("solve.sh")
    with pytest.raises(InvalidRequest, match="git will not store") as err:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert set(err.value.details["paths"]) == {
        "environment/GIT~1",
        "environment/.git ",
        "environment/git~1/data.txt",
        "solution/.gitmodules",
    }
    assert store.version("t1").commit == task.commit  # nothing moved


def test_workspace_snapshots_are_byte_exact_like_imports(store, task, open_ws, sgit, alice):
    ws = open_ws()
    edit(ws, {".gitignore": "*.log\n", "tests/output.log": "kept too", "tests/extra.txt": "kept"})
    result = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    names = sgit("ls-tree", "-r", "--name-only", result.version).splitlines()
    assert "tests/extra.txt" in names and "tests/output.log" in names

    # removals, a file that becomes a directory and git metadata
    root = Path(ws.path)
    edit(ws, {"tests/extra.txt": None})
    (root / "tests" / "output.log").unlink()
    (root / "tests" / "output.log").mkdir()
    (root / "tests" / "output.log" / "inner.txt").write_text("now a directory")
    (root / "solution" / ".git").mkdir()
    warnings: list[str] = []
    again = store.commit_workspace(ws, message="m", if_base=result.commit, author=alice, warnings=warnings)
    names = sgit("ls-tree", "-r", "--name-only", again.version).splitlines()
    assert "tests/extra.txt" not in names and "tests/output.log/inner.txt" in names
    assert "solution/.git" in warnings[0]

    (root / "tests" / "empty").mkdir()
    with pytest.raises(InvalidRequest, match="tests/empty"):
        store.commit_workspace(ws, message="m", if_base=again.commit, author=alice)


def test_bad_if_base(store, task, open_ws, alice):
    ws = open_ws()
    with pytest.raises(InvalidRequest):
        store.commit_workspace(ws, message="m", if_base="HEAD", author=alice)


def test_commit_with_a_version_id_as_if_base_says_it_takes_the_commit(
    store, task, open_ws, make_task, write, alice, bob
):
    """R5-T5 (R4-T8's remainder): a version id passed as if_base answered "task moved" with a
    preview whose base was the head; it now says that if_base takes the head commit, as task import
    does."""
    ws = open_ws()
    edit(ws, {"instruction.md": "Edited.\n"})
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=task.id, author=alice)  # the head's version id
    err = info.value
    assert f"if_base takes the head commit {task.commit}, not the version id" in err.message
    assert "the head's version id" in err.message and "preview" not in err.details
    assert f"--if-base {task.commit}" in err.details["fix"] and err.details["current"] == task.commit
    src = make_task("t1")
    write(src, {"solution/solve.sh": ("echo moved\n", 0o755)})
    moved = store.import_dir("t1", src, message="moved", author=bob)
    with pytest.raises(Conflict) as info:  # the workspace's own base version, after the head moved
        store.commit_workspace(ws, message="m", if_base=task.id, author=alice)
    assert "the version id the workspace is on" in info.value.message
    fix = info.value.details["fix"]
    assert f"if_base={moved.commit} (the head)" in fix and f"if_base={task.commit}" in fix
    write(src, {"solution/solve.sh": ("echo third\n", 0o755)})
    store.import_dir("t1", src, message="third", author=bob)
    with pytest.raises(Conflict) as info:  # any other version id
        store.commit_workspace(ws, message="m", if_base=moved.id, author=alice)
    assert "(a version id)" in info.value.message
    with pytest.raises(Conflict) as info:  # a commit id that is not the head still gets the preview
        store.commit_workspace(ws, message="m", if_base=task.commit, author=alice)
    assert "moved" in info.value.message and "preview" in info.value.details


def test_close_removes_directory_and_draft_and_is_idempotent(store, task, open_ws, sgit, alice):
    ws = open_ws()
    store.close_workspace(ws)
    assert not Path(ws.path).exists()
    assert f"drafts/{ws.id}" not in sgit("for-each-ref", "--format=%(refname)")
    store.close_workspace(ws)
    with pytest.raises(NotFound):
        store.commit_workspace(ws, message="m", if_base=task.commit, author=alice)
    assert store.version("t1").id == task.id  # closing never touches the head


def test_a_forged_workspace_record_is_refused(store, task, open_ws, tmp_path, alice):
    ws = open_ws()
    forged = ws.model_copy(update={"path": str(tmp_path)})
    with pytest.raises(InvalidRequest):
        store.commit_workspace(forged, message="m", if_base=task.commit, author=alice)
    other_task = ws.model_copy(update={"task": "t2"})
    with pytest.raises(InvalidRequest):
        store.close_workspace(other_task)
    assert Path(ws.path).exists()


def test_missing_workspace_directory(store, task, open_ws, alice):
    ws = open_ws()
    shutil.rmtree(ws.path)
    with pytest.raises(InvalidRequest, match="missing"):
        store.commit_workspace(ws, message="m", if_base=task.commit, author=alice)


@pytest.mark.parametrize("bad_id", ["../../etc", "ws_../../x", "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", ""])
def test_forged_workspace_ids_never_reach_the_filesystem(store, task, open_ws, bad_id, alice):
    ws = open_ws()
    forged = ws.model_copy(update={"id": bad_id})
    with pytest.raises(InvalidRequest):
        store.close_workspace(forged)
    with pytest.raises(InvalidRequest):
        store.commit_workspace(forged, message="m", if_base=task.commit, author=alice)
    assert Path(ws.path).exists()


def test_a_retried_commit_that_already_landed_reports_it_again(store, task, open_ws, sgit, alice):
    """A crash after the head moved but before the control plane recorded the commit: the retry with
    the same if_base finds this workspace's own commit of the same files and returns it."""
    ws = open_ws()
    edit(ws, {"tests/test.sh": "#!/bin/sh\nexit 1\n"})
    first = store.commit_workspace(ws, message="harder", if_base=ws.base_commit, author=alice)
    again = store.commit_workspace(ws, message="harder", if_base=ws.base_commit, author=alice)
    assert again.already_landed and not first.already_landed  # flagged: the control plane records nothing
    assert again.model_copy(update={"already_landed": False}) == first and again.changed == [
        TaskSubtree.TESTS
    ]
    assert sgit("rev-list", "--count", "refs/tasks/t1/head") == "2"  # nothing new was written
    edit(ws, {"tests/test.sh": "#!/bin/sh\nexit 2\n"})  # an edit since: a real conflict again
    with pytest.raises(Conflict):
        store.commit_workspace(ws, message="harder", if_base=ws.base_commit, author=alice)


def test_maintenance_never_deletes_what_a_workspace_index_names(store, task, open_ws, sgit, alice):
    """A staged but never committed snapshot leaves unreachable objects that the workspace's stat
    cache still names; gc must not prune them, or the next commit would reference missing objects."""
    ws = open_ws()
    toml = (Path(ws.path) / "task.toml").read_text()
    edit(ws, {"tests/new.sh": "x\n", "task.toml": "broken = ["})
    with pytest.raises(InvalidRequest, match="TOML"):  # staged, but never saved as a draft
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    edit(ws, {"task.toml": toml})
    sgit("config", "gc.auto", "1")
    sgit("config", "gc.pruneExpire", "now")  # what an old enough unreachable object looks like
    assert store.maintain() is True
    result = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert result.changed == [TaskSubtree.TESTS]
    sgit("fsck", "--connectivity-only", "--no-dangling")  # every object the head names exists


def test_marker_lines_are_found_across_read_chunks():
    import io

    from nacra.tasks.store import _has_marker_line

    for at in range(0, 20):
        data = b"x" * at + b"\n<<<<<<< ours\n" + b"y" * 5
        assert _has_marker_line(io.BytesIO(data), chunk=3)
    assert _has_marker_line(io.BytesIO(b"<<<<<<< at the start\n"), chunk=2)
    assert not _has_marker_line(io.BytesIO(b"a <<<<<<< mid-line\n<<<<<<<no space\n"), chunk=4)


# --------------------------------------------------------------- snapshots taken before the commit


def test_a_snapshot_taken_before_a_rebase_is_refused_not_committed(
    store, task, open_ws, make_task, write, alice, bob
):
    ws = open_ws()
    edit(ws, {"instruction.md": "Agent's instruction.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": ("#!/bin/sh\necho H2 change\nexit 0\n", 0o755)})
    h2 = store.import_dir("t1", src, message="v2", author=bob)  # the head moves meanwhile
    early = store.snapshot_workspace(ws)  # workspace_commit's prepare: hashed on the old base
    assert early.base_commit == task.commit
    store.rebase_workspace(ws, author=alice)  # another request of the holder lands first
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=h2.commit, author=alice, snapshot=early)
    assert info.value.details["workspace_moved"] == {"from": task.commit, "to": h2.commit}
    assert store.version("t1").id == h2.id  # nothing was committed: the head keeps its change
    fresh = store.snapshot_workspace(ws)
    assert fresh.base_commit == h2.commit
    result = store.commit_workspace(ws, message="m", if_base=h2.commit, author=alice, snapshot=fresh)
    archive = store.archive("t1", result.version)
    assert b"H2 change" in archive and b"Agent's instruction." in archive


def test_workspace_moved_names_what_moved_it(store, task, open_ws, make_task, write, alice, bob):
    """A workspace_moved conflict says whether a rebase or another commit of the workspace moved it,
    and its fix is to send the commit again (R3 C36); a moved task's fix names both ways on."""
    ws = open_ws()
    edit(ws, {"instruction.md": "Agent's instruction.\n"})
    early = store.snapshot_workspace(ws)
    edit(ws, {"instruction.md": "The human's instruction.\n"})
    first = store.commit_workspace(ws, message="human", if_base=task.commit, author=alice)  # lands first
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="agent", if_base=task.commit, author=alice, snapshot=early)
    err = info.value
    assert f"(a commit of this workspace by {alice.label})" in err.message and "a rebase" not in err.message
    assert err.details["workspace_moved"] == {"from": task.commit, "to": first.commit}
    fix = err.details["fix"]
    assert f"if_base={first.commit} and a new op_id" in fix and "do not resend" not in fix

    early = store.snapshot_workspace(ws)
    src = make_task("t1")
    write(src, {"tests/test.sh": ("#!/bin/sh\necho H2 change\nexit 0\n", 0o755)})
    h2 = store.import_dir("t1", src, message="v2", author=bob)
    with pytest.raises(Conflict) as info:  # the task moved: commit again with the head, or rebase
        store.commit_workspace(ws, message="m", if_base=first.commit, author=alice)
    assert f"if_base={h2.commit}" in info.value.details["fix"] and "ws rebase" in info.value.details["fix"]
    store.rebase_workspace(ws, author=alice)
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=h2.commit, author=alice, snapshot=early)
    assert "(a rebase)" in info.value.message
    assert f"if_base={h2.commit} and a new op_id" in info.value.details["fix"]


def test_workspace_tree_shares_the_workspace_lock_not_the_store_lock(store, task, open_ws):
    """``workspace_tree`` and ``snapshot_workspace`` both update the workspace's git index: they
    take the same lock (else one fails on ``index.lock``), and hashing never holds the store lock."""
    import threading

    ws = open_ws()
    done = threading.Event()

    def tree() -> None:
        store.workspace_tree(ws)
        done.set()

    with store._ws_lock(ws.id):  # a snapshot of this workspace is running
        worker = threading.Thread(target=tree)
        worker.start()
        assert not done.wait(0.3)  # waits for it
    assert done.wait(10)
    worker.join(10)
    done.clear()
    held, release = threading.Event(), threading.Event()

    def hold_store_lock() -> None:
        with store._lock:  # another task's commit holds the store lock
            held.set()
            release.wait(10)

    other = threading.Thread(target=hold_store_lock)
    other.start()
    assert held.wait(10)
    try:
        worker = threading.Thread(target=tree)
        worker.start()
        assert done.wait(10)  # does not wait for it
    finally:
        release.set()
        other.join(10)
        worker.join(10)


# ------------------------------------------------------------------ write-back of a merge commit


def test_a_merge_commit_keeps_an_edit_made_while_it_hashed(
    store, task, open_ws, make_task, write, alice, bob
):
    """The snapshot is taken before the transaction; an editor that writes a file the merge would
    rewrite while the commit hashes (or waits for the transaction) keeps that edit: the commit is
    refused before the head moves, naming the file."""
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"instruction.md": "Agent's clearer wording.\n"})
    src = make_task("t1")
    write(src, {"solution/solve.sh": ("echo head version\n", 0o755), "environment/x.txt": "head x\n"})
    moved = store.import_dir("t1", src, message="head moves", author=bob)
    snap = store.snapshot_workspace(ws)  # workspace_commit's prepare
    edit(ws, {"solution/solve.sh": "LATER EDIT, must not vanish\n", "environment/x.txt": "LATER x\n"})
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, snapshot=snap)
    err = info.value
    assert err.details["workspace_changed"] == {"paths": ["environment/x.txt", "solution/solve.sh"]}
    assert err.details["current"] == moved.commit and "kept" in err.details["fix"]
    assert store.version("t1").id == moved.id  # nothing was committed
    assert (root / "solution/solve.sh").read_text() == "LATER EDIT, must not vanish\n"
    assert (root / "environment/x.txt").read_text() == "LATER x\n"
    # the editor drops the later edits: the same merge commit goes through and writes the head's files
    edit(ws, {"solution/solve.sh": "#!/bin/sh\necho solved\n", "environment/x.txt": None})
    result = store.commit_workspace(
        ws, message="m", if_base=moved.commit, author=alice, snapshot=store.snapshot_workspace(ws)
    )
    assert (root / "solution/solve.sh").read_text() == "echo head version\n"
    assert (root / "environment/x.txt").read_text() == "head x\n"
    assert store.commit_workspace(ws, message="noop", if_base=result.commit, author=alice).tree_identical


def test_a_merge_commit_writes_back_after_the_store_lock(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """R4-T3: the store lock (and the control plane's transaction around it) covers only a cheap
    check and the ref moves; the head's changed files are hashed and written after it, under the
    workspace's own lock. A file only touched since the snapshot does not refuse the commit."""
    import os

    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"tests/wb.txt": "mine\n"})
    src = make_task("t1")
    write(src, {"environment/big.bin": b"b" * 4096, "solution/solve.sh": ("echo head\n", 0o755)})
    moved = store.import_dir("t1", src, message="the head changes files", author=bob)
    snap = store.snapshot_workspace(ws)
    stat = (root / "solution/solve.sh").stat()
    os.utime(root / "solution/solve.sh", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # same content

    held: dict[str, list[bool]] = {}
    for name in ("_sync_workspace", "_disk_entry"):
        original = getattr(type(store), name)

        def spy(self, *args, _name=name, _original=original, **kwargs):  # type: ignore[no-untyped-def]
            held.setdefault(_name, []).append(self._lock._is_owned())
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(type(store), name, spy)
    warnings: list[str] = []
    result = store.commit_workspace(
        ws, message="merge", if_base=moved.commit, author=alice, snapshot=snap, warnings=warnings
    )
    assert held["_sync_workspace"] == [False]  # written after the store lock
    assert held["_disk_entry"][0] is True and held["_disk_entry"].count(True) == 1  # only the touched file
    assert warnings == []
    assert (root / "environment/big.bin").read_bytes() == b"b" * 4096
    assert (root / "solution/solve.sh").read_text() == "echo head\n"
    assert store.commit_workspace(ws, message="noop", if_base=result.commit, author=alice).tree_identical


def test_a_merge_commit_can_leave_its_write_back_to_the_caller(
    store, task, open_ws, make_task, write, alice, bob
):
    """With write_back=False (the control plane, inside its transaction) the files follow with
    sync_workspace_files; an edit made before that is kept and named, and every read of the workspace
    runs a write-back that is still owed first."""
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"instruction.md": "Mine.\n"})
    src = make_task("t1")
    write(src, {"solution/solve.sh": ("echo head\n", 0o755), "tests/test.sh": ("echo head\n", 0o755)})
    moved = store.import_dir("t1", src, message="head", author=bob)
    store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, write_back=False)
    assert (root / "solution/solve.sh").read_text() == "#!/bin/sh\necho solved\n"  # not written yet
    (root / "tests/test.sh").write_text("edited before the write-back\n")
    assert store.sync_workspace_files(ws) == ["tests/test.sh"]
    assert (root / "solution/solve.sh").read_text() == "echo head\n"
    assert (root / "tests/test.sh").read_text() == "edited before the write-back\n"
    assert store.sync_workspace_files(ws) == []  # nothing owed any more

    write(src, {"environment/x.txt": "head x\n"})
    store.import_dir("t1", src, message="again", author=bob)
    second = store.version("t1")
    third = store.commit_workspace(ws, message="m", if_base=second.commit, author=alice, write_back=False)
    assert not (root / "environment/x.txt").exists()
    snap = store.snapshot_workspace(ws)  # a read of the workspace runs the owed write-back first
    assert (root / "environment/x.txt").read_text() == "head x\n"
    assert snap.base_commit == third.commit and snap.tree == third.version


def test_a_write_back_another_read_ran_still_reports_the_files_it_kept(
    store, task, open_ws, make_task, write, alice, bob
):
    """R4 review: a merge commit's write-back runs after the caller's transaction, so another
    request's read of the workspace (a snapshot for its own commit) could run it first. The files it
    left as edited were only logged: the request that owed the write-back found nothing to report,
    and the snapshot took them without the head's change silently. Both now say so."""
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"instruction.md": "Mine.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": ("echo head\n", 0o755)})
    moved = store.import_dir("t1", src, message="head", author=bob)
    store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, write_back=False)
    (root / "tests/test.sh").write_text("edited before the write-back\n")  # another session's edit
    seen: list[str] = []
    snap = store.snapshot_workspace(ws, warnings=seen)  # that session's commit: it runs the write-back
    assert (root / "tests/test.sh").read_text() == "edited before the write-back\n"
    assert len(seen) == 1 and "tests/test.sh" in seen[0] and "without the head's version" in seen[0]
    assert snap.tree != store.version("t1").id  # it takes the edited file, as the warning says
    assert store.sync_workspace_files(ws) == ["tests/test.sh"]  # the merge commit's own write-back
    assert store.sync_workspace_files(ws) == []  # reported once to it


def test_the_write_back_never_overwrites_a_changed_file_and_can_run_again(
    store, task, open_ws, make_task, write, alice, bob
):
    ws = open_ws()
    root = Path(ws.path)
    src = make_task("t1")
    write(
        src,
        {
            "instruction.md": "Head wording.\n",
            "tests/test.sh": ("#!/bin/sh\necho v2\n", 0o755),
            "solution/solve.sh": None,
            "environment/new/x.txt": "x\n",
        },
    )
    v2 = store.import_dir("t1", src, message="v2", author=bob)
    edit(ws, {"instruction.md": "edited meanwhile\n"})  # differs from both sides
    (root / "tests/test.sh").write_text("#!/bin/sh\necho v2\n")  # already the new content
    (root / "tests/test.sh").chmod(0o755)
    record = store._ws_record(ws.id)
    for _ in range(2):  # a write-back cut short runs again from the start
        assert store._sync_workspace(record, task.id, v2.id) == ["instruction.md"]
        assert (root / "instruction.md").read_text() == "edited meanwhile\n"
        assert (root / "tests/test.sh").read_text() == "#!/bin/sh\necho v2\n"
        assert not (root / "solution/solve.sh").exists() and not (root / "solution").exists()
        assert (root / "environment/new/x.txt").read_text() == "x\n"
    # the head side turns a directory into a file: only files the write-back removes may be in it
    write(src, {"environment/new/x.txt": None})
    write(src, {"environment/new": "now a file\n"})
    v3 = store.import_dir("t1", src, message="v3", author=bob)
    changes = store._tree_changes(v2.id, v3.id)
    assert "environment/new" not in store._plan_sync(root, changes)[1]
    (root / "environment/new/y.txt").write_text("a new file of the editor\n")
    assert "environment/new" in store._plan_sync(root, changes)[1]
    # and a file of the editor where the write-back needs a directory
    (root / "solution").write_text("not a directory\n")
    changes = store._tree_changes(v2.id, task.id)
    assert "solution/solve.sh" in store._plan_sync(root, changes)[1]


def _owed_merge(store, open_ws, make_task, write, alice, bob, head_files):  # type: ignore[no-untyped-def]
    """A merge commit whose write-back of ``head_files`` (the head's changes) is still owed."""
    ws = open_ws()
    edit(ws, {"tests/w1.txt": "mine\n"})  # the workspace's own change: the commit merges
    src = make_task("t1")
    write(src, head_files)
    moved = store.import_dir("t1", src, message="the head changes files", author=bob)
    store.commit_workspace(ws, message="merge", if_base=moved.commit, author=alice, write_back=False)
    return ws, Path(ws.path)


def _after_plan(store, monkeypatch, act):  # type: ignore[no-untyped-def]
    """Run ``act(root)`` once, right after the write-back's plan has read (hashed) every path."""
    original = type(store)._plan_sync
    fired: list[bool] = []

    def plan_then_act(self, root, changes, only=None):  # type: ignore[no-untyped-def]
        out = original(self, root, changes, only)
        if only is None and not fired:
            fired.append(True)
            act(Path(root))
        return out

    monkeypatch.setattr(type(store), "_plan_sync", plan_then_act)
    return fired


def _no_leftovers(root: Path) -> None:
    assert not [p for p in root.rglob("*") if p.name.startswith(".nacra-wb-")]


def test_the_write_back_keeps_an_edit_made_after_its_plan(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """R5-T1: the write-back hashed every path first and wrote them after, so an edit made in
    between was overwritten by the head's version and nothing was reported. Each path is now checked
    again right before the head's version is renamed over it."""
    big = b"B" * (4 << 20)  # written first (sorted), as in the report: the window was the big write
    ws, root = _owed_merge(
        store,
        open_ws,
        make_task,
        write,
        alice,
        bob,
        {"environment/aaa.bin": big, "environment/zzz.txt": "HEAD VERSION\n"},
    )
    fired = _after_plan(store, monkeypatch, lambda r: (r / "environment/zzz.txt").write_text("EDITOR EDIT\n"))
    assert store.sync_workspace_files(ws) == ["environment/zzz.txt"]
    assert fired == [True]
    assert (root / "environment/zzz.txt").read_text() == "EDITOR EDIT\n"
    assert (root / "environment/aaa.bin").read_bytes() == big  # the rest is written
    assert store.sync_workspace_files(ws) == []
    _no_leftovers(root)


def test_a_same_size_edit_that_keeps_its_mtime_is_kept(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """The final check compares the file's ctime too (no tool can set it), so an in-place edit of the
    same size whose mtime was put back is still seen."""
    import os

    ws, root = _owed_merge(store, open_ws, make_task, write, alice, bob, {"instruction.md": "Head text.\n"})
    target = root / "instruction.md"

    def same_size_edit(r: Path) -> None:
        st = target.stat()
        target.write_bytes(b"X" * st.st_size)
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))

    size = target.stat().st_size
    _after_plan(store, monkeypatch, same_size_edit)
    assert store.sync_workspace_files(ws) == ["instruction.md"]
    assert target.read_bytes() == b"X" * size


def test_a_path_recreated_during_the_write_back_is_kept_and_the_rest_written(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """R5-MCP-4: a path re-created between the removal and the rewrite made the write-back stop with
    FileExistsError, leaving the later paths unwritten. Every path an editor touches while the
    write-back runs (one the head adds, removes or puts a directory at) is now kept and named, and
    the write-back goes on with the others."""
    ws, root = _owed_merge(
        store,
        open_ws,
        make_task,
        write,
        alice,
        bob,
        {
            "environment/added.txt": "head adds this\n",
            "environment/newdir/f.txt": "head adds a directory\n",
            "solution/solve.sh": None,  # the head removes it
            "tests/test.sh": ("#!/bin/sh\necho head\n", 0o755),
            "zzz.txt": "written last\n",
        },
    )

    def editor(r: Path) -> None:
        (r / "environment/added.txt").write_text("the editor's own file\n")
        (r / "environment/newdir").write_text("a file where the head wants a directory\n")
        (r / "solution/solve.sh").write_text("edited before its removal\n")

    _after_plan(store, monkeypatch, editor)
    kept = store.sync_workspace_files(ws)
    assert kept == ["environment/added.txt", "environment/newdir/f.txt", "solution/solve.sh"]
    assert (root / "environment/added.txt").read_text() == "the editor's own file\n"
    assert (root / "environment/newdir").read_text() == "a file where the head wants a directory\n"
    assert (root / "solution/solve.sh").read_text() == "edited before its removal\n"
    assert (root / "tests/test.sh").read_text() == "#!/bin/sh\necho head\n"
    assert (root / "zzz.txt").read_text() == "written last\n"
    _no_leftovers(root)
    assert store.snapshot_workspace(ws).tree  # no temporary file or empty directory is left to refuse


def test_a_directory_put_at_a_path_right_before_its_rename_is_kept(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """An edit that lands between a path's final check and its rename and makes the rename fail (a
    directory there now) keeps the path too; it never stops the write-back."""
    ws, root = _owed_merge(
        store,
        open_ws,
        make_task,
        write,
        alice,
        bob,
        {"instruction.md": "Head text.\n", "tests/test.sh": ("#!/bin/sh\necho head\n", 0o755)},
    )
    original = type(store)._swap_check

    def check_then_edit(self, dir_fd, name, c, plan):  # type: ignore[no-untyped-def]
        verdict = original(self, dir_fd, name, c, plan)
        if c.path == "instruction.md":
            target = root / c.path
            target.unlink()
            (target / "inside").mkdir(parents=True)
            (target / "inside" / "f.txt").write_text("the editor's\n")
        return verdict

    monkeypatch.setattr(type(store), "_swap_check", check_then_edit)
    assert store.sync_workspace_files(ws) == ["instruction.md"]
    assert (root / "instruction.md" / "inside" / "f.txt").read_text() == "the editor's\n"
    assert (root / "tests/test.sh").read_text() == "#!/bin/sh\necho head\n"
    _no_leftovers(root)


def test_rebase_write_back_keeps_a_concurrent_edit(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """R5-T1 with workspace_rebase: the same per-path check runs for a rebase's write-back."""
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"instruction.md": "Agent's instruction.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": ("#!/bin/sh\necho H2\n", 0o755), "solution/solve.sh": ("echo H2\n", 0o755)})
    store.import_dir("t1", src, message="h2", author=bob)
    store.apply_rebase(ws, store.prepare_rebase(ws, author=alice), author=alice)
    _after_plan(store, monkeypatch, lambda r: (r / "tests/test.sh").write_text("edited while it ran\n"))
    assert store.sync_workspace_files(ws) == ["tests/test.sh"]
    assert (root / "tests/test.sh").read_text() == "edited while it ran\n"
    assert (root / "solution/solve.sh").read_text() == "echo H2\n"
    assert (root / "instruction.md").read_text() == "Agent's instruction.\n"


class _Killed(BaseException):
    """nacrad killed mid-write-back (not an error the write-back handles)."""


def test_a_write_back_cut_short_removes_its_temporary_files(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch
):
    """A crash between writing the head's version to a temporary file and its rename leaves that file
    in the workspace; the write-back runs again (it is still owed) and removes it first, so no
    snapshot takes it. It removes the names its write journal lists (round 6, C07)."""
    ws, root = _owed_merge(
        store,
        open_ws,
        make_task,
        write,
        alice,
        bob,
        {"environment/new/x.txt": "x\n", "instruction.md": "H.\n"},
    )

    import os

    from nacra.tasks import store as store_module

    def killed(self, dir_fd, name, c, plan):  # type: ignore[no-untyped-def]
        raise _Killed  # the head's file is in its temporary file now, not renamed into place

    class _Crashed:
        """The store's ``os`` once the process is gone: the clean-up after the kill never runs."""

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(os, name)

        @staticmethod
        def unlink(path, *args, **kwargs):  # type: ignore[no-untyped-def]
            if not str(path).startswith(".nacra-wb-"):
                os.unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(store), "_swap_check", killed)
    monkeypatch.setattr(store_module, "os", _Crashed())
    with pytest.raises(_Killed):
        store.sync_workspace_files(ws)
    monkeypatch.undo()
    assert [p.name for p in root.rglob(".nacra-wb-*")]  # left by the crash
    assert store.sync_workspace_files(ws) == []
    _no_leftovers(root)
    assert (root / "environment/new/x.txt").read_text() == "x\n"
    assert (root / "instruction.md").read_text() == "H.\n"


def _killed_while_aside(store, monkeypatch, edited: str | None):  # type: ignore[no-untyped-def]
    """The write-back is killed right after it renamed solution/solve.sh aside, before it checked the
    file there; ``edited``: what an editor wrote into the file just before (``None``: untouched)."""
    original = type(store)._disk_entry
    fired: list[bool] = []

    def entry(self, path, dir_fd=None):  # type: ignore[no-untyped-def]
        if not fired and Path(path).name.startswith(".nacra-wb-"):  # the one removal's aside
            fired.append(True)
            raise _Killed
        return original(self, path, dir_fd)

    monkeypatch.setattr(type(store), "_disk_entry", entry)
    if edited is not None:  # after the plan hashed it, so the removal goes ahead and checks it aside
        _after_plan(store, monkeypatch, lambda r: (r / "solution/solve.sh").write_text(edited))
    return fired


@pytest.mark.parametrize("edited", ["edited before its removal\n", None])
def test_a_write_back_killed_while_a_removed_file_is_aside_settles_it_on_its_next_run(
    store, task, open_ws, make_task, write, alice, bob, monkeypatch, edited
):
    """R5 review: a removed file is renamed aside to be checked; a crash in that window left it under
    the temporary name, and the next run deleted it as a leftover, so an edit made before the removal
    was lost without a word. The next run now puts an edited file back (and names it as kept) and
    removes an untouched one, as the head has it."""
    ws, root = _owed_merge(
        store, open_ws, make_task, write, alice, bob, {"solution/solve.sh": None, "zzz.txt": "head\n"}
    )
    fired = _killed_while_aside(store, monkeypatch, edited)
    with pytest.raises(_Killed):
        store.sync_workspace_files(ws)
    assert fired and not (root / "solution/solve.sh").exists()  # it is aside
    monkeypatch.undo()
    kept = store.sync_workspace_files(ws)  # the write-back is still owed: it runs again
    if edited is not None:
        assert kept == ["solution/solve.sh"]
        assert (root / "solution/solve.sh").read_text() == edited
    else:
        assert kept == [] and not (root / "solution/solve.sh").exists()
    assert (root / "zzz.txt").read_text() == "head\n"
    _no_leftovers(root)


def _finish_after_staging(store, monkeypatch, path: Path, content: bytes):  # type: ignore[no-untyped-def]
    """The editor finishes rewriting ``path`` right after git staged (read) it."""
    original = type(store)._update_index

    def stage_then_write(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
        original(self, root, index, flag, paths, *more)
        if flag == "--add":
            path.write_bytes(content)

    monkeypatch.setattr(type(store), "_update_index", stage_then_write)


def test_a_file_rewritten_during_the_snapshot_is_refused_as_workspace_changed(
    store, task, open_ws, alice, monkeypatch
):
    """R5-MCP-3: a commit while a file was being rewritten (truncated, then written) committed it
    torn (0 bytes) with no warning. git's stat and racy-clean check after the snapshot now finds it,
    and the commit is refused as workspace_changed, which the tool description promised."""
    ws = open_ws()
    churn = Path(ws.path) / "environment/churn.txt"
    churn.write_bytes(b"")  # caught between the truncate and the write
    _finish_after_staging(store, monkeypatch, churn, b"x" * 1000)
    with pytest.raises(Conflict) as info:
        store.snapshot_workspace(ws)  # workspace_commit's prepare
    err = info.value
    assert err.details["workspace_changed"] == {"paths": ["environment/churn.txt"]}
    assert "nothing was committed" in err.message and "commit again" in err.details["fix"]
    churn.write_bytes(b"")
    with pytest.raises(Conflict):  # the store's own snapshot (no prepared one) checks the same
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    churn.write_bytes(b"")
    with pytest.raises(Conflict) as info:
        store.prepare_rebase(ws, author=alice)
    assert "rebase again" in info.value.details["fix"]
    monkeypatch.undo()  # the writes are done: the next commit takes the whole file
    result = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert len(store.archive("t1", result.version)) > 1000
    assert (Path(ws.path) / "environment/churn.txt").read_bytes() == b"x" * 1000


def test_a_short_read_while_hashing_is_workspace_changed_not_invalid(
    store, task, open_ws, make_task, alice, monkeypatch
):
    """R5-MCP-3: git's 'short read while indexing' (a file got shorter while git read it) was
    `invalid` with git's raw message and no fix. It and a file gone since the scan are now
    workspace_changed, naming the files."""
    from nacra.tasks import store as store_module
    from nacra.tasks.git import GitCommandError

    ws = open_ws()
    stderr = (
        "error: short read while indexing environment/README\n"
        "fatal: Unable to process path environment/README\n"
    )

    def short_read(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
        raise GitCommandError("git update-index failed (exit 128)", stderr=stderr)

    monkeypatch.setattr(type(store), "_update_index", short_read)
    with pytest.raises(Conflict) as info:
        store.snapshot_workspace(ws)
    assert info.value.details["workspace_changed"] == {"paths": ["environment/README"]}
    monkeypatch.undo()

    scanned = store_module.scan_dir

    def scan_then_delete(root, **kwargs):  # type: ignore[no-untyped-def]
        found = scanned(root, **kwargs)
        (Path(root) / "solution/solve.sh").unlink(missing_ok=True)
        return found

    monkeypatch.setattr(store_module, "scan_dir", scan_then_delete)
    with pytest.raises(Conflict) as info:  # the real git message of a file gone since the scan
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert info.value.details["workspace_changed"] == {"paths": ["solution/solve.sh"]}
    src = make_task("t2")
    with pytest.raises(InvalidRequest) as invalid:  # an import names it too (no workspace to keep)
        store.import_dir("t2", src, message="m", author=alice)
    assert "solution/solve.sh changed while it was read" in invalid.value.details["fix"]


def test_raced_paths_reads_unsupported_file_type():
    """R7-T4: git's line for a file that became a FIFO (or socket, device) after the scan."""
    from nacra.tasks.store import _raced_paths

    stderr = (
        "error: environment/a b.txt: unsupported file type\nfatal: Unable to process path environment/a b.txt"
    )
    assert _raced_paths(stderr) == ["environment/a b.txt"]


def test_a_file_turned_into_a_fifo_during_the_snapshot_is_workspace_changed(
    store, task, open_ws, make_task, alice, monkeypatch
):
    """R7-T4: the scan saw a regular file; git then found a FIFO ('unsupported file type'). That was
    `invalid` with git's raw text and no fix; it is workspace_changed naming the path, like the
    other races, and an import says which file to try again with."""
    from nacra.tasks import store as store_module

    ws = open_ws()
    scanned = store_module.scan_dir

    def scan_then_fifo(root, **kwargs):  # type: ignore[no-untyped-def]
        found = scanned(root, **kwargs)
        target = Path(root) / "solution/solve.sh"
        target.unlink()
        os.mkfifo(target)
        return found

    monkeypatch.setattr(store_module, "scan_dir", scan_then_fifo)
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert info.value.details["workspace_changed"] == {"paths": ["solution/solve.sh"]}
    src = make_task("t2")
    with pytest.raises(InvalidRequest) as invalid:
        store.import_dir("t2", src, message="m", author=alice)
    assert "solution/solve.sh changed while it was read" in invalid.value.details["fix"]


# --------------------------------------------- open and rebase in steps (outside a transaction)


def test_a_prepared_workspace_opens_on_the_current_head(store, task, ws_root, make_task, write, alice, bob):
    stage = store.prepare_workspace("t1", root=ws_root)
    assert Path(stage.staging).is_dir() and not Path(stage.path).exists()
    assert stage.base_commit == task.commit
    src = make_task("t1")
    write(src, {"solution/solve.sh": ("echo moved\n", 0o755)})
    moved = store.import_dir("t1", src, message="moved", author=bob)  # the head moves meanwhile
    ws = store.adopt_workspace(stage, holder=alice, lease_id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E")
    assert ws.path == stage.path and ws.base_commit == moved.commit and ws.base_version == moved.id
    assert (Path(ws.path) / "solution/solve.sh").read_text() == "echo moved\n"
    assert not Path(stage.staging).exists() and not (ws_root / ".staging").exists()
    assert store.commit_workspace(ws, message="noop", if_base=moved.commit, author=alice).tree_identical
    store.discard_workspace_stage(stage)  # adopted: nothing to remove
    assert Path(ws.path).is_dir()
    with pytest.raises(InvalidRequest):
        store.adopt_workspace(stage, holder=alice, lease_id="ls_x")
    unused = store.prepare_workspace("t1", root=ws_root)
    store.discard_workspace_stage(unused)
    store.discard_workspace_stage(unused)  # idempotent
    assert not Path(unused.staging).exists() and not (store.repo / "nacra/workspaces" / unused.id).exists()
    forged = unused.model_copy(update={"staging": str(ws_root)})
    with pytest.raises(InvalidRequest):
        store.discard_workspace_stage(forged)
    assert ws_root.is_dir()


def test_a_prepared_rebase_records_refs_first_and_writes_the_files_after(
    store, task, open_ws, make_task, write, alice, bob
):
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"instruction.md": "Agent's instruction.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": ("#!/bin/sh\necho H2\nexit 0\n", 0o755)})
    store.import_dir("t1", src, message="h2", author=bob)
    plan = store.prepare_rebase(ws, author=alice)
    write(src, {"solution/solve.sh": ("#!/bin/sh\necho H3\n", 0o755)})
    h3 = store.import_dir("t1", src, message="h3", author=bob)  # moves again before the apply
    result = store.apply_rebase(ws, plan, author=alice)
    assert result.workspace.base_commit == h3.commit and result.clean
    assert "H2" not in (root / "tests/test.sh").read_text()  # no file written yet
    assert store.refresh_workspace(ws).base_commit == h3.commit
    with pytest.raises(Conflict) as info:  # the plan is spent: the base moved
        store.apply_rebase(ws, plan, author=alice)
    assert info.value.details["workspace_moved"]["to"] == h3.commit
    (root / "solution/solve.sh").write_text("edited while the rebase ran\n")
    assert store.sync_workspace_files(ws) == ["solution/solve.sh"]  # kept, not overwritten
    assert "H2" in (root / "tests/test.sh").read_text()
    assert (root / "instruction.md").read_text() == "Agent's instruction.\n"
    assert (root / "solution/solve.sh").read_text() == "edited while the rebase ran\n"
    assert store.sync_workspace_files(ws) == []  # nothing owed any more


def test_a_snapshot_runs_an_owed_write_back_first(store, task, open_ws, make_task, write, alice, bob):
    ws = open_ws()
    edit(ws, {"instruction.md": "Agent's instruction.\n"})
    src = make_task("t1")
    write(src, {"tests/test.sh": ("#!/bin/sh\necho H2\nexit 0\n", 0o755)})
    h2 = store.import_dir("t1", src, message="h2", author=bob)
    store.apply_rebase(ws, store.prepare_rebase(ws, author=alice), author=alice)
    snap = store.snapshot_workspace(ws)  # the write-back never ran: the snapshot runs it first
    assert snap.base_commit == h2.commit
    result = store.commit_workspace(ws, message="m", if_base=h2.commit, author=alice, snapshot=snap)
    archive = store.archive("t1", result.version)
    assert b"echo H2" in archive and b"Agent's instruction." in archive


# ----------------------------------------------- conflicts git cannot mark (binary, deletes, types)


def _unmerged(result) -> dict[str, str]:  # type: ignore[no-untyped-def]
    return {u.path: u.kind for u in result.unmerged}


def test_rebase_keeps_a_workspace_binary_edit_and_reports_it_unmerged(
    store, task, open_ws, make_task, write, sgit, alice, bob
):
    """R4-T1: git cannot write markers into a binary file. The rebase keeps the workspace's edit (the
    head's version stays in the head commit), reports the path as unmerged, keeps the files from
    before the rebase reachable, and the next commit warns that it replaces the head's version."""
    base, ours, theirs = b"\x00BASE\x00" * 64, b"\x00OURS\x00" * 64, b"\x00HEAD\x00" * 64
    src = make_task("t1", {"environment/blob.bin": base})
    store.import_dir("t1", src, message="with a binary file", author=bob)
    ws = open_ws()
    root = Path(ws.path)
    (root / "environment" / "blob.bin").write_bytes(ours)
    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent")})
    write(src, {"environment/blob.bin": theirs, "tests/test.sh": (TEST_SH.replace("line2", "human"), 0o755)})
    moved = store.import_dir("t1", src, message="head", author=bob)

    with pytest.raises(Conflict) as info:  # the preview already tells the two kinds apart
        store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice)
    preview = MergePreview.model_validate(info.value.details["preview"])
    assert preview.conflicts == ["tests/test.sh"]
    assert [(u.path, u.kind) for u in preview.unmerged] == [("environment/blob.bin", "binary")]

    rebased = store.rebase_workspace(ws, author=alice)
    assert not rebased.clean and rebased.conflicts == ["tests/test.sh"]
    assert _unmerged(rebased) == {"environment/blob.bin": "binary"}
    assert (root / "environment" / "blob.bin").read_bytes() == ours  # the edit is kept
    text = (root / "tests/test.sh").read_text()
    assert text.index("agent") < text.index("=======") < text.index("human")  # the workspace's side first
    snapshot = sgit("rev-parse", f"refs/tasks/t1/pre-rebase/{ws.id}")  # the files before the rebase
    assert sgit("rev-parse", f"{snapshot}:tasks/t1/environment/blob.bin") == sgit(
        "hash-object", "--stdin", input=ours
    )
    assert "agent" in sgit("cat-file", "blob", f"{snapshot}:tasks/t1/tests/test.sh")

    edit(ws, {"tests/test.sh": TEST_SH.replace("line2", "agent and human")})
    warnings: list[str] = []
    first = store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, warnings=warnings)
    assert len(warnings) == 1 and "environment/blob.bin (binary)" in warnings[0]
    assert moved.commit[:12] in warnings[0] and "replacing the head's version" in warnings[0]
    assert store.archive("t1", first.version).count(b"OURS") == 64
    edit(ws, {"instruction.md": "Again.\n"})  # settled by that commit: no warning any more
    warnings = []
    store.commit_workspace(ws, message="m", if_base=first.commit, author=alice, warnings=warnings)
    assert warnings == []
    store.close_workspace(ws)
    assert f"pre-rebase/{ws.id}" not in sgit("for-each-ref", "--format=%(refname)")


def test_a_retried_commit_of_an_unmerged_path_warns_again(store, task, open_ws, make_task, write, alice, bob):
    """R4 review: the commit that lands an unmerged path clears it from the record before the head
    moves and puts the warning only into its own result. When the caller's transaction then fails,
    the retry finds the commit already landed and nothing pending, so nobody was told that the
    workspace's binary replaced the head's. The landed commit's warning is now kept for its retry."""
    base, ours, theirs = b"\x00BASE\x00" * 64, b"\x00OURS\x00" * 64, b"\x00HEAD\x00" * 64
    src = make_task("t1", {"environment/blob.bin": base})
    store.import_dir("t1", src, message="with a binary file", author=bob)
    ws = open_ws()
    (Path(ws.path) / "environment" / "blob.bin").write_bytes(ours)
    write(src, {"environment/blob.bin": theirs})
    store.import_dir("t1", src, message="head", author=bob)
    rebased = store.rebase_workspace(ws, author=alice)
    assert _unmerged(rebased) == {"environment/blob.bin": "binary"}
    head = store.version("t1").commit

    lost: list[str] = []  # the caller's transaction fails after the head moved: never delivered
    first = store.commit_workspace(ws, message="m", if_base=head, author=alice, warnings=lost)
    assert len(lost) == 1 and "environment/blob.bin (binary)" in lost[0]
    retried: list[str] = []
    again = store.commit_workspace(ws, message="m", if_base=head, author=alice, warnings=retried)
    assert again.already_landed and again.commit == first.commit
    assert retried == lost  # the same warning, for the request that reports the commit now

    edit(ws, {"instruction.md": "Later.\n"})
    later: list[str] = []
    store.commit_workspace(ws, message="m", if_base=first.commit, author=alice, warnings=later)
    assert later == []  # settled: a new commit is not warned about it


def test_rebase_reports_modify_delete_and_type_conflicts(store, task, open_ws, make_task, write, alice, bob):
    """A file the workspace deleted and the head changed stays deleted; one the workspace changed and
    the head deleted stays; a file the workspace made a symlink (or a directory) keeps its type, and
    no '<path>~<commit>' file is left behind. Each is reported unmerged with its kind; once a path is
    changed after the rebase it counts as resolved."""
    src = make_task(
        "t1", {"environment/ln": "a file\n", "environment/dir": "a file too\n", "solution/notes.txt": "n\n"}
    )
    store.import_dir("t1", src, message="more files", author=bob)
    ws = open_ws()
    root = Path(ws.path)
    edit(ws, {"solution/solve.sh": None, "instruction.md": "Mine.\n", "environment/ln": None})
    (root / "environment" / "ln").symlink_to("Dockerfile")
    (root / "environment" / "dir").unlink()
    edit(ws, {"environment/dir/inner.txt": "now a directory\n"})
    write(
        src,
        {
            "solution/solve.sh": ("#!/bin/sh\necho head\n", 0o755),
            "instruction.md": None,
            "environment/ln": "changed on the head\n",
            "environment/dir": "changed on the head too\n",
        },
    )
    moved = store.import_dir("t1", src, message="head", author=bob)

    rebased = store.rebase_workspace(ws, author=alice)
    assert rebased.conflicts == []
    assert _unmerged(rebased) == {
        "solution/solve.sh": "modify/delete",
        "instruction.md": "modify/delete",
        "environment/ln": "type",
        "environment/dir": "type",
    }
    assert not (root / "solution" / "solve.sh").exists()
    assert (root / "instruction.md").read_text() == "Mine.\n"
    assert (root / "environment" / "ln").is_symlink()
    assert (root / "environment" / "dir" / "inner.txt").read_text() == "now a directory\n"
    assert not [p for p in root.rglob("*") if "~" in p.name]  # no side moved aside under another name

    edit(ws, {"instruction.md": "Mine, with the head's point.\n"})  # resolved: no longer warned about
    warnings: list[str] = []
    store.commit_workspace(ws, message="m", if_base=moved.commit, author=alice, warnings=warnings)
    assert len(warnings) == 1
    for path in ("solution/solve.sh (modify/delete)", "environment/ln (type)", "environment/dir (type)"):
        assert path in warnings[0]
    assert "instruction.md" not in warnings[0]


def test_init_removes_stages_left_by_a_crash(store, task, open_ws, ws_root, sgit, clock, alice):
    """R4-T4: an open cut short (the process killed between staging the files and adopting them)
    leaves its stage, a state dir without a record and maybe a draft ref; the next start (init) and
    the hourly maintenance remove them, but never a stage some process still prepares or an open
    workspace."""
    from nacra.core.ids import IdPrefix, new_id
    from nacra.tasks import GitTaskStore

    kept = open_ws()
    live = store.prepare_workspace("t1", root=ws_root)  # still being prepared: its lock is held
    crashed = store.prepare_workspace("t1", root=ws_root)
    store._stages.pop(crashed.id).close()  # the process that staged it died
    states = store.repo / "nacra" / "workspaces"
    old = new_id(IdPrefix.WORKSPACE)  # a stage from before stage records: an index only
    (states / old).mkdir()
    (states / old / "index").write_bytes(b"")
    (ws_root / ".staging" / old).mkdir(parents=True)
    (ws_root / ".staging" / old / "big.bin").write_bytes(b"x" * 1024)
    dead = new_id(IdPrefix.WORKSPACE)  # an adopt that died between the draft ref and the record
    sgit("update-ref", f"refs/tasks/t1/drafts/{dead}", task.commit)

    restarted = GitTaskStore(store.repo, clock=clock, reflink=None, workspaces=ws_root)
    restarted.init()
    assert not Path(crashed.staging).exists() and not (states / crashed.id).exists()
    assert not (ws_root / ".staging" / old).exists() and not (states / old).exists()
    assert f"drafts/{dead}" not in sgit("for-each-ref", "--format=%(refname)")
    assert Path(live.staging).is_dir() and (states / live.id / "index").is_file()
    assert Path(kept.path).is_dir() and (states / kept.id / "record.json").is_file()
    assert f"drafts/{kept.id}" in sgit("for-each-ref", "--format=%(refname)")

    opened = store.adopt_workspace(live, holder=alice, lease_id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E")
    store.discard_workspace_stage(live)
    assert sorted(p.name for p in (states / opened.id).iterdir()) == ["index", "record.json"]
    assert not (ws_root / ".staging").exists()
    another = store.prepare_workspace("t1", root=ws_root)
    store._stages.pop(another.id).close()
    restarted.maintain()  # the sweeper's hourly maintenance sweeps too
    assert not Path(another.staging).exists() and not (states / another.id).exists()
    assert Path(opened.path).is_dir() and Path(kept.path).is_dir()


def test_sweep_does_not_count_a_workspace_closed_meanwhile(store, task, open_ws, monkeypatch, caplog):
    """R5-T4: the sweep lists the state dirs first and takes each workspace's lock later; a workspace
    closed in between (its state dir gone), or being closed by another process (no record.json
    left), was counted and logged as a stage an interrupted workspace_open left. Only stages an open
    left (with their stage.json) count now."""
    from nacra.core.ids import IdPrefix, new_id

    ws = open_ws()
    original = store._ws_lock
    closed: list[str] = []

    def close_first(ws_id):  # type: ignore[no-untyped-def]
        if ws_id == ws.id and not closed:
            closed.append(ws_id)
            store.close_workspace(ws)  # between the sweep's listing and its lock
        return original(ws_id)

    monkeypatch.setattr(store, "_ws_lock", close_first)
    closing = store.repo / "nacra" / "workspaces" / new_id(IdPrefix.WORKSPACE)
    closing.mkdir()  # another process's close, half done: record.json removed, the index not yet
    (closing / "index").write_bytes(b"")
    with caplog.at_level("WARNING", logger="nacra.tasks"):
        assert store.sweep_stages() == 0
    assert closed == [ws.id] and not closing.exists()  # still cleaned up, but no crash to report
    assert "interrupted workspace_open" not in caplog.text
    monkeypatch.undo()
    crashed = store.prepare_workspace("t1", root=Path(ws.path).parent)
    store._stages.pop(crashed.id).close()  # the process that staged it died: that one counts
    with caplog.at_level("WARNING", logger="nacra.tasks"):
        assert store.sweep_stages() == 1
    assert "removed 1 workspace stage(s) an interrupted workspace_open left behind" in caplog.text


def test_sweep_stages_tolerates_a_staging_dir_removed_after_the_check(
    store, task, ws_root, clock, monkeypatch, caplog
):
    """R6-T4: the last stage's clean-up removes the empty <root>/.staging; when that lands between
    the sweep's is_dir() check and its listing, the sweep died with FileNotFoundError: init() failed,
    and the hourly maintenance logged a traceback and left the sweep's other work for the next
    hour. A vanished .staging counts as empty."""
    from nacra.tasks import GitTaskStore

    sweeper = GitTaskStore(store.repo, clock=clock, reflink=None, workspaces=ws_root)
    staging = ws_root / ".staging"
    original = Path.iterdir

    def gone_meanwhile(self):  # type: ignore[no-untyped-def]
        if self == staging and self.is_dir():
            self.rmdir()  # another process's last stage out, right after the check
        return original(self)

    monkeypatch.setattr(Path, "iterdir", gone_meanwhile)
    staging.mkdir(parents=True)
    assert sweeper.sweep_stages() == 0
    staging.mkdir()
    sweeper.init()  # init runs the sweep too, unguarded
    staging.mkdir()
    with caplog.at_level("ERROR", logger="nacra.tasks"):
        sweeper.maintain()
    assert "sweeping workspace stages failed" not in caplog.text
    assert not staging.exists()


def test_a_sweep_leaves_a_stage_being_claimed_alone(store, task, ws_root, clock):
    """R4 review: a claim builds its state dir as `.<ws_id>.tmp`, creates and locks stage.lock in it,
    then renames it. A sweep in that moment (the daemon's hourly maintenance in this process, or
    init in another) found no lock and removed the dir, failing the open. This process's sweep now
    waits on the workspace lock the claim holds; another's leaves a young tmp dir alone, and still
    removes one a dead process left."""
    import os
    import threading
    import time

    from nacra.core.ids import IdPrefix, new_id
    from nacra.tasks import GitTaskStore
    from nacra.tasks import store as store_module

    grace = getattr(store_module, "STAGE_TMP_GRACE_S", 300.0)
    states = store.repo / "nacra" / "workspaces"
    states.mkdir(parents=True, exist_ok=True)
    claiming = states / f".{new_id(IdPrefix.WORKSPACE)}.tmp"  # created, its lock not yet
    claiming.mkdir()
    other = GitTaskStore(store.repo, clock=clock, reflink=None, workspaces=ws_root)  # another process
    other.sweep_stages()
    assert claiming.is_dir()
    dead = states / f".{new_id(IdPrefix.WORKSPACE)}.tmp"
    dead.mkdir()
    old = time.time() - grace - 60
    os.utime(dead, (old, old))
    other.sweep_stages()
    assert not dead.exists() and claiming.is_dir()

    # in this process the claim holds the workspace's lock until its dir has the lock file
    ws_id = new_id(IdPrefix.WORKSPACE)
    from nacra.tasks.store import _StageRecord

    where = _StageRecord(staging=str(ws_root / ".staging" / ws_id), path=str(ws_root / ws_id))
    with store._ws_lock(ws_id):
        claim = threading.Thread(target=store._claim_stage, args=(ws_id, where))
        claim.start()
        claim.join(0.2)
        assert claim.is_alive()  # waits for the lock a sweep of this id would hold
    claim.join(5)
    assert not claim.is_alive() and (states / ws_id / "stage.lock").is_file()
    store.sweep_stages()
    assert (states / ws_id).is_dir()  # live: never swept
    store._release_stage(ws_id)


def test_commit_refuses_a_new_label_value_with_control_characters(store, task, open_ws, alice_agent):
    """R5 C04 owner default: a workspace commit whose task.toml gives a label an ESC sequence is
    refused and the head stays."""
    ws = open_ws()
    edit(ws, {"task.toml": '[metadata]\nsuite = "toy\\u001b[2K\\u001b[1Gowner=alice"\n'})
    with pytest.raises(InvalidRequest, match="label 'suite' holds a raw control"):
        store.commit_workspace(ws, message="labels", if_base=ws.base_commit, author=alice_agent)
    assert store.get("t1").head_commit == ws.base_commit


def test_a_raw_control_character_in_task_toml_is_refused_with_a_fix(store, task, open_ws, alice_agent):
    """R6-MCP-6: a commit whose task.toml has a raw ESC in a [metadata] value is `invalid` with field
    label and a fix naming the line and column (it had neither)."""
    ws = open_ws()
    (Path(ws.path) / "task.toml").write_bytes(b'[metadata]\nsuite = "toy"\nnote = "bad\x1bred"\n')
    with pytest.raises(InvalidRequest) as info:
        store.commit_workspace(ws, message="labels", if_base=ws.base_commit, author=alice_agent)
    assert info.value.details["field"] == "label"
    assert info.value.details["fix"].startswith("correct task.toml at line 3, column 12")
    assert store.get("t1").head_commit == ws.base_commit


def test_a_label_stored_before_the_check_blocks_commits_until_it_is_changed(
    store, make_task, alice, ws_root, alice_agent, monkeypatch
):
    """A task.toml label value stored before the check still loads, but a workspace commit whose tree
    still holds it is refused (the commit validates its whole tree), until the value is changed
    (INTERFACES section 5, Labels)."""
    import nacra.tasks.store as store_module

    toml = '[metadata]\nsuite = "toy\\u001b[2K"\n'
    with monkeypatch.context() as m:  # as it was stored before round 5
        m.setattr(store_module, "check_label_values", lambda labels, where: None)
        store.import_dir("t1", make_task("t1", {"task.toml": toml}), message="import", author=alice)
    assert store.get("t1").labels["suite"] == "toy\x1b[2K"  # still loads
    ws = store.open_workspace(
        "t1", holder=alice_agent, lease_id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E", root=ws_root
    )
    edit(ws, {"instruction.md": "Say hello twice.\n"})
    with pytest.raises(InvalidRequest, match="label 'suite' holds a raw control"):
        store.commit_workspace(ws, message="edit", if_base=ws.base_commit, author=alice_agent)
    edit(ws, {"task.toml": '[metadata]\nsuite = "toy"\n'})
    done = store.commit_workspace(ws, message="edit", if_base=ws.base_commit, author=alice_agent)
    assert store.get("t1").head_commit == done.commit and store.get("t1").labels["suite"] == "toy"
