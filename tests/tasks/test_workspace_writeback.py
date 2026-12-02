"""Workspace write-backs and what an editor does to the workspace meanwhile (round 6: C03, C07)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from nacra.core.models import Workspace
from nacra.tasks import store as store_module

LEASE = "ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E"
TEMP_LIKE = ".nacra-wb-0123456789abcdef"


@pytest.fixture
def ws_root(home: Path) -> Path:
    return home / "ws"


def _open(store, task: str, ws_root: Path, holder) -> Workspace:  # type: ignore[no-untyped-def]
    return store.open_workspace(task, holder=holder, lease_id=LEASE, root=ws_root)


def _owed(store, make_task, write, ws_root, alice, alice_agent, bob, files, head):  # type: ignore[no-untyped-def]
    """Task t1 with ``files``; a workspace with its own change (so the commit merges) and a merge
    commit onto a head that changed ``head``, whose write-back is still owed."""
    src = make_task("t1", files)
    store.import_dir("t1", src, message="import", author=alice)
    ws = _open(store, "t1", ws_root, alice_agent)
    root = Path(ws.path)
    (root / "tests" / "w1.txt").write_text("mine\n")
    write(src, head)
    moved = store.import_dir("t1", src, message="the head moves", author=bob)
    store.commit_workspace(ws, message="merge", if_base=moved.commit, author=alice, write_back=False)
    return ws, root


def _symlink_dir(root: Path, rel: str, target: Path) -> None:
    """The editor replaces the directory ``rel`` of the workspace with a symlink to ``target``."""
    folder = root / rel
    for name in os.listdir(folder):
        (folder / name).unlink()
    folder.rmdir()
    folder.symlink_to(target, target_is_directory=True)


def _opened_inodes(monkeypatch) -> set[tuple[int, int]]:  # type: ignore[no-untyped-def]
    """The (device, inode) of every file the task store opens from here on (its ``os.open``)."""
    seen: set[tuple[int, int]] = set()

    class _Spy:
        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(os, name)

        @staticmethod
        def open(*args, **kwargs):  # type: ignore[no-untyped-def]
            fd = os.open(*args, **kwargs)
            st = os.fstat(fd)
            seen.add((st.st_dev, st.st_ino))
            return fd

    monkeypatch.setattr(store_module, "os", _Spy())
    return seen


def _inode(path: Path) -> tuple[int, int]:
    st = os.lstat(path)
    return (st.st_dev, st.st_ino)


def test_a_write_back_never_removes_through_a_symlinked_parent(
    store, make_task, write, ws_root, tmp_path, alice, alice_agent, bob
):
    """R6-T1: the editor replaced environment/rm (where the head removes victim.txt) with a symlink
    to a directory outside the workspace that holds a file with the removed file's content. The owed
    write-back renamed that outside file aside, found the content and deleted it. The path is now
    kept and named, and nothing outside the workspace is touched."""
    files = {"environment/rm/victim.txt": "VICTIM\n", "environment/rm/other.txt": "o\n"}
    ws, root = _owed(
        store, make_task, write, ws_root, alice, alice_agent, bob, files, {"environment/rm/victim.txt": None}
    )
    outside = write(tmp_path / "OUTSIDE", {"victim.txt": "VICTIM\n", "unrelated.txt": "keep me\n"})
    _symlink_dir(root, "environment/rm", outside)
    assert store.sync_workspace_files(ws) == ["environment/rm/victim.txt"]
    assert sorted(os.listdir(outside)) == ["unrelated.txt", "victim.txt"]
    assert (outside / "victim.txt").read_text() == "VICTIM\n"
    assert (root / "environment" / "rm").is_symlink()  # the editor's symlink stays as it is
    assert (root / "tests" / "w1.txt").read_text() == "mine\n"


def test_a_symlink_swapped_in_after_the_plan_never_redirects_a_removal(
    store, make_task, write, ws_root, tmp_path, alice, alice_agent, bob, monkeypatch
):
    """The plan saw a real directory; the editor swaps it for a symlink before the removal's rename.
    The removal works in the directory it opened component by component without following a symlink,
    so the swap cannot redirect it out of the workspace: the path is kept and named."""
    files = {"environment/rm/victim.txt": "VICTIM\n", "environment/rm/other.txt": "o\n"}
    ws, root = _owed(
        store, make_task, write, ws_root, alice, alice_agent, bob, files, {"environment/rm/victim.txt": None}
    )
    outside = write(tmp_path / "OUTSIDE", {"victim.txt": "VICTIM\n"})
    original = type(store)._plan_sync

    def plan_then_swap(self, r, changes, only=None):  # type: ignore[no-untyped-def]
        out = original(self, r, changes, only)
        if only is None:
            (root / "environment" / "rm").rename(root / "environment" / "moved")
            (root / "environment" / "rm").symlink_to(outside, target_is_directory=True)
        return out

    monkeypatch.setattr(type(store), "_plan_sync", plan_then_swap)
    assert store.sync_workspace_files(ws) == ["environment/rm/victim.txt"]
    assert (outside / "victim.txt").read_text() == "VICTIM\n"


def test_a_write_back_never_writes_or_hashes_through_a_symlinked_parent(
    store, make_task, write, ws_root, tmp_path, alice, alice_agent, bob, monkeypatch
):
    """The head rewrites environment/w/w.txt and adds environment/w/new.txt; the editor replaced
    environment/w with a symlink to an outside directory whose w.txt holds the old content. Neither
    is written there, both are kept and named, and the plan never opens the outside file to hash it
    (it read through the link before)."""
    files = {"environment/w/w.txt": "OLD\n"}
    head = {"environment/w/w.txt": "NEW\n", "environment/w/new.txt": "added\n", "zzz.txt": "head\n"}
    ws, root = _owed(store, make_task, write, ws_root, alice, alice_agent, bob, files, head)
    outside = write(tmp_path / "OUTSIDE", {"w.txt": "OLD\n"})
    _symlink_dir(root, "environment/w", outside)
    opened = _opened_inodes(monkeypatch)
    assert store.sync_workspace_files(ws) == ["environment/w/new.txt", "environment/w/w.txt"]
    assert _inode(outside / "w.txt") not in opened
    assert sorted(os.listdir(outside)) == ["w.txt"]
    assert (outside / "w.txt").read_text() == "OLD\n"
    assert (root / "zzz.txt").read_text() == "head\n"  # the rest is written


def test_a_parent_the_head_turns_from_a_file_into_a_directory_is_still_written(
    store, make_task, write, ws_root, alice, alice_agent, bob
):
    """The parent check keeps the case it must allow: the head removes the file environment/x and
    adds environment/x/y.txt, so the file the write-back removes first is where its directory goes."""
    ws, root = _owed(
        store,
        make_task,
        write,
        ws_root,
        alice,
        alice_agent,
        bob,
        {"environment/x": "a file\n"},
        {"environment/x": None, "environment/x/y.txt": "now a directory\n"},
    )
    assert store.sync_workspace_files(ws) == []
    assert (root / "environment" / "x" / "y.txt").read_text() == "now a directory\n"


def test_a_task_file_named_like_a_write_back_temp_file_survives(
    store, make_task, write, ws_root, alice, alice_agent, bob
):
    """R6-T2: the write-back deleted every file named like its temporary files in the directories it
    wrote in, task content included, and the next commit then removed it from the task with no
    warning. It removes only the names it journaled, never task content."""
    ws, root = _owed(
        store,
        make_task,
        write,
        ws_root,
        alice,
        alice_agent,
        bob,
        {f"environment/{TEMP_LIKE}": "legit task content\n", "environment/a.txt": "A1\n"},
        {"environment/a.txt": "A2\n"},
    )
    assert store.sync_workspace_files(ws) == []
    assert (root / "environment" / "a.txt").read_text() == "A2\n"  # the write-back ran
    assert (root / "environment" / TEMP_LIKE).read_text() == "legit task content\n"
    head = store.get("t1").head
    warnings: list[str] = []
    store.commit_workspace(
        ws, message="m", if_base=store.version("t1").commit, author=alice, warnings=warnings
    )
    assert store.get("t1").head == head  # nothing changed: the file is still in the task
    # the import that added it named it; a commit that leaves it as it was does not (R7-T6, C39)
    assert not any(TEMP_LIKE in w for w in warnings)


def test_the_look_alike_warning_fires_only_when_the_path_is_added(store, make_task, write, ws_root, alice):
    """R7-T6 (round 7, C39): the warning about files named like a write-back temporary file came
    on every commit and import, not only when such a file was added. It names only the look-alike
    files a commit adds or changes against the workspace's base, or an import against the head."""
    src = make_task("t1", {f"environment/{TEMP_LIKE}": "content\n"})
    warnings: list[str] = []
    store.import_dir("t1", src, message="import", author=alice, warnings=warnings)
    assert any(TEMP_LIKE in w and "temporary" in w for w in warnings)  # a new task: named
    warnings = []
    write(src, {"instruction.md": "changed\n"})
    store.import_dir("t1", src, message="again", author=alice, warnings=warnings)
    assert not any(TEMP_LIKE in w for w in warnings)  # the head already holds it as it is
    warnings = []
    store.snapshot(src, warnings=warnings, task="t1")  # the control plane's import path
    assert not any(TEMP_LIKE in w for w in warnings)
    ws = _open(store, "t1", ws_root, alice)
    root = Path(ws.path)
    (root / "instruction.md").write_text("edited in the workspace\n")
    warnings = []
    done = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice, warnings=warnings)
    assert not any(TEMP_LIKE in w for w in warnings)  # untouched: not named again
    other = ".nacra-wb-fedcba9876543210"
    (root / "tests" / other).write_text("new\n")
    (root / "environment" / TEMP_LIKE).write_text("changed content\n")
    warnings = []
    store.commit_workspace(ws, message="m2", if_base=done.commit, author=alice, warnings=warnings)
    [text] = [w for w in warnings if "temporary" in w]
    assert text.startswith("2 file(s) are named like a workspace write-back's temporary file")
    assert f"environment/{TEMP_LIKE}, tests/{other}" in text  # changed, and added


def test_a_journaled_temp_name_that_is_task_content_is_never_removed(
    store, make_task, write, ws_root, alice, alice_agent, bob
):
    """Even a journal that names a path of the trees the write-back goes between (task content)
    does not make the write-back remove it."""
    ws, root = _owed(
        store,
        make_task,
        write,
        ws_root,
        alice,
        alice_agent,
        bob,
        {f"environment/{TEMP_LIKE}": "legit task content\n", "environment/a.txt": "A1\n"},
        {"environment/a.txt": "A2\n"},
    )
    journal = store._ws_dir / ws.id / "wb-tmp.json"
    journal.write_text(json.dumps([{"path": "environment/a.txt", "tmp": TEMP_LIKE}]))
    assert store.sync_workspace_files(ws) == []
    assert (root / "environment" / TEMP_LIKE).read_text() == "legit task content\n"
    assert not journal.exists()


# ------------------------------------- round 6 review: no stat or listing by path across a swap


class _PathCalls:
    """Every call by path the task store makes through ``os`` (an ``lstat``, ``stat``, listing or
    walk without a directory descriptor, and the ``os.path`` checks), as (name, path)."""

    _NAMED = ("lstat", "stat", "scandir", "listdir", "walk", "fwalk")
    _PATH_CHECKS = ("lexists", "exists", "isdir", "isfile", "islink")

    def __init__(self, on_call=None) -> None:  # type: ignore[no-untyped-def]
        self.calls: list[tuple[str, str]] = []
        self.on_call = on_call
        outer = self

        class _PathSpy:
            def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
                real = getattr(os.path, name)
                if name not in outer._PATH_CHECKS:
                    return real

                def check(p, *args, **kwargs):  # type: ignore[no-untyped-def]
                    outer.calls.append((name, os.fspath(p)))
                    return real(p, *args, **kwargs)

                return check

        self.path = _PathSpy()

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        real = getattr(os, name)
        if name not in self._NAMED:
            return real

        def call(*args, **kwargs):  # type: ignore[no-untyped-def]
            target = args[0] if args else kwargs.get("top", kwargs.get("path", "."))
            if kwargs.get("dir_fd") is None and not isinstance(target, int):
                self.calls.append((name, os.fspath(target)))
            result = real(*args, **kwargs)
            if self.on_call is not None:
                self.on_call(name, target, kwargs.get("dir_fd"))
            return result

        return call

    def crossed(self, link: Path) -> list[tuple[str, str]]:
        """The calls that read through ``link`` (a symlink an editor swapped in): below it, or a
        stat, listing or check that follows it."""
        below = str(link) + os.sep
        follows = {"stat", "scandir", "listdir", "walk", "fwalk", "exists", "isdir", "isfile"}
        return [(n, p) for n, p in self.calls if p.startswith(below) or (p == str(link) and n in follows)]


def test_the_write_back_plan_never_lists_a_directory_swapped_for_a_symlink(
    store, make_task, write, ws_root, tmp_path, alice, alice_agent, bob, monkeypatch
):
    """Round 6 review: the head turns the directory environment/sub into a file. After the plan read
    every path, the editor swapped environment/sub for a symlink to an outside directory that holds
    a file named like the one the head removes. The plan listed that outside directory (os.walk by
    path) and decided on its names; it now lists through descriptors, sees the symlink, and keeps
    and names the path."""
    files = {"environment/sub/a.txt": "A\n"}
    head = {"environment/sub/a.txt": None, "environment/sub": "now a file\n", "zzz.txt": "head\n"}
    ws, root = _owed(store, make_task, write, ws_root, alice, alice_agent, bob, files, head)
    outside = write(tmp_path / "OUTSIDE", {"a.txt": "A\n"})
    link = root / "environment" / "sub"
    original = type(store)._entry_under

    def read_then_swap(self, r, rel):  # type: ignore[no-untyped-def]
        out = original(self, r, rel)
        if rel == "zzz.txt" and not link.is_symlink():  # the last path read: the swap comes next
            _symlink_dir(root, "environment/sub", outside)
        return out

    monkeypatch.setattr(type(store), "_entry_under", read_then_swap)
    spy = _PathCalls()
    monkeypatch.setattr(store_module, "os", spy)
    kept = store.sync_workspace_files(ws)
    assert spy.crossed(link) == []
    assert "environment/sub" in kept
    assert sorted(os.listdir(outside)) == ["a.txt"] and (outside / "a.txt").read_text() == "A\n"
    assert (root / "zzz.txt").read_text() == "head\n"


def test_a_parent_check_never_looks_through_a_parent_swapped_meanwhile(tmp_path, monkeypatch):
    """_parents_free read each parent of a path the head adds by its path from the workspace root:
    once environment was swapped for a symlink after it was read, environment/sub was read through
    it (outside metadata decided). Each parent is now read in its own parent opened without
    following a symlink, so the swap is seen and the path is not free."""
    root = tmp_path / "ws"
    (root / "environment" / "sub").mkdir(parents=True)
    outside = tmp_path / "OUTSIDE"
    (outside / "sub" / "x").mkdir(parents=True)
    env = root / "environment"

    def swap(name, target, dir_fd):  # type: ignore[no-untyped-def]
        if name == "lstat" and os.fspath(target).endswith("environment") and not env.is_symlink():
            (env / "sub").rmdir()
            env.rmdir()
            env.symlink_to(outside, target_is_directory=True)

    spy = _PathCalls(on_call=swap)
    monkeypatch.setattr(store_module, "os", spy)
    assert store_module._parents_free(root, "environment/sub/x/new.txt", set()) is False
    assert spy.crossed(env) == []


def test_the_commit_checks_never_stat_through_a_symlinked_parent(store, tmp_path, monkeypatch):
    """_maybe_changed (which paths a commit's merge may overwrite) and the snapshot's race check
    (_changed_since) stat by path: through a parent an editor swapped for a symlink they read the
    outside files' metadata. Both now stat in the parent opened without following a symlink, and
    take the swap for a change."""
    root = tmp_path / "ws"
    (root / "environment").mkdir(parents=True)
    outside = tmp_path / "OUTSIDE"
    outside.mkdir()
    (outside / "w.txt").write_text("outside\n")
    (outside / "new.txt").write_text("outside\n")
    link = root / "environment" / "w"
    link.symlink_to(outside, target_is_directory=True)
    spy = _PathCalls()
    monkeypatch.setattr(store_module, "os", spy)
    record = type("R", (), {"path": str(root), "id": "ws_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"})()
    added = store_module._Change("environment/w/new.txt", None, ("100644", "0" * 40))
    assert store._maybe_changed(record, [added]) == {"environment/w/new.txt"}
    sig = (0o100644, 4, 1, 1, 1, 1)
    assert store_module._changed_since(root, {"environment/w/w.txt": sig}) == ["environment/w/w.txt"]
    assert spy.crossed(link) == []


# ---- R7-T2/R7-T3 (round 7, C08): a FIFO or directory swapped in after the lstat of _disk_entry


def _swap_after_lstat(monkeypatch, names: set[str], looks_like: os.stat_result) -> None:  # type: ignore[no-untyped-def]
    """The editor's swap lands right after _disk_entry's lstat: it reports ``names`` as the regular
    file ``looks_like`` while something else is already there."""
    real_lstat = os.lstat

    def lstat(path, *a, **k):  # type: ignore[no-untyped-def]
        if os.fsdecode(path) in names:
            return looks_like
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(store_module.os, "lstat", lstat)


def test_disk_entry_never_blocks_on_a_fifo_swapped_in_after_lstat(store, tmp_path, monkeypatch):
    import threading

    work = tmp_path / "ws"
    work.mkdir()
    (work / "regular.txt").write_text("a\n")
    os.mkfifo(work / "a.txt")
    _swap_after_lstat(monkeypatch, {"a.txt"}, os.lstat(work / "regular.txt"))
    dir_fd = os.open(work, os.O_RDONLY)
    box: dict = {}
    try:
        thread = threading.Thread(
            target=lambda: box.update(e=store._disk_entry("a.txt", dir_fd)), daemon=True
        )
        thread.start()
        thread.join(2.0)
        try:
            assert not thread.is_alive(), "_disk_entry blocked in open() of a FIFO"
        finally:
            if thread.is_alive():  # unblock it, so the test run does not hang
                os.close(os.open(work / "a.txt", os.O_WRONLY | os.O_NONBLOCK))
                thread.join(5)
    finally:
        os.close(dir_fd)
    assert box["e"] == ("other", "")


def test_disk_entry_reports_a_directory_swapped_in_as_other(store, tmp_path, monkeypatch):
    work = tmp_path / "ws"
    work.mkdir()
    (work / "regular.txt").write_text("a\n")
    (work / "d").mkdir()
    _swap_after_lstat(monkeypatch, {"d"}, os.lstat(work / "regular.txt"))
    dir_fd = os.open(work, os.O_RDONLY)
    try:
        assert store._disk_entry("d", dir_fd) == ("other", "")  # was IsADirectoryError
        assert store._disk_entry("regular.txt", dir_fd)[0] == "100644"
    finally:
        os.close(dir_fd)


def test_sync_keeps_a_path_turned_into_a_directory_and_finishes(
    store, make_task, write, ws_root, alice, alice_agent, bob, monkeypatch
):
    """The head rewrites environment/w/w.txt and adds zzz.txt; the editor turns w.txt into a
    directory right after the write-back's lstat of it. The write-back keeps w.txt and names it,
    and writes the rest, instead of stopping with 'make it writable / free disk space'."""
    files = {"environment/w/w.txt": "OLD\n"}
    head = {"environment/w/w.txt": "NEW\n", "zzz.txt": "head\n"}
    ws, root = _owed(store, make_task, write, ws_root, alice, alice_agent, bob, files, head)
    looks_regular = os.lstat(root / "environment" / "w" / "w.txt")
    (root / "environment" / "w" / "w.txt").unlink()
    (root / "environment" / "w" / "w.txt").mkdir()
    (root / "environment" / "w" / "w.txt" / "inner.txt").write_text("the editor's\n")
    _swap_after_lstat(monkeypatch, {"w.txt"}, looks_regular)
    assert store.sync_workspace_files(ws) == ["environment/w/w.txt"]
    assert (root / "environment" / "w" / "w.txt" / "inner.txt").read_text() == "the editor's\n"
    assert (root / "zzz.txt").read_text() == "head\n"  # the rest is written
