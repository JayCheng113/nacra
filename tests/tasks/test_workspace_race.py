"""A workspace commit while an editor still writes its files (round 6: C15)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nacra.core.errors import Conflict, InvalidRequest
from nacra.core.models import Workspace
from nacra.tasks.git import GitCommandError

LEASE = "ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E"
UNSTABLE = "fatal: confused by unstable object source data for 0123456789abcdef0123456789abcdef01234567\n"


@pytest.fixture
def ws(store, make_task, home, alice, alice_agent) -> Workspace:  # type: ignore[no-untyped-def]
    store.import_dir("t1", make_task("t1", {"environment/churn.txt": "x" * 1000}), message="m", author=alice)
    return store.open_workspace("t1", holder=alice_agent, lease_id=LEASE, root=home / "ws")


def test_a_file_truncated_during_the_snapshot_is_workspace_changed(store, ws, alice, monkeypatch):
    """R6-MCP-1: an editor rewrites churn.txt (truncate, then write) while the commit hashes it. git
    stages it in the truncated state and its diff-files sees the same truncated state again, with a
    stat it compares in whole seconds, so it reported nothing and the commit took 0 bytes (16 of 24
    MCP rounds). The lstat taken before git read the file (nanosecond mtime and ctime) differs from
    the one after the check: workspace_changed, nothing committed."""
    churn = Path(ws.path) / "environment/churn.txt"
    original_update = type(store)._update_index

    def truncate_then_stage(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
        if flag == "--add":
            churn.write_bytes(b"")  # caught between the truncate and the write
        original_update(self, root, index, flag, paths, *more)

    git = store._git
    original_run = type(git).run

    def run_then_write(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        out = original_run(self, *args, **kwargs)
        if args and args[0] == "diff-files" and churn.stat().st_size == 0:
            churn.write_bytes(b"y" * 1000)  # the write lands right after git's check
        return out

    monkeypatch.setattr(type(store), "_update_index", truncate_then_stage)
    monkeypatch.setattr(type(git), "run", run_then_write)
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    err = info.value
    assert err.details["workspace_changed"] == {"paths": ["environment/churn.txt"]}
    assert "nothing was committed" in err.message
    assert store.version("t1").commit == ws.base_commit  # the head did not move
    monkeypatch.undo()
    result = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert b"y" * 1000 in store.archive("t1", result.version)


def test_unstable_object_source_data_is_workspace_changed(store, ws, alice, monkeypatch):
    """R6-T3: a file rewritten in place while git hashed it made git die with 'confused by unstable
    object source data for <oid>', which _snapshot did not know: the commit was `invalid` with git's
    raw text and no fix. It is workspace_changed now, naming the file whose lstat changed (git names
    only the object), or saying git did not name one."""
    churn = Path(ws.path) / "environment/churn.txt"

    def unstable(rewrite: bool):  # type: ignore[no-untyped-def]
        def update(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
            if rewrite:
                churn.write_bytes(b"z" * 999)
            raise GitCommandError("git update-index failed (exit 128)", stderr=UNSTABLE)

        return update

    monkeypatch.setattr(type(store), "_update_index", unstable(True))
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert info.value.details["workspace_changed"] == {"paths": ["environment/churn.txt"]}
    assert "commit again" in info.value.details["fix"]
    monkeypatch.setattr(type(store), "_update_index", unstable(False))
    with pytest.raises(Conflict) as info:
        store.snapshot_workspace(ws)
    assert info.value.details["workspace_changed"] == {"paths": []}
    assert "git did not say which" in info.value.message


def test_an_import_names_the_file_git_found_unstable(store, make_task, alice, monkeypatch):
    """An import has no workspace to keep: it stays `invalid`, with a fix naming the file."""
    src = make_task("t2")

    def unstable(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
        (Path(root) / "instruction.md").write_text("rewritten while git read it\n")
        raise GitCommandError("git update-index failed (exit 128)", stderr=UNSTABLE)

    monkeypatch.setattr(type(store), "_update_index", unstable)
    with pytest.raises(InvalidRequest) as info:
        store.import_dir("t2", src, message="m", author=alice)
    assert info.value.details["fix"].startswith("instruction.md changed while it was read")


def test_a_symlink_gone_while_git_read_it_is_workspace_changed(store, ws, alice, monkeypatch):
    """git's readlink error for a symlink removed (or turned into a file) between its lstat and its
    readlink is a race line too."""
    stderr = 'error: readlink("environment/ln"): No such file or directory\nfatal: Unable to process path\n'

    def gone(self, root, index, flag, paths, *more):  # type: ignore[no-untyped-def]
        raise GitCommandError("git update-index failed (exit 128)", stderr=stderr)

    monkeypatch.setattr(type(store), "_update_index", gone)
    with pytest.raises(Conflict) as info:
        store.snapshot_workspace(ws)
    assert info.value.details["workspace_changed"] == {"paths": ["environment/ln"]}


class _RacedEntry:
    """A directory entry the listing called a FIFO, whose stat then finds it gone or regular."""

    def __init__(self, entry, outcome: str) -> None:
        self._entry, self._outcome = entry, outcome
        self.name, self.path = entry.name, entry.path

    def is_symlink(self) -> bool:
        return False

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return False

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return False

    def stat(self, *, follow_symlinks: bool = True):  # type: ignore[no-untyped-def]
        if self._outcome == "gone":
            raise FileNotFoundError(2, "No such file or directory", self.path)
        return self._entry.stat(follow_symlinks=follow_symlinks)  # a regular file now


def _scandir_racing(name: str, outcome: str):  # type: ignore[no-untyped-def]
    import contextlib
    import os

    real = os.scandir

    @contextlib.contextmanager
    def scandir(path):  # type: ignore[no-untyped-def]
        with real(path) as it:
            yield [_RacedEntry(e, outcome) if e.name == name else e for e in it]

    return scandir


@pytest.mark.parametrize("outcome", ["gone", "regular"])
def test_a_fifo_removed_or_replaced_during_the_scan_is_workspace_changed(
    store, ws, alice, monkeypatch, outcome
):
    """R8-T6: a FIFO removed between the directory listing and its stat made workspace_commit answer
    internal (FileNotFoundError), and one replaced by a regular file was refused as 'a special
    file'. Both are the workspace_changed race now, naming the path; nothing is committed."""
    import nacra.tasks.files as files_mod

    (Path(ws.path) / "environment/pipe").write_text("now a file\n")
    monkeypatch.setattr(files_mod.os, "scandir", _scandir_racing("pipe", outcome))
    with pytest.raises(Conflict) as info:
        store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice)
    assert info.value.details["workspace_changed"] == {"paths": ["environment/pipe"]}
    assert "nothing was committed" in info.value.message
    assert store.version("t1").commit == ws.base_commit
    # outside a workspace (an import) the same race is invalid, naming the path, with a fix
    from nacra.tasks.files import scan_dir

    with pytest.raises(InvalidRequest) as refused:
        scan_dir(Path(ws.path))
    assert refused.value.details["path"] == "environment/pipe" and "try again" in refused.value.details["fix"]
