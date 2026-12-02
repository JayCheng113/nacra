"""Bulk imports: an existing git repository (objects copied, ids preserved) and a directory layout."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.errors import InvalidRequest


@pytest.fixture
def source(tmp_path, write, git):
    """A source repository with tasks/a (three commits), tasks/b, a non-task dir and a README."""
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    write(
        repo,
        {
            "README.md": "benchmark\n",
            "tasks/a/instruction.md": "A v1\n",
            "tasks/a/task.toml": "[metadata]\ndifficulty = 'easy'\n",
            "tasks/a/tests/test.sh": ("#!/bin/sh\nexit 0\n", 0o755),
            "tasks/b/task.toml": "[metadata]\n",
            "tasks/b/environment/Dockerfile": "FROM scratch\n",
            "tasks/_shared/helpers.sh": "echo helper\n",
        },
    )
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c1", when=1_700_000_000)
    write(repo, {"tasks/a/instruction.md": "A v2\n"})
    git(repo, "commit", "-q", "-am", "c2", when=1_700_000_100)
    write(repo, {"README.md": "only the readme\n"})
    git(repo, "commit", "-q", "-am", "c3 (a untouched)", when=1_700_000_200)
    write(repo, {"tasks/a/tests/test.sh": ("#!/bin/sh\nexit 1\n", 0o755)})
    git(repo, "commit", "-q", "-am", "c4", when=1_700_000_300)
    return repo


def test_snapshot_import_preserves_tree_ids(store, source, git, alice):
    report = store.import_git(source, author=alice)
    assert [i.task for i in report.imported] == ["a", "b"]
    assert report.skipped == {}  # _shared is not a task dir and is ignored silently
    a = store.version("a")
    assert a.id == git(source, "rev-parse", "HEAD:tasks/a")
    assert store.version("b").id == git(source, "rev-parse", "HEAD:tasks/b")
    assert a.labels == {"difficulty": "easy"}
    assert a.author == alice
    assert all(i.created and i.versions == 1 for i in report.imported)

    again = store.import_git(source, author=alice)
    assert [(i.task, i.created, i.versions) for i in again.imported] == [("a", False, 0), ("b", False, 0)]


def test_history_import_replays_each_change(store, source, git, sgit, alice):
    report = store.import_git(source, author=alice, tasks=["a"], history=True)
    (item,) = report.imported
    assert item.versions == 3  # c1, c2, c4 changed tasks/a; c3 did not
    for rev in ("HEAD~3", "HEAD~2", "HEAD"):
        tree = git(source, "rev-parse", f"{rev}:tasks/a")
        v = store.version("a", tree)
        assert v.id == tree
    first = store.version("a", git(source, "rev-parse", "HEAD~3:tasks/a"))
    assert first.created_at == datetime.fromtimestamp(1_700_000_000, UTC)
    expected = [git(source, "rev-parse", f"HEAD~{n}:tasks/a") for n in (0, 2, 3)]
    assert [v.id for v in store.history("a")] == expected  # newest first
    body = sgit("log", "-1", "--format=%B", "refs/tasks/a/head")
    assert f"Nacra-Source-Commit: {git(source, 'rev-parse', 'HEAD')}" in body


def test_selected_and_missing_tasks(store, source, alice):
    report = store.import_git(source, author=alice, tasks=["b", "zzz", "_shared"])
    assert [i.task for i in report.imported] == ["b"]
    assert "zzz" in report.skipped and "not a task directory" in report.skipped["_shared"]


def test_import_from_an_older_revision_and_root_layout(store, tmp_path, write, git, alice):
    repo = tmp_path / "flat"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, {"t1/instruction.md": "one\n", "t2/task.toml": "\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c1")
    report = store.import_git(repo, author=alice, path="")
    assert [i.task for i in report.imported] == ["t1", "t2"]


def test_invalid_versions_are_skipped(store, source, write, git, alice):
    write(source, {"tasks/a/environment/escape": "symlink:/etc/hostname"})
    git(source, "add", "-A")
    git(source, "commit", "-q", "-m", "bad link", when=1_700_000_400)
    report = store.import_git(source, author=alice, history=True)
    assert "absolute" in report.skipped["a"]
    assert [i.task for i in report.imported] == ["b"]


def test_bad_sources(store, tmp_path, source, alice):
    with pytest.raises(InvalidRequest, match="not a git repository"):
        store.import_git(tmp_path / "nowhere", author=alice)
    with pytest.raises(InvalidRequest):
        store.import_git(source, author=alice, rev="--upload-pack=evil")
    with pytest.raises(InvalidRequest):
        store.import_git(source, author=alice, rev="no-such-branch")
    with pytest.raises(InvalidRequest):
        store.import_git(source, author=alice, path="missing/dir")


def test_import_tree_from_a_directory_layout(store, tmp_path, write, alice):
    root = tmp_path / "bench"
    write(
        root,
        {
            "tasks/ok-1/instruction.md": "x\n",
            "tasks/ok-2/task.toml": "[metadata]\nsuite = 's'\n",
            "tasks/bad name/instruction.md": "x\n",
            "tasks/broken/task.toml": "nope = [",
            "tasks/not-a-task/readme.txt": "x\n",
            "tasks/.hidden/instruction.md": "x\n",
        },
    )
    report = store.import_tree(root, author=alice, labels={"source": "bench"})
    assert sorted(i.task for i in report.imported) == ["ok-1", "ok-2"]
    assert set(report.skipped) == {"bad name", "broken"}
    assert store.get("ok-2").labels == {"suite": "s", "source": "bench"}

    only = store.import_tree(root / "tasks", author=alice, names=["ok-1", "ghost"])
    assert [(i.task, i.created) for i in only.imported] == [("ok-1", False)]
    assert set(only.skipped) == {"ghost"}  # skips of tasks that were not asked for are not reported

    with pytest.raises(InvalidRequest):
        store.import_tree(Path(tmp_path / "missing"), author=alice)
    with pytest.raises(InvalidRequest, match="itself a task directory"):
        store.import_tree(root / "tasks" / "ok-1", author=alice)
