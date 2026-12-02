"""The one rule for task member paths, shared by the task store and worker staging."""

from __future__ import annotations

import pytest

from nacra.core.paths import member_path_problem


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/abs",
        "a/../b",
        "a//b",
        "./a",
        "back\\slash",
        "nul\x00",
        ".git/config",
        "x/.GIT/y",
        # git's NTFS look-alikes of .git, which `git update-index` skips without failing
        "GIT~1",
        "x/git~1/data.txt",
        ".git.",
        ".git ",
        "Git~1 .",
        ".git::$INDEX_ALLOCATION",
        ".git :x",
        # git's HFS look-alike (an ignored code point inside)
        "x/.g‌it",
    ],
)
def test_refused_paths(path):
    assert member_path_problem(path) is not None


@pytest.mark.parametrize(
    "path",
    [".gitmodules", "x/.GitModules", ".gitmodules.", "gitmod~1", "GITMOD~4", "gi7eba~1", "gi7eb~12"],
)
def test_a_symlinked_gitmodules_and_its_look_alikes_are_refused(path):
    assert member_path_problem(path, symlink=True) is not None
    assert member_path_problem(path) is None  # a regular file of that name is content


@pytest.mark.parametrize(
    "path",
    [
        "a/b.txt",
        ".gitignore",
        ".gitattributes",
        ".git.x",
        "git~2",
        ".gitx",
        "a:b",
        "gitmod~5",
        "gi7e~023",
        "gi7eba~10",
    ],
)
def test_accepted_paths(path):
    assert member_path_problem(path) is None
    assert member_path_problem(path, symlink=True) is None
