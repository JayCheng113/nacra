"""Which relative paths a task directory may hold: one rule for the task store and worker staging.

The task store refuses (at import and workspace commit) every path that a worker would refuse when it
stages the task archive, so a task that imports can always be staged: a deterministic staging
refusal never burns a trial's attempts. The rule also covers the names git itself will not store
(its NTFS and HFS look-alikes of ``.git`` and a symlinked ``.gitmodules``), which ``git
update-index`` would otherwise skip with only a message on stderr.
"""

from __future__ import annotations

import re

__all__ = ["member_path_problem"]

# Code points HFS+ ignores in names (git's is_hfs_dotgit): ".g‌it" is ".git" on a Mac.
_HFS_IGNORED = re.compile("[‌-‏‪-‮⁪-⁯﻿]")
# NTFS short (8.3) names of ".gitmodules": "gitmod~1".."gitmod~4", and the hashed fall-back
# "gi7eba~N" shortened to 8 characters (git's is_ntfs_dotgitmodules).
_NTFS_GITMODULES_SHORT = re.compile(
    r"gitmod~[1-4]|gi7eba~[1-9]|gi7eb~[1-9]\d|gi7e~[1-9]\d{2}|gi7~[1-9]\d{3}|gi~[1-9]\d{4}|g~[1-9]\d{5}"
)


def _ntfs_base(part: str) -> str:
    """``part`` as NTFS resolves it: lower case, HFS-ignored code points dropped, anything from an
    alternate-data-stream ``:`` on and trailing dots and spaces cut (``.GIT. ::$DATA`` -> ``.git``)."""
    return _HFS_IGNORED.sub("", part).lower().split(":", 1)[0].rstrip(". ")


def _git_refuses(part: str, *, symlink: bool) -> str | None:
    base = _ntfs_base(part)
    if base in (".git", "git~1"):
        return f"git will not store {part!r}: it is a look-alike of '.git' on some filesystems"
    if symlink and (base == ".gitmodules" or _NTFS_GITMODULES_SHORT.fullmatch(base)):
        return "git will not store a symlinked '.gitmodules' (or a look-alike of it)"
    return None


def member_path_problem(path: str, *, symlink: bool = False) -> str | None:
    """Why the relative POSIX ``path`` cannot be a member of a task directory, or ``None``.

    Refused: empty or absolute paths, NUL bytes, backslashes (a path separator on some systems),
    empty, ``.`` and ``..`` components, ``.git`` components in any letter case (git metadata, also
    on case-insensitive filesystems), the components git refuses to store as look-alikes of
    ``.git`` (``GIT~1``, ``.git.``, ``.git ``, ``.git::$INDEX_ALLOCATION``, ``.g\\u200cit``, ...), and,
    when ``symlink`` is true, a ``.gitmodules`` component or one of its look-alikes.
    """
    if not path:
        return "the path is empty"
    if "\x00" in path:
        return "it contains a NUL byte"
    if "\\" in path:
        return "it contains a backslash (a path separator on some systems)"
    if path.startswith("/"):
        return "it is absolute"
    for part in path.split("/"):
        if part in ("", ".", ".."):
            return "it has an empty, '.' or '..' component"
        if part.lower() == ".git":
            return "it has a '.git' component (git metadata)"
        problem = _git_refuses(part, symlink=symlink)
        if problem is not None:
            return problem
    return None
