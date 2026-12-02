"""Staging a task version into a trial directory, and removing trial directories again.

The control plane serves a task version as an uncompressed POSIX tar. :func:`fetch_task_archive`
writes it to a file in the attempt's directory (streamed by the HTTP client, so a large task is
never held in the worker's memory) and :func:`extract_task_archive` unpacks it member by member
after validating each one: only regular files, directories and symlinks whose target stays inside
the task are allowed; hard links, devices and FIFOs are refused, and so are the names
:func:`nacra.core.paths.member_path_problem` refuses (absolute paths, ``..`` components,
backslashes: the rule the task store applies at import, so an imported task stages).
Symlink targets are resolved through the archive's whole link graph (a link whose path runs through
another link is resolved the way the OS would), and every created link is checked again with
``realpath`` once all members are in place. The staged directory is then made read-only
(:func:`make_read_only`): adapters that need to change it work on a copy.
"""

from __future__ import annotations

import contextlib
import io
import os
import posixpath
import shutil
import stat
import sys
import tarfile
from pathlib import Path

from nacra.core.errors import InvalidRequest
from nacra.core.interfaces import WorkerAPI
from nacra.core.links import resolve_in_tree
from nacra.core.paths import member_path_problem

__all__ = ["extract_task_archive", "fetch_task_archive", "make_read_only", "remove_tree"]

_MAX_MEMBERS = 200_000


def _check_member(member: tarfile.TarInfo, names: set[str]) -> str:
    name = member.name
    while name.startswith("./"):
        name = name[2:]
    name = name.rstrip("/")
    if not name or name == ".":
        return ""
    problem = member_path_problem(name, symlink=member.issym())  # the rule the store applies
    if problem is not None:
        raise InvalidRequest(f"task archive member {member.name!r} has an unsafe path: {problem}")
    if member.isdev() or member.isfifo() or member.islnk():
        raise InvalidRequest(f"task archive member {member.name!r} has a refused type")
    if member.issym():
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), member.linkname))
        if member.linkname.startswith("/") or target == ".." or target.startswith("../"):
            raise InvalidRequest(f"task archive symlink {member.name!r} points outside the task")
    elif not (member.isfile() or member.isdir()):
        raise InvalidRequest(f"task archive member {member.name!r} has a refused type")
    if name in names:
        raise InvalidRequest(f"task archive has a duplicate member {member.name!r}")
    names.add(name)
    return name


def fetch_task_archive(api: WorkerAPI, task: str, version: str, path: Path) -> int:
    """Write the archive of ``task`` at ``version`` to the file ``path`` (replacing it) and return
    its size. A ``WorkerAPI`` with ``task_archive_to(task, version, out)`` (the HTTP client) streams
    it into the file; any other hands over the bytes of ``task_archive``."""
    stream = getattr(api, "task_archive_to", None)
    with open(path, "wb") as out:
        if callable(stream):
            return int(stream(task, version, out))
        data = api.task_archive(task, version)
        out.write(data)
        return len(data)


def extract_task_archive(source: bytes | Path, dest: Path) -> int:
    """Unpack a task tar (its bytes, or the path of a file that holds it) into the empty (or new)
    directory ``dest``; returns the file count."""
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise InvalidRequest(f"staging directory {dest} is not empty")
    root = dest.resolve()
    files = 0
    created: list[Path] = []
    try:
        archive = (
            {"fileobj": io.BytesIO(source)}
            if isinstance(source, bytes | bytearray)
            else {"name": os.fspath(source)}
        )
        with tarfile.open(mode="r:", **archive) as tar:
            names: set[str] = set()
            members = []
            for n, member in enumerate(tar):
                if n >= _MAX_MEMBERS:
                    raise InvalidRequest("task archive has too many members")
                name = _check_member(member, names)
                if name:
                    members.append((name, member))
            links = {name: member.linkname for name, member in members if member.issym()}
            for name in links:
                if resolve_in_tree(name, links) is None:
                    raise InvalidRequest(
                        f"task archive symlink {name!r} points outside the task once its other links "
                        "are followed"
                    )
            for name, member in members:
                target = root / name
                if not (target.parent.resolve() == root or target.parent.resolve().is_relative_to(root)):
                    raise InvalidRequest(f"task archive member {name!r} escapes the staging directory")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if member.issym():
                    os.symlink(member.linkname, target)
                    created.append(target)
                    continue
                src = tar.extractfile(member)
                if src is None:
                    raise InvalidRequest(f"task archive member {name!r} has no data")
                with src, open(target, "xb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(target, 0o755 if member.mode & 0o111 else 0o644)
                files += 1
    except tarfile.TarError as exc:
        raise InvalidRequest(f"task archive is not a valid tar: {exc}") from exc
    escaped = [p for p in created if not Path(os.path.realpath(p)).is_relative_to(root)]
    for link in escaped:
        link.unlink()
    if escaped:
        raise InvalidRequest(
            f"task archive symlink {escaped[0].relative_to(root).as_posix()!r} resolves outside the task"
        )
    return files


def make_read_only(root: Path) -> None:
    """Drop write permission on every file and directory under ``root`` (symlinks untouched)."""
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            p = Path(dirpath, name)
            if p.is_symlink():
                continue
            mode = stat.S_IMODE(p.lstat().st_mode)
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        for name in dirnames:
            p = Path(dirpath, name)
            if not p.is_symlink():
                p.chmod(0o555)
    root.chmod(0o555)


def remove_tree(root: Path) -> None:
    """Remove ``root`` even where staging made it read-only. Missing paths are fine."""
    if not root.exists() and not root.is_symlink():
        return

    def _onexc(func, path, _exc):  # type: ignore[no-untyped-def]
        parent = Path(path).parent
        with contextlib.suppress(OSError):
            parent.chmod(stat.S_IRWXU)
        with contextlib.suppress(OSError):
            if not Path(path).is_symlink():
                Path(path).chmod(stat.S_IRWXU)
        func(path)

    for dirpath, dirnames, _ in os.walk(root):
        for name in dirnames:
            p = Path(dirpath, name)
            if not p.is_symlink():
                with contextlib.suppress(OSError):
                    p.chmod(stat.S_IRWXU)
    with contextlib.suppress(OSError):
        root.chmod(stat.S_IRWXU)
    if sys.version_info >= (3, 12):
        shutil.rmtree(root, onexc=_onexc)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(root, onerror=_onexc)
