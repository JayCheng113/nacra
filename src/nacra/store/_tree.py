"""Walk a trial directory the same way for the scrubber and the bundle builder.

Both must agree on exactly which files exist, so a file the builder packs is always a file the
scrubber has scanned. The walk never follows symbolic links (a link into the credential tmpfs must
not pull a secret into a bundle), skips special files, and applies the adapter's declared
credential-path globs.
"""

from __future__ import annotations

import io
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from nacra.core.bundle import validate_member_path
from nacra.core.interfaces import OutputChanged, StopCheck, Stopped

__all__ = [
    "BoundedFile",
    "OutputChanged",
    "StopCheck",
    "Stopped",
    "TreeFile",
    "TreeScan",
    "is_excluded",
    "member_bound",
    "open_nofollow",
    "scan_tree",
]


def check_stop(should_stop: StopCheck | None) -> None:
    """Raise :class:`~nacra.core.interfaces.Stopped` once ``should_stop`` says so."""
    if should_stop is not None and should_stop():
        raise Stopped


@dataclass(frozen=True, slots=True)
class TreeFile:
    """A regular file found under the scanned root."""

    path: str  # relative POSIX path (display form for invalid names)
    abspath: Path
    size: int
    mode: int  # permission bits (st_mode & 0o777)


@dataclass(slots=True)
class TreeScan:
    files: list[TreeFile] = field(default_factory=list)  # valid bundle member paths, sorted
    invalid: list[TreeFile] = field(default_factory=list)  # regular files whose names cannot be members
    excluded: list[str] = field(default_factory=list)  # paths matched by an exclude glob
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (path, reason): symlinks, sockets, ...


def _parents(path: str) -> Iterator[str]:
    for parent in PurePosixPath(path).parents:
        text = parent.as_posix()
        if text not in (".", "/"):
            yield text


def is_excluded(rel: str, abspath: Path, patterns: Sequence[str]) -> bool:
    """True when ``rel`` (or one of its parent directories) matches an exclude glob.

    Relative patterns match the path relative to the scanned root; absolute patterns match the
    absolute path. ``*`` also matches ``/`` (``fnmatch`` semantics), so ``creds/*`` covers a whole
    subtree and a plain directory name such as ``creds`` excludes everything below it.
    """
    for pattern in patterns:
        if not pattern:
            continue
        target = abspath.as_posix() if pattern.startswith("/") else rel
        pattern = pattern.rstrip("/") or pattern
        if fnmatchcase(target, pattern):
            return True
        if any(fnmatchcase(parent, pattern) for parent in _parents(target)):
            return True
    return False


def _display(rel: str) -> str:
    """A printable, UTF-8 encodable form of a path that may contain undecodable bytes."""
    return rel.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")


def _valid_member(rel: str) -> bool:
    try:
        rel.encode("utf-8")
        validate_member_path(rel)
    except (UnicodeEncodeError, ValueError):
        return False
    return True


def scan_tree(root: Path, exclude: Sequence[str] = ()) -> TreeScan:
    """List every regular file under ``root`` without following symlinks.

    Excluded directories are not descended into. The result is sorted by path, which is also the
    order of tar members and index entries.
    """
    root = Path(root)
    result = TreeScan()
    root_abs = root.absolute()
    for dirpath, dirnames, filenames in os.walk(root_abs, followlinks=False):
        here = Path(dirpath)
        rel_dir = here.relative_to(root_abs).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        keep: list[str] = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            abspath = here / name
            if is_excluded(rel, abspath, exclude):
                result.excluded.append(_display(rel) + "/")
            elif abspath.is_symlink():
                result.skipped.append((_display(rel), "symlink"))
            else:
                keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            abspath = here / name
            if is_excluded(rel, abspath, exclude):
                result.excluded.append(_display(rel))
                continue
            try:
                st = abspath.lstat()
            except FileNotFoundError:
                continue  # vanished while walking
            if stat.S_ISLNK(st.st_mode):
                result.skipped.append((_display(rel), "symlink"))
                continue
            if not stat.S_ISREG(st.st_mode):
                result.skipped.append((_display(rel), "special file"))
                continue
            if _valid_member(rel):
                result.files.append(TreeFile(rel, abspath, st.st_size, st.st_mode & 0o777))
            else:
                result.invalid.append(TreeFile(_display(rel), abspath, st.st_size, st.st_mode & 0o777))
    result.files.sort(key=lambda f: f.path)
    result.invalid.sort(key=lambda f: f.path)
    result.excluded.sort()
    result.skipped.sort()
    return result


def open_nofollow(path: Path) -> int:
    """Open ``path`` read-only without following a symlink that replaced it after the walk."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    return os.open(path, flags)


def member_bound(member: TreeFile, root: Path, sizes: Mapping[str, int] | None) -> int:
    """How many bytes of ``member`` may be read: its size in ``sizes`` (keyed by the path relative
    to ``root`` as :func:`os.walk` names it) when given, else the size the walk saw. Raises
    :class:`OutputChanged` for a file not in ``sizes`` or whose walk size differs from it: it
    changed after the caller checked the output (round 11, C03)."""
    if sizes is None:
        return member.size
    key = member.abspath.relative_to(Path(root).absolute()).as_posix()
    bound = sizes.get(key)
    if bound is None:
        raise OutputChanged(member.path, "not in the checked output")
    if member.size != bound:
        raise OutputChanged(member.path, f"{member.size} bytes, {bound} when checked")
    return bound


class BoundedFile(io.RawIOBase):
    """A read-only, seekable view of the first ``size`` bytes of an open file: reads and seeks
    never go past ``size`` (a decompressor or a zip reader probing the end sees ``size``), and
    :attr:`over` is set once the file turned out to hold more bytes than that."""

    def __init__(self, raw: io.BufferedIOBase | io.RawIOBase, size: int) -> None:
        super().__init__()
        self._raw = raw
        self._size = size
        self._pos = 0
        self.over = False

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, min(self._size, base + offset))
        return self._pos

    def readinto(self, buffer: memoryview | bytearray) -> int:  # type: ignore[override]
        want = min(len(buffer), self._size - self._pos)
        if want <= 0:
            if self._pos >= self._size and not self.over:
                self._raw.seek(self._size)
                self.over = bool(self._raw.read(1))
            return 0
        self._raw.seek(self._pos)
        data = self._raw.read(want)
        n = len(data)
        buffer[:n] = data
        self._pos += n
        return n
