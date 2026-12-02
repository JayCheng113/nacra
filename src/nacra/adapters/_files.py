"""Read a file a trial could have planted, without following it anywhere.

A trial's program (and, for the Harbor adapter, the agent's environment) writes into the attempt's
output directory, and the adapter then reads files back from there as the worker's OS user, outside
any ``worker.command_sandbox``. :func:`read_regular` reads such a file only when it is a regular file
at that very path: every component is opened relative to its parent's descriptor with
``O_NOFOLLOW`` (so a symlink the trial put there, at the file or at a directory on the way, is
refused, never followed to a file the worker's user can read), the file is opened with
``O_NONBLOCK`` (so a FIFO cannot block the read) and ``fstat`` must report a regular file (so a
FIFO, socket, device or directory is refused). At most ``max_bytes`` bytes are read from that
descriptor, whatever size the file claims, so a file that grows while it is read cannot make the
read unbounded either.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import stat
from pathlib import PurePosixPath
from typing import Any

__all__ = [
    "JSON_MAX_DEPTH",
    "BadJson",
    "NotRegularFile",
    "TooLarge",
    "load_json",
    "read_regular",
    "read_regular_tail",
]

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_DIR_FLAGS = os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC
_FILE_FLAGS = os.O_RDONLY | _NOFOLLOW | _NONBLOCK | _CLOEXEC
_CHUNK = 1 << 16

# errno values meaning "something other than a regular file is at that path": a symlink with
# O_NOFOLLOW (ELOOP; some systems say EMLINK or EFTYPE), a FIFO or socket that cannot be opened
# (ENXIO), a non-directory where a directory was expected (ENOTDIR), a directory (EISDIR).
_NOT_REGULAR = frozenset(
    code
    for code in (
        errno.ELOOP,
        errno.ENXIO,
        errno.ENOTDIR,
        errno.EISDIR,
        getattr(errno, "EMLINK", None),
        getattr(errno, "EFTYPE", None),
    )
    if code is not None
)


class NotRegularFile(OSError):
    """The path is a symlink, FIFO, socket, device or directory (or a directory on the way is not a
    real directory): it was not read."""

    def __init__(self, path: str, what: str) -> None:
        super().__init__(errno.EINVAL, f"{path} is not a regular file ({what})")
        self.path = path
        self.what = what


class TooLarge(OSError):
    """The file holds more than ``max_bytes`` bytes; ``size`` is its size when known."""

    def __init__(self, path: str, size: int, max_bytes: int) -> None:
        super().__init__(errno.EFBIG, f"{path} is over {max_bytes} bytes")
        self.path = path
        self.size = size
        self.max_bytes = max_bytes


def _what(mode: int) -> str:
    if stat.S_ISLNK(mode):
        return "a symlink"
    if stat.S_ISFIFO(mode):
        return "a FIFO"
    if stat.S_ISSOCK(mode):
        return "a socket"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "a device"
    if stat.S_ISDIR(mode):
        return "a directory"
    return "not a regular file"


def _parts(relpath: str | os.PathLike[str]) -> list[str]:
    rel = PurePosixPath(os.fspath(relpath))
    parts = list(rel.parts)
    if not parts or rel.is_absolute() or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{os.fspath(relpath)!r} must be a relative path inside the directory")
    return parts


def _open_regular(root: str | os.PathLike[str], relpath: str | os.PathLike[str]) -> tuple[int, int]:
    """``(fd, size)`` of ``root/relpath`` opened read-only, only if it is a regular file there.

    Raises ``FileNotFoundError`` when a component is missing and :class:`NotRegularFile` when one is
    a symlink, FIFO, socket, device or directory (``root`` itself included)."""
    parts = _parts(relpath)
    shown = os.path.join(os.fspath(root), *parts)
    try:
        fd = os.open(root, _DIR_FLAGS)
    except OSError as exc:
        if exc.errno in _NOT_REGULAR:
            raise NotRegularFile(shown, "its directory is a symlink or not a directory") from exc
        raise
    try:
        for name in parts[:-1]:
            try:
                nxt = os.open(name, _DIR_FLAGS, dir_fd=fd)
            except OSError as exc:
                if exc.errno in _NOT_REGULAR:
                    what = f"{name!r} on its path is a symlink or not a directory"
                    raise NotRegularFile(shown, what) from exc
                raise
            os.close(fd)
            fd = nxt
        # lstat first, so a device or FIFO that is there from the start is never opened at all
        # (opening some devices has effects); the fstat below catches one swapped in after it
        before = os.lstat(parts[-1], dir_fd=fd)
        if not stat.S_ISREG(before.st_mode):
            raise NotRegularFile(shown, _what(before.st_mode))
        try:
            leaf = os.open(parts[-1], _FILE_FLAGS, dir_fd=fd)
        except OSError as exc:
            if exc.errno in _NOT_REGULAR:
                what = "a symlink, FIFO, socket or directory"
                with contextlib.suppress(OSError):
                    what = _what(os.lstat(parts[-1], dir_fd=fd).st_mode)
                raise NotRegularFile(shown, what) from exc
            raise
    finally:
        os.close(fd)
    try:
        st = os.fstat(leaf)
        if not stat.S_ISREG(st.st_mode):
            raise NotRegularFile(shown, _what(st.st_mode))
    except BaseException:
        os.close(leaf)
        raise
    return leaf, st.st_size


def read_regular(root: str | os.PathLike[str], relpath: str | os.PathLike[str], max_bytes: int) -> bytes:
    """The bytes of ``root/relpath``, only if it is a regular file and holds at most ``max_bytes``.

    ``relpath`` is relative (``result.json``, ``job/trial/result.json``); no component of it, nor
    ``root``'s last one, may be a symlink. Raises ``FileNotFoundError`` (missing),
    :class:`NotRegularFile` (symlink, FIFO, socket, device or directory: not opened for reading, or
    closed unread) and :class:`TooLarge` (over ``max_bytes``: at most ``max_bytes + 1`` bytes were
    read); other ``OSError``\\ s pass through."""
    fd, size = _open_regular(root, relpath)
    shown = os.path.join(os.fspath(root), os.fspath(relpath))
    try:
        if size > max_bytes:
            raise TooLarge(shown, size, max_bytes)
        chunks: list[bytes] = []
        got = 0
        while got <= max_bytes:
            chunk = os.read(fd, min(_CHUNK, max_bytes + 1 - got))
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        if got > max_bytes:  # it grew while it was read
            raise TooLarge(shown, max(size, got), max_bytes)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_regular_tail(root: str | os.PathLike[str], relpath: str | os.PathLike[str], limit: int) -> bytes:
    """The last ``limit`` bytes (at most) of ``root/relpath``, only if it is a regular file; the
    errors of :func:`read_regular`, except that a large file is not one."""
    fd, size = _open_regular(root, relpath)
    try:
        start = max(0, size - limit)
        chunks: list[bytes] = []
        got = 0
        while got < limit:
            chunk = os.pread(fd, min(_CHUNK, limit - got), start + got)
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


JSON_MAX_DEPTH = 128
"""The deepest nesting of arrays and objects :func:`load_json` accepts in a result file a trial wrote
(a representation bound, not a policy): deeper data could not be checked, validated or written back
as JSON without running out of Python's recursion limit."""


class BadJson(ValueError):
    """A result file that is not JSON the adapter can use; the message says why, without its data.

    ``deterministic`` is true for a file that would be refused again if the program ran again and
    wrote it the same way: not UTF-8 (UTF-16, Latin-1), a UTF-8 byte order mark, an integer longer
    than Python reads, nesting deeper than :data:`JSON_MAX_DEPTH`. It is false for a file that may
    just be incomplete (empty, or JSON that ends early: a writer cut short), and for other syntax
    errors (round 11, C15)."""

    def __init__(self, message: str, *, deterministic: bool = False) -> None:
        super().__init__(message)
        self.deterministic = deterministic


def load_json(raw: bytes) -> Any:
    """``raw`` (UTF-8 JSON) parsed, or :class:`BadJson` naming the problem: not UTF-8, not JSON, an
    integer longer than Python reads (4300 digits), or nesting deeper than :data:`JSON_MAX_DEPTH`."""
    nested = f"nested too deeply (more than {JSON_MAX_DEPTH} levels of arrays or objects)"
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:  # a multi-byte character cut at the very end: incomplete
        raise BadJson("not UTF-8 text", deterministic=exc.reason != "unexpected end of data") from None
    except json.JSONDecodeError as exc:
        bom = exc.msg.startswith("Unexpected UTF-8 BOM")
        if not raw.strip():
            raise BadJson("empty (no JSON value)") from None
        raise BadJson(
            f"not JSON ({exc.msg} at line {exc.lineno} column {exc.colno})", deterministic=bom
        ) from None
    except RecursionError:
        raise BadJson(nested, deterministic=True) from None
    except ValueError as exc:  # int(): "Exceeds the limit (4300 digits) for integer string conversion"
        if "digits" in str(exc):
            raise BadJson("an integer longer than Python reads (4300 digits)", deterministic=True) from None
        raise BadJson(f"not JSON ({type(exc).__name__})") from None
    stack: list[tuple[Any, int]] = [(data, 1)]
    while stack:  # iterative: the check itself never recurses
        value, depth = stack.pop()
        if isinstance(value, (dict, list)):
            if depth > JSON_MAX_DEPTH:
                raise BadJson(nested, deterministic=True)
            children = value.values() if isinstance(value, dict) else value
            stack.extend((child, depth + 1) for child in children if isinstance(child, (dict, list)))
    return data
