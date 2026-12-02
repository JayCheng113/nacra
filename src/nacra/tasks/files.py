"""Writing task trees to disk and to tar archives.

Materialization writes exactly one task directory. Big files are reflinked (copy-on-write clones:
``FICLONE`` on Linux btrfs/XFS/bcachefs, ``clonefile`` on macOS APFS) from a content-addressed blob
cache next to the repository, so N workspaces of a task with large assets share their extents.
Where the filesystem cannot clone, files are written (copied) straight from git. Clones are
independent files: editing one never changes the cache or another workspace.

Every file is created with ``O_EXCL | O_NOFOLLOW`` inside directories this code created, so a
symlink in a task can never redirect a write outside the destination. A workspace write-back works
in a directory an editor may change while it runs: it names every file relative to a directory it
opened one component at a time without following a symlink (:func:`open_parent_dir`,
:meth:`TreeWriter.write_entry_at`), so a symlink swapped in for a parent directory can never
redirect a read, a write, a rename or a removal outside the workspace either.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from nacra.core.errors import InvalidRequest
from nacra.core.paths import member_path_problem
from nacra.tasks.git import CatFile, GitObject
from nacra.tasks.layout import TreeEntry

__all__ = [
    "DEFAULT_REFLINK_THRESHOLD",
    "DirScan",
    "ReflinkFn",
    "Reflinker",
    "TreeWriter",
    "open_parent_dir",
    "prune_empty_dirs",
    "remove_at",
    "remove_tree",
    "scan_dir",
    "system_reflink",
    "write_tar",
]

DEFAULT_REFLINK_THRESHOLD = 64 * 1024
"""Files at least this big are cloned from the blob cache when the filesystem supports reflinks."""

ReflinkFn = Callable[[Path, Path], None]
"""``reflink(src, dst)``: create ``dst`` as a copy-on-write clone of ``src`` or raise ``OSError``."""

_FICLONE = 0x40049409  # _IOW(0x94, 9, int) from <linux/fs.h>
_FILE_MODE = 0o644
_EXEC_MODE = 0o755
_DIR_MODE = 0o755


def _linux_reflink(src: Path, dst: Path) -> None:
    import fcntl

    with open(src, "rb") as fsrc:
        fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.ioctl(fd, _FICLONE, fsrc.fileno())
        except OSError:
            os.close(fd)
            os.unlink(dst)
            raise
        os.close(fd)


def _macos_reflink(src: Path, dst: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(dst))


def system_reflink(src: Path, dst: Path) -> None:
    """Clone ``src`` to ``dst`` with the platform's copy-on-write primitive, or raise ``OSError``."""
    if sys.platform.startswith("linux"):
        _linux_reflink(src, dst)
    elif sys.platform == "darwin":
        _macos_reflink(src, dst)
    else:
        raise OSError(errno.EOPNOTSUPP, "reflink is not supported on this platform", str(dst))


class Reflinker:
    """Remembers, per pair of filesystems, whether reflinks work (probed once with a tiny file)."""

    def __init__(self, reflink: ReflinkFn | None = system_reflink) -> None:
        self._reflink = reflink
        self._known: dict[tuple[int, int], bool] = {}

    def supported(self, src_dir: Path, dst_dir: Path) -> bool:
        if self._reflink is None:
            return False
        key = (src_dir.stat().st_dev, dst_dir.stat().st_dev)
        if key not in self._known:
            self._known[key] = self._probe(src_dir, dst_dir)
        return self._known[key]

    def _probe(self, src_dir: Path, dst_dir: Path) -> bool:
        assert self._reflink is not None
        fd, src_name = tempfile.mkstemp(prefix=".reflink-probe-", dir=src_dir)
        src = Path(src_name)
        dst = dst_dir / f"{src.name}.clone"
        try:
            os.write(fd, b"y")
            os.close(fd)
            self._reflink(src, dst)
            return True
        except OSError:
            return False
        finally:
            src.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)

    def clone(self, src: Path, dst: Path) -> bool:
        """Try a reflink; ``False`` (and nothing created) if it failed."""
        if self._reflink is None:
            return False
        try:
            self._reflink(src, dst)
            return True
        except OSError:
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            return False


_NEW_FILE_FLAGS = (
    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
)


def _open_new(path: Path, mode: int) -> BinaryIO:
    """Create a new file; never follows or replaces an existing entry (``O_EXCL``)."""
    return os.fdopen(os.open(path, _NEW_FILE_FLAGS, mode), "wb")


def _mkdir_new(path: Path) -> None:
    """Create a directory; an existing entry is fine only if it is a real directory."""
    try:
        os.mkdir(path, _DIR_MODE)
    except FileExistsError:
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise InvalidRequest(f"{path} exists and is not a directory", path=str(path)) from None


_DIR_OPEN = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
"""How :func:`open_parent_dir` opens a directory: only to name files relative to it (``O_PATH``
where the OS has it, so a directory without read permission works as it does through a path)."""

_NOT_A_DIRECTORY = frozenset({errno.ENOTDIR, errno.ELOOP, errno.EMLINK})
"""What opening a component with ``O_DIRECTORY | O_NOFOLLOW`` fails with when it is no real
directory: a file (``ENOTDIR``) or a symlink (``ENOTDIR`` or ``ELOOP``; ``EMLINK`` on FreeBSD)."""


@contextlib.contextmanager
def open_parent_dir(root: Path, rel: str, *, create: bool = False) -> Iterator[int | None]:
    """A descriptor of the directory that holds ``rel`` (a ``/``-separated path under ``root``),
    opened one component at a time without following a symlink, closed on exit: a step named
    relative to it (``dir_fd=``) stays inside ``root`` whatever an editor swaps in for a parent
    meanwhile. ``None`` when a parent of ``rel`` is no real directory (a file, or a symlink, which is
    never followed out of ``root``); ``FileNotFoundError`` when one is missing, unless ``create``
    makes the missing ones (mode 0755, as :class:`TreeWriter` does). ``root`` itself is opened as it
    is (it is the caller's)."""
    fds = [os.open(root, _DIR_OPEN)]
    try:
        inside = True
        at = root
        for part in rel.split("/")[:-1]:
            if part in ("", ".", ".."):
                inside = False  # not a name inside the parent: never leave root that way
                break
            at = at / part
            try:
                if create:
                    with contextlib.suppress(FileExistsError):
                        os.mkdir(part, _DIR_MODE, dir_fd=fds[-1])
                fds.append(os.open(part, _DIR_OPEN | getattr(os, "O_NOFOLLOW", 0), dir_fd=fds[-1]))
            except OSError as exc:
                if exc.errno not in _NOT_A_DIRECTORY:  # named by its path, not by its name alone
                    raise OSError(exc.errno, exc.strerror, str(at)) from None
                inside = False
                break
            os.close(fds.pop(-2))
        yield fds[-1] if inside else None
    finally:
        for fd in fds:
            os.close(fd)


def prune_empty_dirs(root: Path, rel: str) -> None:
    """Remove the directory ``rel`` (``/``-separated) under ``root``, then each parent of it up to
    (not including) ``root``, for as long as they are empty: each relative to its own parent, opened
    one component at a time without following a symlink, so nothing outside ``root`` is removed."""
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return
    fds = [os.open(root, _DIR_OPEN)]  # fds[i] is the directory that holds parts[i]
    try:
        for part in parts[:-1]:
            try:
                fds.append(os.open(part, _DIR_OPEN | getattr(os, "O_NOFOLLOW", 0), dir_fd=fds[-1]))
            except OSError:  # no real directory there: nothing under it is the workspace's
                return
        for depth in range(len(parts) - 1, -1, -1):
            try:
                os.rmdir(parts[depth], dir_fd=fds[depth])
            except OSError:  # not empty, gone, or a symlink
                return
    finally:
        for fd in fds:
            os.close(fd)


def remove_at(dir_fd: int, name: str) -> bool:
    """Remove ``name`` in the directory ``dir_fd``: a file or a symlink (never followed), or a
    directory with everything in it. Returns whether anything was there to remove."""
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return False
    try:
        if stat.S_ISDIR(st.st_mode):
            shutil.rmtree(name, dir_fd=dir_fd)  # descriptor-based: never follows a symlink
        else:
            os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:  # removed meanwhile
        return False
    return True


class TreeWriter:
    """Writes blobs of a task tree into a directory (reflink from the blob cache, or copy)."""

    def __init__(
        self,
        batch: CatFile,
        *,
        cache_dir: Path,
        reflinker: Reflinker,
        threshold: int = DEFAULT_REFLINK_THRESHOLD,
    ) -> None:
        self._batch = batch
        self._cache_dir = cache_dir
        self._reflinker = reflinker
        self._threshold = threshold
        self.cloned = 0  # files created as reflinks (for tests and diagnostics)

    def write_all(self, root: Path, entries: Iterable[TreeEntry]) -> None:
        """Write every entry (``ls-tree -r -t`` order) under ``root``, which must exist and be empty."""
        entries = list(entries)
        use_clone = any(e.is_file and (e.size or 0) >= self._threshold for e in entries)
        if use_clone:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            use_clone = self._reflinker.supported(self._cache_dir, root)
        for e in sorted(entries, key=lambda e: e.path):
            self.write_entry(root, e, use_clone=use_clone)

    def write_entry(self, root: Path, e: TreeEntry, *, use_clone: bool = False) -> None:
        target = root / e.path
        self._parents(root, e.path)
        if e.is_tree:
            _mkdir_new(target)
            return
        if e.is_symlink:
            found = self._batch.read(e.oid)
            if found is None:
                raise InvalidRequest(f"missing object {e.oid} for {e.path!r}")
            os.symlink(os.fsdecode(found[1]), target)
            return
        if not e.is_file:
            raise InvalidRequest(f"cannot materialize {e.path!r} (mode {e.mode})", path=e.path)
        mode = _EXEC_MODE if e.is_exec else _FILE_MODE
        if use_clone and (e.size or 0) >= self._threshold:
            cached = self._cached(e.oid, e.size)
            if self._reflinker.clone(cached, target):
                os.chmod(target, mode)
                self.cloned += 1
                return
        obj = self._header(e)
        with _open_new(target, mode) as out:
            self._batch.stream(obj, out)
        os.chmod(target, mode)  # O_CREAT modes are filtered by the umask

    def write_entry_at(self, dir_fd: int, name: str, e: TreeEntry) -> None:
        """Create the file or symlink of ``e`` (``e.path`` names it in errors only) as the new name
        ``name`` in the directory ``dir_fd`` (:func:`open_parent_dir`): relative to that
        directory, so a symlink swapped in for one of its parents meanwhile cannot redirect it. No
        reflink (a write-back writes few files)."""
        if e.is_symlink:
            found = self._batch.read(e.oid)
            if found is None:
                raise InvalidRequest(f"missing object {e.oid} for {e.path!r}")
            os.symlink(os.fsdecode(found[1]), name, dir_fd=dir_fd)
            return
        if not e.is_file:
            raise InvalidRequest(f"cannot materialize {e.path!r} (mode {e.mode})", path=e.path)
        mode = _EXEC_MODE if e.is_exec else _FILE_MODE
        obj = self._header(e)
        with os.fdopen(os.open(name, _NEW_FILE_FLAGS, mode, dir_fd=dir_fd), "wb") as out:
            self._batch.stream(obj, out)
            out.flush()
            os.fchmod(out.fileno(), mode)  # O_CREAT modes are filtered by the umask

    def _parents(self, root: Path, rel: str) -> None:
        parts = rel.split("/")[:-1]
        cur = root
        for p in parts:
            cur = cur / p
            _mkdir_new(cur)

    def _header(self, e: TreeEntry) -> GitObject:
        obj = self._batch.header(e.oid)
        if obj is None:
            raise InvalidRequest(f"missing object {e.oid} for {e.path!r}")
        return obj

    def _cached(self, oid: str, size: int | None) -> Path:
        """The blob cache file for ``oid`` (written once, read-only; rewritten if its size is off)."""
        path = self._cache_dir / oid[:2] / oid
        if path.is_file() and not path.is_symlink() and (size is None or path.stat().st_size == size):
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = self._batch.header(oid)
        if obj is None:
            raise InvalidRequest(f"missing object {oid}")
        fd, tmp = tempfile.mkstemp(prefix=".blob-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as out:
                self._batch.stream(obj, out)
            os.chmod(tmp, 0o444)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path


def write_tar(out: BinaryIO, entries: Iterable[TreeEntry], batch: CatFile) -> None:
    """Deterministic POSIX (pax) tar of a task tree.

    Members are sorted by path; every member has uid/gid 0, empty owner names, mtime 0 and fixed
    modes (dirs 0755, files 0644 or 0755, symlinks 0777). The same tree always gives the same bytes.
    """
    with tarfile.open(fileobj=out, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for e in sorted(entries, key=lambda e: e.path.encode("utf-8", "surrogateescape")):
            info = tarfile.TarInfo(e.path)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if e.is_tree:
                info.type = tarfile.DIRTYPE
                info.mode = _DIR_MODE
                tar.addfile(info)
                continue
            obj = batch.header(e.oid)
            if obj is None:
                raise InvalidRequest(f"missing object {e.oid} for {e.path!r}")
            if e.is_symlink:
                info.type = tarfile.SYMTYPE
                info.mode = 0o777
                info.linkname = os.fsdecode(batch.body(obj))
                tar.addfile(info)
                continue
            if not e.is_file:
                batch.body(obj)
                raise InvalidRequest(f"cannot archive {e.path!r} (mode {e.mode})", path=e.path)
            info.type = tarfile.REGTYPE
            info.mode = _EXEC_MODE if e.is_exec else _FILE_MODE
            info.size = obj.size
            reader = batch.reader(obj)
            tar.addfile(info, reader)  # type: ignore[arg-type]
            reader.finish()


def remove_tree(path: Path) -> bool:
    """``rm -rf`` that also removes read-only files and directories. A symlink is unlinked, never
    followed. Returns whether anything was there to remove."""
    if path.is_symlink() or path.is_file():
        try:
            path.unlink()
        except FileNotFoundError:  # removed meanwhile
            return False
        return True
    if not path.exists():
        return False

    def _onexc(func: Callable[..., object], p: str, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        parent = os.path.dirname(p)
        os.chmod(parent, stat.S_IRWXU)
        if os.path.isdir(p) and not os.path.islink(p):
            os.chmod(p, stat.S_IRWXU)
        func(p)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_onexc)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(path, onerror=lambda f, p, ei: _onexc(f, p, ei[1]))
    return True


@dataclass(frozen=True, slots=True)
class DirScan:
    """What :func:`scan_dir` found under a directory (paths relative to it, POSIX separators)."""

    paths: list[str]  # regular files and symlinks, the content to store
    skipped: list[str]  # git metadata (``.git`` entries) left out
    refused: list[tuple[str, str]]  # (path, why) of what cannot be stored faithfully


def _special_kind(mode: int) -> str:
    if stat.S_ISFIFO(mode):
        return "a FIFO"
    if stat.S_ISSOCK(mode):
        return "a socket"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "a device"
    return "a special file"


def scan_dir(root: Path, *, raced: Callable[[list[str]], Exception] | None = None) -> DirScan:
    """Every entry under ``root`` (symlinks are not followed), sorted, for a byte-exact snapshot.

    Regular files and symlinks are kept whatever ``.gitignore`` files say. ``.git`` entries (in any
    letter case, at any depth) are git metadata: they are skipped, and a directory that held nothing
    else is skipped with them. Empty directories (git cannot store them), FIFOs, sockets, devices and
    names a worker could not stage (:func:`nacra.core.paths.member_path_problem`) are refused.

    An entry the directory listing called special that is gone, or no longer special, when it is
    statted was changed while the scan read it: ``raced([path])`` is raised when given (a workspace
    snapshot's ``workspace_changed`` race), else ``InvalidRequest`` naming the path with a fix to
    try again once the writes are done.
    """
    paths: list[str] = []
    skipped: list[str] = []
    refused: list[tuple[str, str]] = []
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        directory, rel = pending.pop()
        try:
            with os.scandir(directory) as it:
                children = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise InvalidRequest(
                f"cannot read {directory}: {exc.strerror or type(exc).__name__}", path=str(directory)
            ) from exc
        kept = 0
        had_git = False
        for entry in children:
            path = f"{rel}{entry.name}"
            if entry.name.lower() == ".git":
                skipped.append(path)
                had_git = True
                continue
            kept += 1
            if (link := entry.is_symlink()) or entry.is_file(follow_symlinks=False):
                problem = member_path_problem(path, symlink=link)
                if problem is not None:
                    refused.append((path, problem))
                else:
                    paths.append(path)
            elif entry.is_dir(follow_symlinks=False):
                pending.append((Path(entry.path), path + "/"))
            else:
                try:
                    mode: int | None = entry.stat(follow_symlinks=False).st_mode
                except FileNotFoundError:
                    mode = None
                if mode is None or stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode):
                    # removed or replaced between the listing and the stat (round 8, C22)
                    if raced is not None:
                        raise raced([path])
                    raise InvalidRequest(
                        f"{path} changed while the snapshot read {root}",
                        path=path,
                        fix=f"{path} changed while it was read; try again when the writes to it are done",
                    )
                refused.append((path, _special_kind(mode)))
        if rel and not kept and not had_git:
            refused.append((rel.rstrip("/"), "an empty directory (git cannot store it)"))
    return DirScan(paths=sorted(paths), skipped=sorted(skipped), refused=sorted(refused))
