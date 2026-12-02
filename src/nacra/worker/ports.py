"""Loopback ports the worker hands out to adapters (``worker.loopback_ports``).

An adapter that runs a server per trial (an environment server, say) asks for ports in
``describe`` (``AdapterDescription.ports``; the ``command`` harness: ``harness.options.ports``).
The worker gives each attempt ports of its own from the configured ``127.0.0.1`` range for the
attempt's lifetime and takes them back when the attempt ends, so trials in different slots never
share one and adapters need no lock files or port pools of their own. A port that something else
on the host already listens on is skipped (checked by binding it on ``127.0.0.1``). Worker
processes on one host whose ranges overlap do not hand out the same port either: each port handed
out is also claimed with an exclusive ``flock`` on ``<lock_dir>/port-<n>.lock`` for the attempt's
lifetime (the worker's lock dir is ``worker.loopback_lock_dir``, by default
:func:`default_lock_dir`, shared by the worker processes of one OS user), since the bind check
alone passes for both until an adapter binds the port; a worker whose lock dir cannot be used does
not start, and a port whose lock file cannot be opened (no permission, a symlink) is not handed out
(round 10, C07). Any other failure to open one is transient (no free descriptors: the port is
skipped this time), and a lock dir removed under a running worker is created again (round 10
review).

A lock file removed while its port is held (a tmp cleaner removing the lock dir or the file) would
leave the holder's ``flock`` on an unlinked inode and let another worker claim the port on a new
file (round 11, C02). Three checks keep the claim: a claim counts only when the locked descriptor
is still the file at the path (same device and inode); a holder re-checks its claims every
:data:`REVALIDATE_S` seconds (and on every :meth:`LoopbackPorts.acquire` and
:meth:`LoopbackPorts.census`) and claims a removed or replaced file again at the path, with a
WARNING (an ERROR when another process got it first); and a lock file modified less than
:data:`FRESH_GRACE_S` seconds ago (one just created, by a claimer or by a holder claiming it again)
is not handed out until it is older, so the holder claims it again first. The lock files of a
pool's range that are missing when the pool is created are created then, so their grace has started
by the first claim; they are not dated back: a pool started while a tmp cleaner had removed a held
port's file cannot tell that file from one never made, and a dated-back one would hand the port out
before its holder claims it again (round 11 review). A worker's first claims of new lock files so
wait out :data:`FRESH_GRACE_S` (the worker waits for such ports within its ``retry_window_s``).
This is the safe default of an owner decision still open (round 11, C02: an alternative is a
Linux abstract-namespace socket per port); the timings are constructor arguments. A pure
mechanism: the worker learns nothing about what runs on the ports.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import socket
import stat
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nacra.core.errors import InvalidRequest

try:
    import fcntl
except ImportError:  # pragma: no cover - not on POSIX: the bind check only
    fcntl = None  # type: ignore[assignment]

__all__ = ["LoopbackPorts", "PortCensus", "default_lock_dir", "port_free"]

log = logging.getLogger(__name__)


LOCK_DIR_BASE = Path("/tmp")  # noqa: S108 - a fixed, shared dir on purpose; checked private below
"""Where :func:`default_lock_dir` lives: the OS's ``/tmp`` itself, never ``$TMPDIR`` or
:func:`tempfile.gettempdir`, so worker processes of one user started with different ``TMPDIR`` values
still claim ports in one directory (round 9: two such workers handed one port to two trials). A host
without a shared ``/tmp`` sets ``worker.loopback_lock_dir`` instead."""


def default_lock_dir(path: Path | None = None) -> Path | None:
    """The directory the worker processes of this OS user claim loopback ports in: ``path`` (the
    ``worker.loopback_lock_dir`` setting, which must be absolute; ``~`` is expanded) or
    ``/tmp/nacra-loopback-ports-<uid>``, created owner-only. Every worker whose range overlaps
    another's must use the same directory. ``None`` (no cross-process claims, the bind check only)
    only where there is no ``flock``. A directory that cannot be used, because it cannot be created or
    is not a directory this user owns with no access for others (it is never followed through a
    symlink; another local user may have created it first), raises :class:`InvalidRequest`: a
    worker with a port range does not start without its claims, since the bind check alone hands
    one port to two live trials of overlapping workers (round 9 review, C04)."""
    if fcntl is None or not hasattr(os, "getuid"):
        return None
    if path is None:
        path = LOCK_DIR_BASE / f"nacra-loopback-ports-{os.getuid()}"
    path = Path(path).expanduser()
    fix = (
        "set worker.loopback_lock_dir in config.yaml to an absolute path of an owner-only directory "
        "(mode 0700) of this user, the same for every worker whose loopback_ports overlap, or unset "
        "worker.loopback_ports"
    )
    if not path.is_absolute():
        raise InvalidRequest(
            f"the loopback port lock dir {str(path)!r} is not an absolute path (workers started in "
            "other directories would claim ports elsewhere)",
            field="worker.loopback_lock_dir",
            fix=fix,
        )
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except OSError as exc:
        raise InvalidRequest(
            f"cannot create the loopback port lock dir {path} ({exc.strerror or exc})",
            field="worker.loopback_lock_dir",
            fix=fix,
        ) from exc
    try:
        st = path.lstat()
    except OSError as exc:
        raise InvalidRequest(
            f"cannot read the loopback port lock dir {path} ({exc.strerror or exc})",
            field="worker.loopback_lock_dir",
            fix=fix,
        ) from exc
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise InvalidRequest(
            f"the loopback port lock dir {path} is not a private directory of this user (a symlink, "
            "another user's, or open to others), so ports cannot be claimed in it",
            field="worker.loopback_lock_dir",
            fix=fix,
        )
    return path


def port_free(port: int) -> bool:
    """Whether nothing listens on ``127.0.0.1:port`` now (a bind with ``SO_REUSEADDR`` works, as
    a server that will bind it next does)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


@dataclass(frozen=True)
class PortCensus:
    """Why the ports of a range are or are not free now (:meth:`LoopbackPorts.census`)."""

    free: int  # none of the below
    held_here: int  # handed to an attempt of this worker
    claimed_elsewhere: int  # claimed in the lock dir by another worker process
    in_use: int  # another program listens on it (the bind check fails)
    lock_unusable: int = 0  # its lock file under the lock dir cannot be opened (round 10, C07)
    lock_open_failed: int = 0  # its lock file cannot be opened now, a transient error (round 11, C10)
    lock_settling: int = 0  # its lock file was just (re)created: claimable after the grace (C02)

    @property
    def soon_free(self) -> int:
        """Ports that may come free shortly without this worker giving any back: a lock file just
        (re)created, or one that could not be opened for a transient reason."""
        return self.lock_open_failed + self.lock_settling

    def describe(self) -> str:
        text = (
            f"free {self.free}, held here {self.held_here}, claimed by another worker "
            f"{self.claimed_elsewhere}, in use by another program {self.in_use}"
        )
        if self.lock_unusable:
            text += f", lock file unusable {self.lock_unusable}"
        if self.lock_open_failed:
            text += f", lock file not openable now {self.lock_open_failed}"
        if self.lock_settling:
            text += f", lock file just created {self.lock_settling}"
        return text


_LOCK_FLAGS = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
_UNUSABLE_ERRNOS = frozenset(
    {
        errno.EACCES,
        errno.EPERM,
        errno.ELOOP,
        errno.EMLINK,
        errno.EISDIR,
        errno.ENOTDIR,
        errno.ENXIO,
    }
)
"""Errors opening a port's lock file that make that port unusable until someone fixes the file (no
permission; a symlink, which ``O_NOFOLLOW`` refuses with ``ELOOP``, or ``EMLINK`` on some BSDs; a
directory, ``EISDIR``, or a lock dir path that is not a directory, ``ENOTDIR``; a special file,
``ENXIO``: round 11, C10). Any other error (no free descriptors, ``EMFILE``/``ENFILE``) is a
transient shortage, and a lock dir that was removed (``ENOENT``, a tmp cleaner) is created again
(round 10 review)."""

REVALIDATE_S = 1.0
"""How often (seconds) a pool holding claims checks that each held lock file is still the file at
its path, and claims it again when it is not (round 11, C02)."""

FRESH_GRACE_S = 3.0
"""A lock file modified less than this many seconds ago is not handed out (round 11, C02): it was
just (re)created, perhaps after a tmp cleaner removed the file its holder still locks, and the
holder, re-checking every :data:`REVALIDATE_S`, claims it again first. At least twice
:data:`REVALIDATE_S`."""


class LoopbackPorts:
    """A thread-safe pool over one port range. :meth:`acquire` returns ``n`` ports no other
    attempt of this worker holds, no other worker process claimed in ``lock_dir`` (when given) and
    nothing else listens on, or ``None`` when the range has fewer
    free ones; :meth:`release` gives them back. The scan resumes after the last port handed out,
    so a port just released is not handed out again at once (its server may still be closing)."""

    def __init__(
        self,
        ports: Sequence[int] | range,
        *,
        is_free: Callable[[int], bool] = port_free,
        lock_dir: Path | None = None,
        revalidate_s: float = REVALIDATE_S,
        fresh_grace_s: float = FRESH_GRACE_S,
    ) -> None:
        if revalidate_s <= 0 or fresh_grace_s < 0:
            raise ValueError("revalidate_s must be positive and fresh_grace_s not negative")
        self._ports = list(ports)
        self._held: set[int] = set()
        self._lock_dir = lock_dir if fcntl is not None else None
        self._claims: dict[int, int] = {}  # port -> fd holding its flock under lock_dir
        self._unusable_warned: set[int] = set()  # ports whose unopenable lock file was logged
        self._shortage_warned = False  # a transient open failure was logged (until an open works)
        self._next = 0
        self._is_free = is_free
        self._lock = threading.Lock()
        self._released = threading.Condition(self._lock)  # notified when ports are taken back
        self._revalidate_s = revalidate_s
        self._fresh_grace_s = fresh_grace_s
        self._revalidator: threading.Thread | None = None  # runs while claims are held
        self._lost_warned: set[int] = set()  # held ports whose removed lock file was logged
        self._reclaim_failed: set[int] = set()  # held ports another process claimed (ERROR logged)
        if self._lock_dir is not None:
            self._create_missing_lock_files()

    def _create_missing_lock_files(self) -> None:
        """Create the range's missing lock files, so their ``fresh_grace_s`` starts now rather than
        at the first claim. They are not dated back (round 11 review): a file missing now may be
        one a tmp cleaner removed while another worker process still holds its port, and that
        holder must claim the new file first. Any failure is left to :meth:`_claim`, which reports
        it."""
        assert self._lock_dir is not None
        for port in self._ports:
            try:
                fd = os.open(self._lock_dir / f"port-{port}.lock", _LOCK_FLAGS | os.O_EXCL, 0o600)
            except OSError:
                continue  # it exists (or cannot be created): left as it is
            os.close(fd)

    def __len__(self) -> int:
        return len(self._ports)

    @property
    def lock_dir(self) -> Path | None:
        """The directory ports are claimed in (``None``: the bind check only)."""
        return self._lock_dir

    @property
    def span(self) -> str:
        """The range as ``"FIRST-LAST"`` (for logs)."""
        return f"{self._ports[0]}-{self._ports[-1]}" if self._ports else "-"

    def acquire(self, n: int) -> list[int] | None:
        if n <= 0:
            return []
        with self._lock:
            self._revalidate_locked()
            if n > len(self._ports) - len(self._held):
                return None
            got: list[int] = []
            size = len(self._ports)
            for step in range(size):
                port = self._ports[(self._next + step) % size]
                if port in self._held or not self._is_free(port) or not self._claim(port):
                    continue
                got.append(port)
                if len(got) == n:
                    self._next = (self._next + step + 1) % size
                    self._held.update(got)
                    self._start_revalidator()
                    return got
            for port in got:
                self._unclaim(port)
            return None

    def _claim(self, port: int) -> bool:
        """Take ``port``'s host-wide claim (an exclusive ``flock`` held until :meth:`release`);
        ``False`` when another worker process holds it. Without a lock dir every port is claimable.
        A lock file that cannot be opened (no permission, a symlink: ``O_NOFOLLOW``) counts as
        claimed: the bind check alone hands one port to two live trials of overlapping workers
        (round 10, C07), so the port is skipped, with a WARNING once per port naming the file.
        A lock file modified less than ``fresh_grace_s`` ago is not claimed yet, and a claim counts
        only when the locked descriptor is still the file at the path (round 11, C02)."""
        if self._lock_dir is None:
            return True
        path = self._lock_dir / f"port-{port}.lock"
        try:
            fd = self._open_lock(port)
        except OSError as exc:
            if exc.errno not in _UNUSABLE_ERRNOS:
                if not self._shortage_warned:
                    self._shortage_warned = True
                    log.warning(
                        "loopback ports: cannot open the lock file %s now (%s); its port is skipped "
                        "until a later attempt can open it",
                        path,
                        exc.strerror or exc,
                    )
                return False
            if port not in self._unusable_warned:
                self._unusable_warned.add(port)
                log.warning(
                    "loopback ports: not handing out port %d: its lock file %s cannot be opened (%s); "
                    "remove or fix it so the port can be claimed",
                    port,
                    path,
                    exc.strerror or exc,
                )
            return False
        self._unusable_warned.discard(port)
        self._shortage_warned = False
        if self._fresh(fd):
            os.close(fd)  # no flock taken: the holder of a removed file claims it again first
            log.debug("loopback ports: lock file %s was just created; port %d waits", path, port)
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        if not self._is_at_path(fd, port):
            os.close(fd)  # removed or replaced between the open and the flock
            return False
        self._claims[port] = fd
        return True

    def _path(self, port: int) -> Path:
        assert self._lock_dir is not None
        return self._lock_dir / f"port-{port}.lock"

    def _is_at_path(self, fd: int, port: int) -> bool:
        """Whether ``fd`` is still the file at ``port``'s lock path (same device and inode): an
        ``flock`` on a file removed from the path guards nothing (round 11, C02)."""
        try:
            held = os.fstat(fd)
            there = os.stat(self._path(port), follow_symlinks=False)
        except OSError:
            return False
        return (held.st_dev, held.st_ino) == (there.st_dev, there.st_ino) and held.st_nlink > 0

    def _fresh(self, fd: int) -> bool:
        """Whether ``fd``'s file was modified less than ``fresh_grace_s`` seconds ago (either way
        around, so a clock stepped back does not keep it fresh for long)."""
        try:
            mtime = os.fstat(fd).st_mtime
        except OSError:
            return True
        return abs(time.time() - mtime) < self._fresh_grace_s

    def _start_revalidator(self) -> None:
        """Start the thread that re-checks this pool's claims every ``revalidate_s`` (with
        ``self._lock`` held); it ends once the pool holds no claims."""
        if self._lock_dir is None or not self._claims:
            return
        if self._revalidator is not None and self._revalidator.is_alive():
            return
        self._revalidator = threading.Thread(
            target=self._revalidate_loop, name="loopback-port-claims", daemon=True
        )
        self._revalidator.start()

    def _revalidate_loop(self) -> None:
        me = threading.current_thread()
        while True:
            time.sleep(self._revalidate_s)
            with self._lock:
                if self._revalidator is not me:
                    return
                if not self._claims:
                    self._revalidator = None
                    return
                self._revalidate_locked()

    def revalidate(self) -> None:
        """Check that every port this pool holds is still claimed by the file at its lock path, and
        claim a removed or replaced one again (round 11, C02). Runs every ``revalidate_s`` while
        claims are held, and on every :meth:`acquire` and :meth:`census`."""
        with self._lock:
            self._revalidate_locked()

    def _revalidate_locked(self) -> None:
        for port, fd in list(self._claims.items()):
            if self._is_at_path(fd, port):
                self._lost_warned.discard(port)
                self._reclaim_failed.discard(port)
                continue
            path = self._path(port)
            if port not in self._lost_warned:
                self._lost_warned.add(port)
                log.warning(
                    "loopback ports: the lock file %s of port %d, which this worker holds, was removed "
                    "or replaced (a tmp cleaner?); claiming it again",
                    path,
                    port,
                )
            again, why = self._claim_again(port)
            if again is None:
                if port not in self._reclaim_failed:
                    self._reclaim_failed.add(port)
                    log.error(
                        "loopback ports: cannot claim port %d again at %s (%s); another worker process "
                        "may hand it out while an attempt of this worker uses it",
                        port,
                        path,
                        why,
                    )
                continue
            os.close(fd)
            self._claims[port] = again
            self._lost_warned.discard(port)
            self._reclaim_failed.discard(port)
            log.info("loopback ports: claimed port %d again at %s", port, path)

    def _claim_again(self, port: int) -> tuple[int | None, str]:
        """A new descriptor locking the file now at ``port``'s path (created when missing), or
        ``None`` and why not. No grace applies: the holder is the one the grace waits for."""
        try:
            fd = self._open_lock(port)
        except OSError as exc:
            return None, exc.strerror or str(exc)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None, "another process holds its lock"
        if not self._is_at_path(fd, port):
            os.close(fd)
            return None, "it was replaced again"
        return fd, ""

    def _open_lock(self, port: int) -> int:
        """A descriptor of ``port``'s lock file, created when missing. When the lock dir itself is
        gone (a tmp cleaner removed ``/tmp/nacra-loopback-ports-<uid>`` under a running worker),
        it is created again with the checks of :func:`default_lock_dir` and the open retried once;
        a dir that cannot be created again raises the original ``ENOENT`` (logged as an ERROR)."""
        assert self._lock_dir is not None
        path = self._lock_dir / f"port-{port}.lock"
        try:
            return os.open(path, _LOCK_FLAGS, 0o600)
        except FileNotFoundError:
            if self._lock_dir.exists():
                raise
            try:
                default_lock_dir(self._lock_dir)
            except InvalidRequest as exc:
                log.error(
                    "loopback ports: the lock dir %s is gone and cannot be created again: %s",
                    self._lock_dir,
                    exc.message,
                )
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path)) from None
            log.warning("loopback ports: the lock dir %s was removed; created it again", self._lock_dir)
            return os.open(path, _LOCK_FLAGS, 0o600)

    def _claim_state(self, port: int) -> str | None:
        """``"elsewhere"`` when another worker process holds ``port``'s claim now (probed with a
        non-blocking ``flock`` that is dropped at once), ``"unusable"`` when its lock file cannot be
        opened for good and ``"unavailable"`` when it cannot be opened now (:meth:`_claim` skips
        the port either way; round 11, C10), ``"settling"`` when it was just (re)created and is
        not handed out yet: round 11, C02; it may be a holder's file claimed again), else ``None``."""
        if self._lock_dir is None:
            return None
        try:
            fd = self._open_lock(port)
        except OSError as exc:
            return "unusable" if exc.errno in _UNUSABLE_ERRNOS else "unavailable"
        try:
            if self._fresh(fd):
                return "settling"  # not probed: a holder claiming it again must get the flock
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return "elsewhere"
            if not self._is_at_path(fd, port):
                return "unavailable"
        finally:
            os.close(fd)
        return None

    def census(self) -> PortCensus:
        """Count the range's ports by why they are not free now (for the detail of a shortage; a
        snapshot, so another worker may take or give back one meanwhile)."""
        held = claimed = in_use = free = unusable = failed = settling = 0
        with self._lock:
            self._revalidate_locked()
            for port in self._ports:
                state = None if port in self._held else self._claim_state(port)
                if port in self._held:
                    held += 1
                elif state == "elsewhere":
                    claimed += 1
                elif state == "unusable":
                    unusable += 1
                elif state == "unavailable":
                    failed += 1
                elif state == "settling":
                    settling += 1
                elif not self._is_free(port):
                    in_use += 1
                else:
                    free += 1
        return PortCensus(
            free=free,
            held_here=held,
            claimed_elsewhere=claimed,
            in_use=in_use,
            lock_unusable=unusable,
            lock_open_failed=failed,
            lock_settling=settling,
        )

    def wait_released(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for an attempt of this worker to give ports back."""
        with self._released:
            self._released.wait(timeout=max(0.0, timeout))

    def _unclaim(self, port: int) -> None:
        self._lost_warned.discard(port)
        self._reclaim_failed.discard(port)
        fd = self._claims.pop(port, None)
        if fd is not None:
            os.close(fd)  # closing the only descriptor drops the flock

    def release(self, ports: Sequence[int]) -> None:
        with self._lock:
            for port in ports:
                with contextlib.suppress(KeyError):
                    self._held.remove(port)
                self._unclaim(port)
            self._released.notify_all()

    def held(self) -> set[int]:
        with self._lock:
            return set(self._held)
