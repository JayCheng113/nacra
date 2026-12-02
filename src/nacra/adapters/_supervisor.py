"""Per-trial process supervisor (Linux): no process of a trial outlives the worker that started it.

:class:`nacra.adapters.process.ManagedProcess` starts this file with ``python -I -S`` as the leader
of a new session, in place of the program it runs::

    _supervisor.py <control fd> <status fd> <env fd> <worker pid> <death signal> -- <program argv...>

The supervisor's own interpreter runs with a fixed minimal environment built from constants
(:data:`nacra.adapters.process.SUPERVISOR_ENV`), never the worker's: a trial is the supervisor's
child and runs as the same OS user, and what an executed process started with stays readable in its
``/proc/<pid>/environ``. The first thing the supervisor does is make itself non-dumpable
(``PR_SET_DUMPABLE`` 0), so processes of the same user can read neither its memory nor its
``/proc`` files (the program's environment is in its memory). The program's environment arrives on
``<env fd>`` (the worker always sends one; ``-1`` would give the program the supervisor's fixed
environment) as the length of the rest on one line and NUL-separated ``KEY=VALUE`` entries, read to
end of file before anything else (a short feed exits with status 2), so a trial's ``LD_PRELOAD`` or
``LD_LIBRARY_PATH`` reaches only the program.

The supervisor is a child subreaper, so every descendant of the program that loses its parent
(double forks, ``setsid``) is re-parented here and stays its descendant. It forks the program (which
stays in the supervisor's process group, the group the worker signals), reports ``P<pid>`` (or
``E<errno>`` when the program cannot be executed) on the status fd, and then waits. It SIGKILLs and
reaps every descendant, reports ``X<code>`` (the program's status as ``Popen.returncode`` gives it:
the exit code, or minus the signal) on the status fd, and exits, when

- the control fd reaches end of file: the worker closed it (``ManagedProcess.kill``) or died (the
  kernel closes a dead process's descriptors), or its parent is no longer the worker;
- the parent-death signal arrives (the worker thread that started it died);
- the program exits: whatever it left running is killed, and the supervisor exits with the program's
  status (the same exit code, or the same signal).

A supervisor that is itself SIGKILLed reports no ``X`` record (so the worker knows that the
program's status is unknown, not the supervisor's) and kills nothing: the program dies of its
parent-death signal, but what the program started is re-parented to the nearest subreaper (the
worker, which kills it at the end of the attempt from its ``procs.json`` record) or, when the worker
was killed with it, to init, where it runs until a worker starts on that work dir.

Signals that the worker sends to the process group (``SIGINT``, ``SIGTERM``, ...) reach the program
directly; the supervisor ignores them. It needs no privileges and imports only the standard
library (it runs with ``-I -S``, before and outside the worker's environment).
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import resource
import select
import signal
import sys
import time

_PR_SET_PDEATHSIG = 1
_PR_SET_DUMPABLE = 4
_PR_SET_CHILD_SUBREAPER = 36
_IGNORED = ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGPIPE", "SIGALRM")
_KILL_DEADLINE_S = 10.0


def _prctl():  # type: ignore[no-untyped-def]  # the libc prctl, or None
    try:
        fn = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    fn.restype = ctypes.c_int
    return fn


def _descendants(root: int) -> set[int]:
    """PIDs whose parent chain leads to ``root`` (one scan of ``/proc``)."""
    children: dict[int, list[int]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return set()
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                ppid = int(f.read().rsplit(b")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(name))
    found: set[int] = set()
    stack = list(children.get(root, []))
    while stack:
        pid = stack.pop()
        if pid not in found:
            found.add(pid)
            stack.extend(children.get(pid, []))
    return found


def _read_env(fd: int) -> dict[str, str] | None:
    """The program's environment from ``fd`` (``None`` for ``-1``: inherit ours); closes ``fd``.
    ``ValueError`` when the feed is cut short (its first line is the length of the rest)."""
    if fd < 0:
        return None
    chunks: list[bytes] = []
    try:
        while chunk := os.read(fd, 1 << 16):
            chunks.append(chunk)
    finally:
        os.close(fd)
    size, sep, body = b"".join(chunks).partition(b"\n")
    if not sep or not size.isdigit() or int(size) != len(body):
        raise ValueError("the environment feed was cut short")
    env: dict[str, str] = {}
    for entry in body.split(b"\0") if body else []:
        key, _, value = entry.partition(b"=")
        env[os.fsdecode(key)] = os.fsdecode(value)
    return env


class _Supervisor:
    def __init__(
        self,
        ctrl: int,
        status: int,
        worker: int,
        deathsig: int,
        argv: list[str],
        env: dict[str, str] | None,
        prctl=None,  # type: ignore[no-untyped-def]  # the libc prctl (loaded by main)
    ) -> None:
        self.ctrl, self.status, self.worker, self.deathsig, self.argv = ctrl, status, worker, deathsig, argv
        self.env = env
        self.me = os.getpid()
        self.child = 0
        self.child_status: int | None = None
        self.prctl = prctl if prctl is not None else _prctl()

    # ------------------------------------------------------------------------------ setup
    def setup(self) -> int:
        """Ignore the group's signals, wake up on SIGCHLD and the death signal; returns the read
        end of the wake-up pipe."""
        for name in _IGNORED:
            sig = getattr(signal, name, None)
            if sig is not None and sig != self.deathsig:
                signal.signal(sig, signal.SIG_IGN)
        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_w, False)
        os.set_blocking(wake_r, False)
        signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)
        signal.signal(signal.SIGCHLD, lambda *_: None)
        signal.signal(self.deathsig, lambda *_: None)
        for fd in (self.ctrl, self.status):
            os.set_inheritable(fd, False)
        if self.prctl is not None:
            self.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
            self.prctl(_PR_SET_PDEATHSIG, self.deathsig, 0, 0, 0)
        if os.getppid() != self.worker:  # the worker died before the death signal was armed
            os._exit(127)
        return wake_r

    def spawn(self) -> bool:
        """Fork and execute the program; report ``P<pid>`` or ``E<errno>`` on the status fd."""
        err_r, err_w = os.pipe()  # close-on-exec: end of file means the program was executed
        pid = os.fork()
        if pid == 0:  # the program
            try:
                os.close(err_r)
                signal.set_wakeup_fd(-1)
                for sig in range(1, signal.NSIG):
                    with contextlib.suppress(OSError, ValueError):
                        signal.signal(sig, signal.SIG_DFL)
                signal.pthread_sigmask(signal.SIG_SETMASK, set())
                if self.prctl is not None:
                    self.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
                if os.getppid() != self.me:
                    os._exit(127)
                if self.env is None:
                    os.execvp(self.argv[0], self.argv)  # noqa: S606 (the argv ManagedProcess was given)
                os.execvpe(self.argv[0], self.argv, self.env)  # noqa: S606 (its argv and env)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    os.write(err_w, str(exc.errno or 0).encode())
            finally:
                os._exit(127)
        os.close(err_w)
        data = b""
        while chunk := os.read(err_r, 64):
            data += chunk
        os.close(err_r)
        self.child = pid
        ok = not data
        self._report(f"P{pid}\n" if ok else f"E{data.decode(errors='replace')}\n", last=not ok)
        if not ok:
            os.waitpid(pid, 0)
        return ok

    def _report(self, line: str, *, last: bool) -> None:
        if self.status < 0:
            return
        with contextlib.suppress(OSError):
            os.write(self.status, line.encode())
        if last:
            with contextlib.suppress(OSError):
                os.close(self.status)
            self.status = -1

    @staticmethod
    def detach_stdio() -> None:
        """Hold no end of the program's stdin/stdout pipes (readers see EOF when the program's
        processes close them); stderr is kept only when it is a regular file."""
        null = os.open(os.devnull, os.O_RDWR)
        try:
            keep_err = False
            with contextlib.suppress(OSError):
                keep_err = (os.fstat(2).st_mode & 0o170000) == 0o100000
            for fd in (0, 1) if keep_err else (0, 1, 2):
                os.dup2(null, fd)
        finally:
            os.close(null)

    # ------------------------------------------------------------------------------- loop
    def _reap(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if pid == self.child:
                self.child_status = status

    def kill_all(self) -> None:
        """SIGKILL every descendant and reap them; orphans come back to us (we are their
        subreaper), so repeat until none is left."""
        deadline = time.monotonic() + _KILL_DEADLINE_S
        while time.monotonic() < deadline:
            pids = _descendants(self.me)
            for pid in pids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
            self._reap()
            if not pids and not _descendants(self.me):
                return
            time.sleep(0.002)

    def run(self, wake_r: int) -> None:
        poller = select.poll()
        poller.register(self.ctrl, select.POLLIN | select.POLLHUP | select.POLLERR)
        poller.register(wake_r, select.POLLIN)
        while True:
            self._reap()
            if self.child_status is not None:  # the program exited: kill what it left running
                self.kill_all()
                self.exit_like(self.child_status)
            events = dict(poller.poll(1000))
            woke = b""
            if wake_r in events:
                with contextlib.suppress(BlockingIOError):
                    woke = os.read(wake_r, 512)
            if self.deathsig in woke:  # the worker thread that started us died
                self.stop()
            if self.ctrl in events:
                try:
                    data = os.read(self.ctrl, 64)
                except OSError:
                    data = b""
                if not data:  # the worker closed the control pipe, or died
                    self.stop()
            if os.getppid() != self.worker:
                self.stop()

    def stop(self) -> None:
        self.kill_all()
        self.exit_like(self.child_status)  # the program's own status if it ended before the kill

    def exit_like(self, status: int | None) -> None:
        """Report the program's status (``X<code>``: its exit code, or minus the signal that ended
        it, SIGKILL when the supervisor killed it) on the status fd, then exit with that status."""
        code = -int(signal.SIGKILL) if status is None else os.waitstatus_to_exitcode(status)
        self._report(f"X{code}\n", last=True)  # a supervisor that ends without it was killed itself
        if status is not None and os.WIFEXITED(status):
            os._exit(os.WEXITSTATUS(status))
        sig = os.WTERMSIG(status) if status is not None and os.WIFSIGNALED(status) else signal.SIGKILL
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        signal.set_wakeup_fd(-1)
        with contextlib.suppress(OSError, ValueError):
            signal.signal(sig, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {sig})
        os.kill(os.getpid(), sig)
        os._exit(128 + int(sig))


def main(argv: list[str]) -> None:
    prctl = _prctl()
    if prctl is not None:  # first: nothing of ours (the program's environment) is readable from /proc
        prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)
    try:
        sep = argv.index("--")
        ctrl, status, env_fd, worker, deathsig = (int(a) for a in argv[1:sep])
        program = argv[sep + 1 :]
    except ValueError:
        sys.stderr.write("usage: _supervisor.py CTRL_FD STATUS_FD ENV_FD WORKER_PID DEATHSIG -- PROGRAM...\n")
        os._exit(2)
    if not program:
        os._exit(2)
    try:
        env = _read_env(env_fd)
    except (OSError, ValueError):
        os._exit(2)
    sup = _Supervisor(ctrl, status, worker, deathsig, program, env, prctl)
    wake_r = sup.setup()
    if not sup.spawn():
        os._exit(127)
    sup.detach_stdio()
    sup.run(wake_r)


if __name__ == "__main__":
    main(sys.argv)
