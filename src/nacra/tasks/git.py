"""A small, typed wrapper around the git command line (no libgit2).

Every command runs in a scrubbed environment: inherited ``GIT_*`` variables are dropped (so a caller
running inside a git hook cannot redirect us to another repository or index), system and global git
config are ignored (no user filters, hooks paths, signing or pagers), prompts are disabled and the
locale is fixed so output is parseable. The repository is always named explicitly with ``--git-dir``.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

from nacra.core.errors import NacraError

__all__ = ["MIN_GIT_VERSION", "CatFile", "Git", "GitCommandError", "GitObject", "git_env"]

MIN_GIT_VERSION = (2, 40, 0)
"""``git merge-tree --write-tree --merge-base`` (the 3-way preview) needs git 2.40."""

_STDERR_TAIL = 2000

_PINNED_CONFIG = (
    # Behaviour-defining settings pinned on every call, whatever the repository config says. Git
    # reads $XDG_CONFIG_HOME/git/ignore and .../attributes by default even without a global config,
    # which would make imported tree ids depend on the user running nacrad.
    "core.excludesFile=" + os.devnull,
    "core.attributesFile=" + os.devnull,
    "core.autocrlf=false",
    "core.fsmonitor=false",
)


class GitCommandError(NacraError):
    """A git command failed. ``details`` carry the subcommand, exit code and the end of stderr."""


_TERM_GRACE_S = 10.0  # after SIGTERM, how long a timed-out git may clean up before SIGKILL
_GROUP_GRACE_S = 2.0  # after git itself exited, how long the rest of its process group may take


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_group_gone(pgid: int) -> bool:
    """Whether no process of the group ``pgid`` (git and the children it started) is left, after
    waiting :data:`_GROUP_GRACE_S` for them, then SIGKILL and as long again."""
    for kill in (False, True):
        if kill:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)
        deadline = time.monotonic() + _GROUP_GRACE_S
        while _group_alive(pgid):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        else:
            return True
    return False


def _run_bounded(
    argv: list[str],
    *,
    input: bytes | None,
    env: Mapping[str, str],
    cwd: Path | None,
    timeout: float,
    what: Sequence[str],
) -> subprocess.CompletedProcess[bytes]:
    """``subprocess.run`` with a deadline for the whole process group git starts (``gc`` runs
    ``repack`` and ``pack-objects`` as children, which a plain timeout would leave running). A
    timeout's error carries git's ``pid`` and ``group_gone``: whether no process of its group was
    left afterwards."""
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env),
        cwd=cwd,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        for sig, grace in ((signal.SIGTERM, _TERM_GRACE_S), (signal.SIGKILL, None)):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, sig)
            try:
                proc.communicate(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                continue
        raise GitCommandError(
            f"git {what[0] if what else ''} timed out after {timeout:g}s and was stopped",
            command=list(what[:2]),
            timed_out=True,
            pid=proc.pid,
            # git can be stopped before it arms its lock cleanup: the caller may then remove the
            # lock files it left, but only once no process of its group is left
            group_gone=_wait_group_gone(proc.pid),
        ) from None
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def git_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The process environment for git: no inherited ``GIT_*``, no system/global config, C locale."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    if extra:
        env.update(extra)
    return env


@dataclass(frozen=True, slots=True)
class GitObject:
    """Header of an object read with ``git cat-file --batch``."""

    oid: str
    type: str
    size: int


class Git:
    """Runs git against one repository (``--git-dir``), optionally with a work tree and index file."""

    def __init__(self, git_dir: Path, *, executable: str = "git") -> None:
        self.git_dir = Path(git_dir)
        self.executable = executable

    # ----------------------------------------------------------------------------- running
    def argv(self, args: Sequence[str], *, work_tree: Path | None = None) -> list[str]:
        argv = [self.executable]
        for setting in _PINNED_CONFIG:
            argv += ["-c", setting]
        argv.append(f"--git-dir={self.git_dir}")
        if work_tree is not None:
            argv.append(f"--work-tree={work_tree}")
        argv.extend(args)
        return argv

    def run(
        self,
        *args: str,
        input: bytes | None = None,
        work_tree: Path | None = None,
        index_file: Path | None = None,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        ok_codes: Sequence[int] = (0,),
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run ``git <args>``; raise :class:`GitCommandError` unless the exit code is in ``ok_codes``.

        ``timeout`` (seconds) bounds the command: git and the processes it started (its own process
        group) get SIGTERM, so git removes its lock files, then SIGKILL if they are still there
        after :data:`_TERM_GRACE_S`; the error has ``timed_out=True``."""
        extra = dict(env or {})
        if index_file is not None:
            extra["GIT_INDEX_FILE"] = str(index_file)
        argv = self.argv(args, work_tree=work_tree)
        if timeout is None:
            proc = subprocess.run(
                argv, input=input, capture_output=True, env=git_env(extra), cwd=cwd, check=False
            )
        else:
            proc = _run_bounded(argv, input=input, env=git_env(extra), cwd=cwd, timeout=timeout, what=args)
        if proc.returncode not in ok_codes:
            raise GitCommandError(
                f"git {args[0] if args else ''} failed (exit {proc.returncode})",
                command=list(args[:2]),
                returncode=proc.returncode,
                stderr=proc.stderr.decode("utf-8", "replace")[-_STDERR_TAIL:],
            )
        return proc

    def out(
        self,
        *args: str,
        input: bytes | None = None,
        work_tree: Path | None = None,
        index_file: Path | None = None,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> str:
        """Stdout of a successful command, decoded and stripped."""
        proc = self.run(*args, input=input, work_tree=work_tree, index_file=index_file, env=env, cwd=cwd)
        return proc.stdout.decode("utf-8", "surrogateescape").strip()

    def rev_parse(self, spec: str) -> str | None:
        """The object id ``spec`` names, or ``None`` if it does not resolve."""
        proc = self.run("rev-parse", "--verify", "--quiet", "--end-of-options", spec, ok_codes=(0, 1))
        text = proc.stdout.decode().strip()
        return text or None

    def cat_file(self, mode: Literal["--batch", "--batch-check"] = "--batch") -> CatFile:
        return CatFile(self, mode)

    def version(self) -> tuple[int, int, int]:
        text = subprocess.run(
            [self.executable, "--version"], capture_output=True, env=git_env(), check=True
        ).stdout.decode()
        m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
        if not m:
            raise GitCommandError(f"cannot parse git version from {text!r}")
        return int(m[1]), int(m[2]), int(m[3] or 0)


class CatFile:
    """A long-lived ``git cat-file --batch`` (or ``--batch-check``) process.

    Requests are answered one at a time, so there is no pipe deadlock. Use as a context manager.
    """

    def __init__(self, git: Git, mode: Literal["--batch", "--batch-check"] = "--batch") -> None:
        self._contents = mode == "--batch"
        self._proc = subprocess.Popen(
            git.argv(["cat-file", mode]),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=git_env(),
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout

    def __enter__(self) -> CatFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None:
            with contextlib.suppress(OSError):
                self._stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._stdout.close()

    def header(self, spec: str) -> GitObject | None:
        """Look up ``spec`` (an oid or ``<tree-ish>:<path>``). ``None`` if missing.

        In ``--batch`` mode the caller must then consume the content with :meth:`body` or
        :meth:`stream`; :meth:`read` does both.
        """
        if "\n" in spec:
            raise ValueError("object spec contains a newline")
        self._stdin.write(spec.encode("utf-8", "surrogateescape") + b"\n")
        self._stdin.flush()
        line = self._stdout.readline()
        if not line:
            raise GitCommandError("git cat-file exited unexpectedly")
        parts = line.decode("utf-8", "surrogateescape").rstrip("\n").split(" ")
        if len(parts) != 3 or not parts[2].isdigit():
            return None  # "<spec> missing" / "<spec> ambiguous"
        return GitObject(parts[0], parts[1], int(parts[2]))

    def body(self, obj: GitObject) -> bytes:
        data = self._stdout.read(obj.size)
        self._stdout.read(1)  # trailing LF
        return data

    def stream(self, obj: GitObject, out: BinaryIO, chunk: int = 1 << 20) -> int:
        """Copy the content of ``obj`` (just looked up with :meth:`header`) to ``out``."""
        left = obj.size
        while left:
            data = self._stdout.read(min(chunk, left))
            if not data:
                raise GitCommandError("git cat-file closed mid-object")
            out.write(data)
            left -= len(data)
        self._stdout.read(1)
        return obj.size

    def reader(self, obj: GitObject) -> _ObjectReader:
        """A file-like view of the content of ``obj``; call :meth:`_ObjectReader.finish` after use."""
        return _ObjectReader(self._stdout, obj.size)

    def read(self, spec: str) -> tuple[GitObject, bytes] | None:
        obj = self.header(spec)
        if obj is None:
            return None
        if not self._contents:
            return obj, b""
        return obj, self.body(obj)

    def oid(self, spec: str) -> str | None:
        """Object id of ``spec`` (content is skipped in ``--batch`` mode)."""
        found = self.read(spec)
        return found[0].oid if found else None


class _ObjectReader:
    """Reads exactly ``size`` bytes of one batch object (for :mod:`tarfile`)."""

    def __init__(self, raw: BinaryIO, size: int) -> None:
        self._raw = raw
        self._left = size

    def read(self, n: int = -1) -> bytes:
        if self._left <= 0:
            return b""
        n = self._left if n < 0 else min(n, self._left)
        data = self._raw.read(n)
        self._left -= len(data)
        return data

    def finish(self) -> None:
        while self._left > 0:
            if not self.read(1 << 20):
                raise GitCommandError("git cat-file closed mid-object")
        self._raw.read(1)
