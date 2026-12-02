"""Choosing and starting the adapter for a trial (:class:`DefaultAdapterFactory`).

* ``command`` -> :class:`~nacra.adapters.command.CommandAdapter`, in the worker process, bound by
  ``command_allow`` (programs it may start; ``None`` = any, the library default, while ``nacra
  worker`` passes ``worker.command_allow``, empty = none) and ``command_sandbox`` (argv prefix).
* ``harbor`` -> :class:`~nacra.adapters.rpc.SubprocessAdapter` running
  ``python -m nacra.adapters.harbor`` on the worker's interpreter; that program runs Harbor from
  the uv environment pinned for the arm's exact version under ``<home>/adapters/``.
* any other kind registered with ``programs={"kind": [argv...]}`` -> that program, which must
  speak ``nacra-adapter/1`` on stdio.

Every child gets an allowlisted base environment plus the leased credential values handed in as
``secret_env``; nothing else from the worker's environment (in particular not its API token).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from nacra import __version__
from nacra.adapters.base import ProgressFn, passthrough_env
from nacra.adapters.command import CommandAdapter
from nacra.adapters.process import DEFAULT_CAPTURE_MAX_BYTES
from nacra.adapters.rpc import DEFAULT_MESSAGE_MAX_BYTES, RpcTimeouts, SubprocessAdapter
from nacra.core.errors import InvalidRequest
from nacra.core.interfaces import Adapter
from nacra.core.models import Trial

__all__ = ["DefaultAdapterFactory"]


class DefaultAdapterFactory:
    """Implements :class:`~nacra.core.interfaces.AdapterFactory` (plus optional per-trial extras)."""

    def __init__(
        self,
        adapters_dir: Path,
        *,
        uv: str = "uv",
        python_version: str = "3.12",
        harbor_executable: str | None = None,
        programs: Mapping[str, Sequence[str]] | None = None,
        environ: Mapping[str, str] | None = None,
        extra_passthrough: Sequence[str] = (),
        timeouts: RpcTimeouts | None = None,
        kill_grace_s: float = 30.0,
        python_executable: str | None = None,
        command_allow: Sequence[str] | None = None,
        command_sandbox: Sequence[str] = (),
        message_max_bytes: int = DEFAULT_MESSAGE_MAX_BYTES,
        capture_max_bytes: int = DEFAULT_CAPTURE_MAX_BYTES,
    ) -> None:
        self.adapters_dir = adapters_dir
        self.capture_max_bytes = capture_max_bytes  # each captured stdout/stderr stream
        self.message_max_bytes = message_max_bytes  # an RPC line, or a command result.json
        self.command_allow = list(command_allow) if command_allow is not None else None
        self.command_sandbox = list(command_sandbox)
        self.uv = uv
        self.python_version = python_version
        self.harbor_executable = harbor_executable
        self.programs = {k: list(v) for k, v in (programs or {}).items()}
        for kind in ("command", "harbor", "openenv", "nemogym"):
            if kind in self.programs:
                raise ValueError(f"{kind!r} is a built-in adapter kind")
        self._environ = environ
        self.extra_passthrough = tuple(extra_passthrough)
        self.timeouts = timeouts or RpcTimeouts()
        self.kill_grace_s = kill_grace_s
        self.python_executable = python_executable or sys.executable

    def kinds(self) -> list[str]:
        return sorted({"command", "harbor", "openenv", "nemogym", *self.programs})

    def base_env(self) -> dict[str, str]:
        """The allowlisted part of the worker's environment that children inherit."""
        return passthrough_env(self._environ, extra=self.extra_passthrough)

    def harbor_argv(self) -> list[str]:
        argv = [
            self.python_executable,
            "-m",
            "nacra.adapters.harbor",
            "--adapters-dir",
            str(self.adapters_dir),
            "--uv",
            self.uv,
            "--python",
            self.python_version,
            "--kill-grace",
            str(self.kill_grace_s),
            "--capture-max-bytes",
            str(self.capture_max_bytes),
            "--result-max-bytes",
            str(self.message_max_bytes),
        ]
        if self.harbor_executable:
            argv += ["--harbor-executable", self.harbor_executable]
        return argv

    def openenv_argv(self) -> list[str]:
        return [
            self.python_executable,
            "-m",
            "nacra.adapters.openenv",
            "--lock-dir",
            str(self.adapters_dir / "openenv-ports"),
        ]

    def nemogym_argv(self) -> list[str]:
        return [
            self.python_executable,
            "-m",
            "nacra.adapters.nemogym",
            "--lab-dir",
            str(self.adapters_dir / "nemogym"),
            "--capture-max-bytes",
            str(self.capture_max_bytes),
        ]

    def identity(self, kind: str) -> str | None:
        """A digest of what decides ``kind``'s ``describe`` answer, as far as the worker can see it
        without starting the adapter: this nacra build, the kind's argv and the size and
        modification time of each argv element that names a file or directory (the program, a
        script, the Harbor adapters dir whose version environments it lists), and for ``-m
        <module>`` run on this worker's interpreter, its top-level package's file. ``None`` for an
        unknown kind. A worker keeps a persisted ``describe`` answer only while this is unchanged."""
        if kind == "command":
            argv: list[str] = []
        elif kind == "harbor":
            argv = self.harbor_argv()
        elif kind == "openenv":
            argv = self.openenv_argv()
        elif kind == "nemogym":
            argv = self.nemogym_argv()
        elif kind in self.programs:
            argv = self.programs[kind]
        else:
            return None
        parts: list[object] = [__version__, kind, argv]
        if kind == "command":
            parts += [self.command_allow, self.command_sandbox]
        for i, arg in enumerate(argv):
            if i == 0:
                parts.append(_stamp(shutil.which(arg) if os.sep not in arg else arg))
            elif os.path.isabs(arg):  # the adapter runs in the trial's dir: only these name files
                parts.append(_stamp(arg))
        program = shutil.which(argv[0]) or argv[0] if argv else ""
        if len(argv) >= 3 and argv[1] == "-m" and _same_file(program, sys.executable):
            top = argv[2].partition(".")[0]
            try:
                spec = importlib.util.find_spec(top) if top else None
            except (ImportError, ValueError):
                spec = None
            parts.append(_stamp(spec.origin if spec is not None else None))
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def create(
        self,
        trial: Trial,
        *,
        work_dir: Path,
        secret_env: Mapping[str, str] | None = None,
        log_dir: Path | None = None,
        on_progress: ProgressFn | None = None,
    ) -> Adapter:
        """Start the adapter for ``trial``. ``secret_env`` holds the leased credential values for
        the child's environment; ``log_dir`` receives ``stderr.log``/``stdout.log``/``rpc.jsonl``
        (default ``<work_dir>/adapter``). Raises ``InvalidRequest`` for an unknown kind."""
        kind = trial.spec.harness.kind
        log_dir = log_dir or (work_dir / "adapter")
        log_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        env = {**self.base_env(), **(secret_env or {})}
        if kind == "command":
            return CommandAdapter(
                log_dir=log_dir,
                base_env=self.base_env(),
                secret_env=secret_env,
                on_progress=on_progress,
                kill_grace_s=min(self.kill_grace_s, 10.0),
                allow=self.command_allow,
                sandbox=self.command_sandbox,
                result_max_bytes=self.message_max_bytes,
                capture_max_bytes=self.capture_max_bytes,
                ports=trial.spec.harness.options.get("ports", 0),
            )
        if kind == "harbor":
            argv = self.harbor_argv()
        elif kind == "openenv":
            argv = self.openenv_argv()
        elif kind == "nemogym":
            argv = self.nemogym_argv()
        elif kind in self.programs:
            argv = self.programs[kind]
        else:
            raise InvalidRequest(f"unknown harness kind {kind!r}; this worker supports {self.kinds()}")
        return SubprocessAdapter(
            argv,
            env=env,
            cwd=work_dir,
            log_dir=log_dir,
            on_progress=on_progress,
            timeouts=self.timeouts,
            cancel_grace_s=self.kill_grace_s,
            max_message_bytes=self.message_max_bytes,
            capture_max_bytes=self.capture_max_bytes,
        )


def _stamp(path: str | None) -> list[object] | None:
    """``[path, size, mtime_ns]`` of an existing file or directory, else ``None``."""
    if not path:
        return None
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return [os.path.realpath(path), st.st_size, st.st_mtime_ns]


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False
