"""Pinned Harbor installations: one uv environment per exact version, keyed by its lock hash.

Each arm pins an exact Harbor version (``harness.version``). Installers turn that pin into the argv
prefix that runs exactly that version, plus the hash of the environment's lock so the trial records
what ran:

* :class:`UvVenvInstaller` (default): resolves ``harbor==<version>`` (plus optional exact extra
  pins) with ``uv pip compile`` into a lock file, creates ``<adapters_dir>/<lock hash>/venv`` with
  ``uv venv`` and installs the lock with ``uv pip sync``. Several versions coexist; an environment
  is built once and reused (``harbor-index.json`` maps each pin to its lock, so a later resolution
  never silently changes an existing pin). Concurrent trials on one host serialise on a file lock.
* :class:`UvToolInstaller`: ``uv tool run --from harbor==<version> harbor ...`` (``uvx``); uv
  caches the environment, there is no lock file, so no lock hash is recorded.
* :class:`FixedInstaller`: an already installed ``harbor`` executable whose ``--version`` must
  report the pinned version (developer machines, tests).

All of them refuse version ranges: the pin must be one exact version.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from nacra.adapters.base import AdapterError
from nacra.core.ids import DIGEST_PREFIX, digest_bytes, digest_json

__all__ = [
    "FixedInstaller",
    "HarborInstall",
    "HarborInstaller",
    "Runner",
    "UvToolInstaller",
    "UvVenvInstaller",
    "check_exact_version",
]

_EXACT_VERSION = re.compile(r"^\d+(?:\.\d+){0,3}(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?$")
_EXACT_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9,._-]+\])?==[A-Za-z0-9.+!-]+$")
_PACKAGE = "harbor"

Runner = Callable[..., subprocess.CompletedProcess[str]]


def check_exact_version(version: str | None) -> str:
    """The version itself if it is one exact release (``0.27.0``, ``1.2.0rc1``); else UNSUPPORTED."""
    if not version or not _EXACT_VERSION.match(version.strip()):
        raise AdapterError.unsupported(
            f"harness.version must be one exact Harbor version such as '0.27.0', not {version!r}"
        )
    return version.strip()


@dataclass(frozen=True)
class HarborInstall:
    version: str
    argv: list[str]  # prefix that runs the harbor CLI
    lock_hash: str | None = None  # digest of the environment's lock file (None: not locked)
    path: Path | None = None  # environment directory, when there is one
    notes: list[str] = field(default_factory=list)


class HarborInstaller(Protocol):
    def ensure(self, version: str, *, with_pins: Sequence[str] = ()) -> HarborInstall: ...
    def installed_versions(self) -> list[str]: ...


def _check_pins(pins: Sequence[str]) -> list[str]:
    bad = [p for p in pins if not _EXACT_PIN.match(p)]
    if bad:
        raise AdapterError.unsupported(f"extra requirements must be exact pins like 'pkg==1.2.3': {bad}")
    return sorted(pins)


def _run(runner: Runner, argv: list[str], *, timeout: float, what: str) -> str:
    try:
        res = runner(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise AdapterError.prepare_failed(f"{what}: {argv[0]!r} not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise AdapterError.prepare_failed(f"{what}: timed out after {timeout:.0f}s") from exc
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-5:]
        raise AdapterError.prepare_failed(f"{what} failed (exit {res.returncode}): {' | '.join(tail)[:800]}")
    return res.stdout or ""


def _normalize_lock(text: str) -> bytes:
    """Lock lines that define the environment (comments and blank lines dropped)."""
    keep = []
    for line in text.splitlines():
        body = line.split("#", 1)[0].strip()
        if body:
            keep.append(body)
    return ("\n".join(keep) + "\n").encode("utf-8")


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX workers
            yield
            return
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _bin(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (name + (".exe" if os.name == "nt" else ""))


class UvVenvInstaller:
    """Locked uv environments under ``<adapters_dir>/<lock hash>/``."""

    def __init__(
        self,
        adapters_dir: Path,
        *,
        uv: str = "uv",
        python: str | None = "3.12",
        runner: Runner = subprocess.run,
        timeout_s: float = 1800.0,
    ) -> None:
        self.adapters_dir = adapters_dir
        self.uv = uv
        self.python = python
        self._run = runner
        self.timeout_s = timeout_s

    @property
    def index_path(self) -> Path:
        return self.adapters_dir / "harbor-index.json"

    def _read_index(self) -> dict[str, dict[str, str]]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_index(self, index: dict[str, dict[str, str]]) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _ready(self, env_dir: Path, lock_hash: str) -> bool:
        try:
            ready = json.loads((env_dir / "ready.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        return ready.get("lock_hash") == lock_hash and _bin(env_dir / "venv", _PACKAGE).exists()

    def installed_versions(self) -> list[str]:
        versions = set()
        for entry in self._read_index().values():
            env_dir = Path(entry.get("dir", ""))
            if entry.get("version") and self._ready(env_dir, entry.get("lock_hash", "")):
                versions.add(entry["version"])
        return sorted(versions)

    def ensure(self, version: str, *, with_pins: Sequence[str] = ()) -> HarborInstall:
        version = check_exact_version(version)
        requirements = [f"{_PACKAGE}=={version}", *_check_pins(with_pins)]
        spec_key = digest_json({"requirements": requirements, "python": self.python})[len(DIGEST_PREFIX) :][
            :24
        ]
        self.adapters_dir.mkdir(parents=True, exist_ok=True)
        with _file_lock(self.adapters_dir / f".lock-{spec_key}"):
            entry = self._read_index().get(spec_key)
            if entry and self._ready(Path(entry["dir"]), entry["lock_hash"]):
                return self._install(version, Path(entry["dir"]), entry["lock_hash"])
            lock_text = self._resolve(spec_key, requirements)
            lock_hash = digest_bytes(_normalize_lock(lock_text))
            env_dir = self.adapters_dir / lock_hash[len(DIGEST_PREFIX) :][:32]
            if not self._ready(env_dir, lock_hash):
                self._build(env_dir, lock_text, lock_hash, requirements, version)
            index = self._read_index()
            index[spec_key] = {"version": version, "lock_hash": lock_hash, "dir": str(env_dir)}
            self._write_index(index)
            return self._install(version, env_dir, lock_hash)

    def _install(self, version: str, env_dir: Path, lock_hash: str) -> HarborInstall:
        return HarborInstall(
            version=version, argv=[str(_bin(env_dir / "venv", _PACKAGE))], lock_hash=lock_hash, path=env_dir
        )

    def _resolve(self, spec_key: str, requirements: list[str]) -> str:
        staging = self.adapters_dir / f".resolve-{spec_key}"
        staging.mkdir(parents=True, exist_ok=True)
        req_in = staging / "requirements.in"
        req_in.write_text("\n".join(requirements) + "\n", encoding="utf-8")
        lock = staging / "requirements.lock"
        argv = [self.uv, "pip", "compile", str(req_in), "-o", str(lock), "--quiet", "--no-header"]
        if self.python:
            argv += ["--python-version", self.python]
        _run(self._run, argv, timeout=self.timeout_s, what=f"resolving {requirements[0]}")
        try:
            return lock.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise AdapterError.prepare_failed("uv pip compile wrote no lock file") from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _build(
        self, env_dir: Path, lock_text: str, lock_hash: str, requirements: list[str], version: str
    ) -> None:
        if env_dir.exists():
            shutil.rmtree(env_dir)  # a half-built environment from an interrupted install
        env_dir.mkdir(parents=True)
        lock = env_dir / "requirements.lock"
        lock.write_text(lock_text, encoding="utf-8")
        venv = env_dir / "venv"
        argv = [self.uv, "venv", str(venv), "--quiet"]
        if self.python:
            argv += ["--python", self.python]
        _run(self._run, argv, timeout=self.timeout_s, what="creating the harbor environment")
        _run(
            self._run,
            [self.uv, "pip", "sync", str(lock), "--python", str(_bin(venv, "python")), "--quiet"],
            timeout=self.timeout_s,
            what=f"installing {requirements[0]}",
        )
        if not _bin(venv, _PACKAGE).exists():
            raise AdapterError.prepare_failed(
                f"the environment for harbor {version} has no harbor executable"
            )
        ready = {
            "lock_hash": lock_hash,
            "requirements": requirements,
            "python": self.python,
            "version": version,
        }
        (env_dir / "ready.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")


class UvToolInstaller:
    """``uv tool run --from harbor==<version>``: uv builds and caches the environment itself."""

    def __init__(self, *, uv: str = "uv", python: str | None = "3.12") -> None:
        self.uv = uv
        self.python = python

    def installed_versions(self) -> list[str]:
        return []

    def ensure(self, version: str, *, with_pins: Sequence[str] = ()) -> HarborInstall:
        version = check_exact_version(version)
        argv = [self.uv, "tool", "run"]
        if self.python:
            argv += ["--python", self.python]
        argv += ["--from", f"{_PACKAGE}=={version}"]
        for pin in _check_pins(with_pins):
            argv += ["--with", pin]
        argv.append(_PACKAGE)
        return HarborInstall(version=version, argv=argv, notes=["uv tool run: environment is not locked"])


class FixedInstaller:
    """A pre-installed harbor executable; refuses any pin other than the version it reports."""

    def __init__(self, executable: str, *, runner: Runner = subprocess.run, timeout_s: float = 60.0) -> None:
        self.executable = executable
        self._run = runner
        self.timeout_s = timeout_s
        self._version: str | None = None

    def _reported_version(self) -> str:
        if self._version is None:
            out = _run(
                self._run, [self.executable, "--version"], timeout=self.timeout_s, what="harbor --version"
            )
            m = re.search(r"\d+(?:\.\d+){1,3}(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?", out)
            if not m:
                raise AdapterError.prepare_failed("cannot read the version of the installed harbor")
            self._version = m.group(0)
        return self._version

    def installed_versions(self) -> list[str]:
        try:
            return [self._reported_version()]
        except AdapterError:
            return []

    def ensure(self, version: str, *, with_pins: Sequence[str] = ()) -> HarborInstall:
        version = check_exact_version(version)
        if with_pins:
            raise AdapterError.unsupported("extra pins need a uv-managed harbor environment")
        found = self._reported_version()
        if found != version:
            raise AdapterError.unsupported(f"installed harbor is {found}, the arm pins {version}")
        return HarborInstall(version=version, argv=[self.executable], notes=["pre-installed harbor"])
