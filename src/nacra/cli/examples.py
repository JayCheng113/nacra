"""The examples that ship with Nacra (``examples/`` and ``AGENTS.md``) and ``nacra examples DIR``.

In a wheel they are package data under ``nacra/_examples`` (``pyproject.toml`` force-includes them);
in a source checkout they are read from the repository's ``examples/`` and ``AGENTS.md``. The
adapter SDK (``nacra/sdk/nacra_adapter_sdk.py``) is added as ``adapters/nacra_adapter_sdk.py``,
next to the example adapter that imports it, so the copy runs as it is.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

import nacra
from nacra.core.errors import InvalidRequest, Unavailable

__all__ = ["copy_examples", "example_files"]

_SKIP = {"__pycache__", ".DS_Store"}


def _walk(root: Traversable, prefix: str = "") -> Iterator[tuple[str, Traversable]]:
    for entry in sorted(root.iterdir(), key=lambda e: e.name):
        if entry.name in _SKIP or entry.name.endswith(".pyc"):
            continue
        rel = f"{prefix}{entry.name}"
        if entry.is_dir():
            yield from _walk(entry, rel + "/")
        else:
            yield rel, entry


SDK_COPY = "adapters/nacra_adapter_sdk.py"
"""Where ``nacra examples`` writes the adapter SDK: next to ``adapters/echo_adapter.py``."""


def _with_sdk(files: list[tuple[str, Traversable]]) -> list[tuple[str, Traversable]]:
    from nacra.sdk import SDK_PATH

    if SDK_PATH.is_file() and all(rel != SDK_COPY for rel, _ in files):
        files.append((SDK_COPY, SDK_PATH))
    return sorted(files, key=lambda f: f[0] == "AGENTS.md")  # AGENTS.md stays last


def example_files() -> list[tuple[str, Traversable]]:
    """``(relative path, file)`` of every example file, ``AGENTS.md`` and the adapter SDK
    (:data:`SDK_COPY`) included."""
    packaged = resources.files("nacra") / "_examples"
    if packaged.is_dir():
        return _with_sdk(list(_walk(packaged)))
    checkout = Path(nacra.__file__).resolve().parents[2]  # src/nacra/__init__.py -> repository
    if (checkout / "examples").is_dir():
        files = list(_walk(checkout / "examples"))
        if (checkout / "AGENTS.md").is_file():
            files.append(("AGENTS.md", checkout / "AGENTS.md"))
        return _with_sdk(files)
    raise Unavailable("examples", "this installation ships no examples (nacra/_examples is missing)")


_WRITABLE_FIX = "choose a directory you can write to (or one that does not exist yet in such a directory)"


def _check_dest(dest: Path) -> None:
    """``dest`` is a directory, or can be created as one: neither it nor an ancestor is a file, and
    the nearest one that exists is writable (so a refused copy writes nothing)."""
    fix = "pass a directory that does not exist yet"
    if dest.exists() and not dest.is_dir():
        raise InvalidRequest(f"{dest} is not a directory", fix=fix)
    for existing in (dest, *dest.parents):
        if existing.exists():
            if not existing.is_dir():
                raise InvalidRequest(f"cannot create {dest}: {existing} is not a directory", fix=fix)
            if not os.access(existing, os.W_OK | os.X_OK):
                what = "write to" if existing == dest else "create"
                raise InvalidRequest(
                    f"cannot {what} {dest}: {existing} is not writable (permission denied)", fix=_WRITABLE_FIX
                )
            return


def copy_examples(dest: Path) -> list[str]:
    """Write every example file under ``dest`` (created if needed); never overwrites a file."""
    files = example_files()
    dest = dest.expanduser()
    _check_dest(dest)
    clashes = [rel for rel, _ in files if os.path.lexists(dest / rel)]
    if clashes:
        raise InvalidRequest(
            f"{dest} already has {', '.join(clashes[:3])}{' ...' if len(clashes) > 3 else ''}; "
            "choose a new directory",
            fix="pass a directory that does not exist yet",
        )
    for n, (rel, source) in enumerate(files):
        target = dest / rel
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        except OSError as exc:  # e.g. a permission the check could not see, or a full disk
            reason = (exc.strerror or type(exc).__name__).lower()
            written = f"; {n} of {len(files)} file(s) were written to {dest}" if n else ""
            raise InvalidRequest(f"cannot write {target}: {reason}{written}", fix=_WRITABLE_FIX) from None
    return [rel for rel, _ in files]
