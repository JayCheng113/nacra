"""Helpers that turn CLI arguments into request inputs and op_ids.

Every mutating command derives its op_id with :func:`nacra.core.ids.make_op_id` from the inputs that
identify the request, so running the same command again replays the first result instead of acting
twice. A few inputs need care because the arguments alone do not identify the request:

* ``task import``: the directory *content* (:func:`dir_digest`), not only its path. The server
  reports a recorded import stale once the task's head moved away from the version it made, so
  importing earlier content again (A, B, then A) imports it under a fresh op_id (``fresh_op``); a
  replay that still holds says ``replayed: the head ... is already`` and exits 0.
* ``campaign apply`` dry runs: the spec hash and the plan window (:func:`plan_window`), so a repeat
  within one plan TTL replays the same, still valid plan. The dry run also asks the server to reuse
  the caller's newest plan of the spec while it holds (``reuse``), so a repeat or the ``--apply``
  after a window boundary gets the reviewed plan too, and a fresh one only once it no longer holds
  (the server's warning says why, unless it was applied). A plan that was applied, expired, whose
  tasks moved or whose spec now selects other tasks (a new or relabelled task) is reported stale by
  the server, and the command plans afresh (``fresh_op``).
* ``verdict ratify``: the digest of the proposal being ratified, so a later proposal is a new request.
* lease-like requests (``ws open``, ``pause``, ``resume``): the current state they act on.
* ``trials retry``, ``trials cancel``, ``verdict propose``: the arguments alone. The server reports a
  recorded result stale once it stopped holding (the trial failed again, runs again, or the proposal
  was ratified or replaced), and the command acts again under a fresh op_id (``fresh_op``). A replay
  of a result that still holds changed nothing: the command says ``replayed`` and exits 1.
* ``ws commit``: the workspace, ``--if-base``, the message and the head it saw; the server also
  reports a recorded commit stale once the workspace's files changed since. A rerun after the commit
  landed is therefore a new request, which the server answers ``already_landed`` (the same files) or
  with a conflict the CLI explains as this workspace's own commit; a short ``--if-base`` resolves
  against the task's history, so the rerun sends the same full id.
* ``journal note|checkpoint``: the campaign and the text. The server reports an entry stale once its
  own session wrote a newer one of the kind in the scope; ``journal checkpoint`` also writes a
  replayed checkpoint again when anyone else wrote a newer checkpoint in the scope since
  (``nacra.cli.commands.journal_write``).

``--op-id`` on every mutating command overrides the derived value.
"""

from __future__ import annotations

import math
import os
import stat
from datetime import datetime
from pathlib import Path

from nacra.core.errors import InvalidRequest
from nacra.core.ids import digest_file, digest_json

__all__ = ["dir_digest", "parse_labels", "plan_window"]


def dir_digest(root: Path) -> str:
    """Digest of a directory tree: sorted relative paths, file digests, exec bits and symlink targets."""
    if not root.is_dir():
        raise InvalidRequest(f"not a directory: {root}")
    entries: list[list[str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames) + [d for d in dirnames if (Path(dirpath) / d).is_symlink()]:
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                entries.append([rel, "link", os.readlink(path)])
            elif stat.S_ISREG(info.st_mode):
                kind = "exec" if info.st_mode & 0o111 else "file"
                entries.append([rel, kind, digest_file(path)])
    return digest_json(sorted(entries))


def parse_labels(items: list[str] | None) -> dict[str, str]:
    """``["k=v", ...]`` -> ``{"k": "v"}``."""
    labels: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise InvalidRequest(f"expected key=value, got {item!r}")
        labels[key.strip()] = value.strip()
    return labels


def plan_window(now: datetime, ttl_s: float) -> int:
    """Index of the plan-TTL window containing ``now``: the seed of a dry run's op_id.

    A plan created inside a window expires no earlier than the window's end, so replaying a dry run
    within the same window always returns a plan that can still be applied. Across a boundary the
    server's ``reuse`` returns the same plan while it holds (the window is not what keeps it).
    """
    return math.floor(now.timestamp() / ttl_s)
