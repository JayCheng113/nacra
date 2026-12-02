"""Task store: bare git repository, task versions (git tree ids), subtree ids, dep keys, workspaces.

Owner: tasks. Implements ``TaskStore`` from :mod:`nacra.core.interfaces` as :class:`GitTaskStore`.

* :class:`GitTaskStore` -- the store (imports from a directory, a directory layout or an existing git
  repository; versions and history; materialize and deterministic archives; one-task workspaces with
  ``if_base`` commits, 3-way previews and rebase; labels).
* :mod:`nacra.tasks.deps` -- dep keys per evidence kind and STALE determination.
* :mod:`nacra.tasks.layout` -- the Harbor task layout and its structural checks.

The store uses the git command line (git >= 2.40) and needs no libgit2. The control plane builds it
with :func:`open_task_store` (looked up by name in ``nacra.control.wiring``).
"""

from __future__ import annotations

from nacra.core.clock import Clock
from nacra.core.config import NacraConfig
from nacra.tasks.deps import (
    affected_kinds,
    changed_subtrees,
    dep_keys,
    is_current,
    outdated_trials,
    stale_trials,
)
from nacra.tasks.files import DEFAULT_REFLINK_THRESHOLD, ReflinkFn, system_reflink
from nacra.tasks.models import ImportedTask, ImportReport, MergePreview, WorkspaceRebase
from nacra.tasks.store import GitTaskStore

__all__ = [
    "DEFAULT_REFLINK_THRESHOLD",
    "GitTaskStore",
    "ImportReport",
    "ImportedTask",
    "MergePreview",
    "ReflinkFn",
    "WorkspaceRebase",
    "affected_kinds",
    "changed_subtrees",
    "dep_keys",
    "is_current",
    "open_task_store",
    "outdated_trials",
    "stale_trials",
    "system_reflink",
]


def open_task_store(cfg: NacraConfig, clock: Clock | None = None) -> GitTaskStore:
    """The task store of a Nacra home (``<home>/tasks.git``); call ``init()`` before use."""
    return GitTaskStore.from_config(cfg, clock=clock)
