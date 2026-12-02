"""Result models of the task store beyond the shared ones in :mod:`nacra.core.models`."""

from __future__ import annotations

from pydantic import Field

from nacra.core.models import TaskSubtree, TaskVersion, UnmergedPath, WorkspaceRebase
from nacra.core.types import GitOid, NacraModel, Name

__all__ = ["ImportReport", "ImportedTask", "MergePreview", "WorkspaceRebase"]  # WorkspaceRebase: core

PREVIEW_PATH_LIMIT = 200
"""At most this many paths per list in a :class:`MergePreview` (``truncated`` says when cut)."""


class ImportedTask(NacraModel):
    task: Name
    version: TaskVersion  # the task head after the import
    created: bool  # False when the head already had this exact tree (nothing was written)
    versions: int = Field(default=1, ge=0)  # head moves written (history imports replay several)


class ImportReport(NacraModel):
    """Result of a bulk import (:meth:`GitTaskStore.import_tree`, :meth:`GitTaskStore.import_git`)."""

    imported: list[ImportedTask] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)  # task name (or path) -> reason
    warnings: dict[str, list[str]] = Field(default_factory=dict)  # task name -> what was skipped


class MergePreview(NacraModel):
    """3-way preview (``git merge-tree``) of a workspace against the current head.

    The merge is of the workspace snapshot (``draft_commit``) and the head on ``base``, the commit
    the workspace was opened or last rebased at. ``conflicts`` are the files a rebase writes conflict
    markers into (labelled with ``draft_commit`` and ``head_commit``, the workspace's side first);
    ``unmerged`` are the other conflicting paths (binary files, symlinks, modify/delete and type
    conflicts), where a rebase keeps the workspace's version. Paths are relative to the task
    directory.
    """

    task: Name
    workspace: str
    base_commit: GitOid
    head_commit: GitOid
    draft_commit: GitOid
    base_version: GitOid
    head_version: GitOid
    workspace_version: GitOid
    clean: bool  # the workspace merges onto head without conflicts
    merged_version: GitOid | None = None  # task tree of the merge result when clean
    conflicts: list[str] = Field(default_factory=list)
    unmerged: list[UnmergedPath] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)
    changed_on_head: list[TaskSubtree] = Field(default_factory=list)  # base -> head
    changed_in_workspace: list[TaskSubtree] = Field(default_factory=list)  # base -> workspace
    head_paths: list[str] = Field(default_factory=list)
    workspace_paths: list[str] = Field(default_factory=list)
    truncated: bool = False
    hint: str = ""
