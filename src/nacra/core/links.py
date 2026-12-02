"""Resolving relative symlinks inside a tree the way the operating system would.

A symlink whose own target looks harmless can still leave the tree when an earlier component of that
target is itself a symlink: with ``a/b/c/l -> ../../..``, the link ``y -> a/b/c/l/../../..`` climbs
from the root's level, not from ``a/b/c``. Checking each target lexically misses that, so the task
store and the worker's staging resolve targets through the tree's whole link graph instead.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

__all__ = ["MAX_LINK_HOPS", "resolve_in_tree"]

MAX_LINK_HOPS = 40  # the usual kernel limit for nested symlinks


def resolve_in_tree(path: str, links: Mapping[str, str], *, max_hops: int = MAX_LINK_HOPS) -> str | None:
    """Resolve the relative POSIX ``path`` inside a tree whose symlinks are ``links``
    (``{relative link path: target}``), following links component by component.

    Returns the resolved path relative to the root (``""`` for the root itself), or ``None`` when a
    step leaves the root, a target is absolute or empty, or more than ``max_hops`` links are
    followed (a loop). Components that are not links are taken as directories, so the result is
    conservative: anything the kernel could resolve to outside the root is ``None``.
    """
    pending: deque[str] = deque(path.split("/"))
    resolved: list[str] = []
    hops = 0
    while pending:
        part = pending.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not resolved:
                return None
            resolved.pop()
            continue
        candidate = "/".join([*resolved, part])
        target = links.get(candidate)
        if target is None:
            resolved.append(part)
            continue
        hops += 1
        if hops > max_hops or not target or target.startswith("/") or "\0" in target:
            return None
        pending.extendleft(reversed(target.split("/")))
    return "/".join(resolved)
