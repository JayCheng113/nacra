"""Attention order and size budgets of the :class:`~nacra.core.models.Brief`, shared by every surface.

The control plane trims the brief it builds to the caller's ``budget_tokens``, and the MCP layer
trims it again with its stricter characters-per-token estimate. Both call :func:`trim_brief`, so they
drop the same things in the same order, least important first:

1. other people's claimed work, then other people's work-item and task-edit leases,
2. hints beyond the first ones (the first is the ``events_wait`` cursor hint),
3. the checkpoint text beyond ``checkpoint_chars``,
4. the full ``actor`` objects of attention items (the summary then ends with the actor's label),
5. attention kinds with several items, each collapsed into one counted item (least important kind
   first), so no kind disappears before progress is trimmed,
6. other people's controller leases (who controls which campaign: agents coordinate by them, so
   they outlast the low-rank attention items collapsed before),
7. campaign progress (from the last campaign),
8. the caller's claimed work,
9. whole attention kinds (least important first),
10. the caller's own leases, last: an agent must always know what it holds.

Attention items are ordered most important kind first (:data:`ATTENTION_ORDER`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from nacra.core.models import AttentionItem, Brief, Principal

__all__ = ["ATTENTION_ORDER", "attention_rank", "order_attention", "trim_brief"]

ATTENTION_ORDER: tuple[str, ...] = (
    "paused",
    "store",
    "catalog",
    "failed",
    "error",
    "quarantine",
    "unplaceable",
    "held",
    "host",
    "cooldown",
    "approval",
    "decision",
    "workspace",
    "proposal",
    "stale",
    "work",
)
"""Attention kinds, most important first: ``brief`` lists its items in this order and trims from the end."""

_RANK = {kind: n for n, kind in enumerate(ATTENTION_ORDER)}
_SUMMARY_MAX = 500  # AttentionItem.summary max_length


def attention_rank(kind: str) -> int:
    """Position of ``kind`` in :data:`ATTENTION_ORDER` (kinds it does not name sort last)."""
    return _RANK.get(kind, len(ATTENTION_ORDER))


def order_attention(items: list[AttentionItem]) -> list[AttentionItem]:
    """``items`` most important kind first; items of one kind keep their order."""
    return sorted(items, key=lambda item: attention_rank(item.kind))


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _cut(text: str, room: int) -> str:
    return text if len(text) <= room else text[: max(0, room - 1)] + "…"


def _drop_tail(key: str, floor: int = 0) -> Callable[[dict[str, Any], int, int], int]:
    def step(data: dict[str, Any], size: int, limit: int) -> int:
        items: list[Any] = data[key]
        while len(items) > floor and size > limit:
            size -= _size(items.pop()) + 1
        return size

    return step


def _drop_tail_unless(key: str, keep: Callable[[Any], bool]) -> Callable[[dict[str, Any], int, int], int]:
    """Like :func:`_drop_tail`, but items ``keep`` accepts stay (for a later step)."""

    def step(data: dict[str, Any], size: int, limit: int) -> int:
        items: list[Any] = data[key]
        for at in range(len(items) - 1, -1, -1):
            if size <= limit:
                break
            if not keep(items[at]):
                size -= _size(items.pop(at)) + 1
        return size

    return step


def _controller_lease(lease: Any) -> bool:
    return isinstance(lease, dict) and lease.get("kind") == "controller"


def _progress(data: dict[str, Any], size: int, limit: int) -> int:
    progress: dict[str, Any] = data["progress"]
    while progress and size > limit:
        key = next(reversed(progress))
        size -= _size({key: progress.pop(key)})
    return size


def _actor_labels(data: dict[str, Any], size: int, limit: int) -> int:
    changed = False
    for item in data["attention"]:
        actor = item.get("actor")
        if not actor:
            continue
        suffix = f" (by {Principal.model_validate(actor).label})"
        item["summary"] = _cut(item["summary"], _SUMMARY_MAX - len(suffix)) + suffix
        item["actor"] = None
        changed = True
    return _size(data) if changed else size


def _collapse_kinds(data: dict[str, Any], size: int, limit: int) -> int:
    """Replace the items of each kind that has several by one counted item, least important kind
    first, until the brief fits."""
    items: list[dict[str, Any]] = data["attention"]
    kinds = sorted({item["kind"] for item in items}, key=attention_rank, reverse=True)
    for kind in kinds:
        if size <= limit:
            break
        same = [item for item in items if item["kind"] == kind]
        if len(same) < 2:
            continue
        summary = f"{len(same)} {kind} items (collapsed to fit the budget); first: {same[0]['summary']}"
        counted = {"kind": kind, "subject": kind, "summary": _cut(summary, _SUMMARY_MAX)}
        if same[0].get("untrusted"):  # the first item's summary, its quotes included
            counted["untrusted"] = True
        at = items.index(same[0])
        items[:] = [*items[:at], counted, *(item for item in items[at:] if item["kind"] != kind)]
        size = _size(data)
    return size


def _checkpoint(chars: int) -> Callable[[dict[str, Any], int, int], int]:
    def step(data: dict[str, Any], size: int, limit: int) -> int:
        note = data.get("last_checkpoint")
        if note and len(note["text"]) > chars:
            note["text"] = _cut(note["text"], chars)
            return _size(data)
        return size

    return step


def trim_brief(brief: Brief, max_chars: int, *, keep_hints: int = 1, checkpoint_chars: int = 500) -> Brief:
    """``brief`` unchanged if its compact JSON has at most ``max_chars`` characters; else a copy with
    ``truncated=True``, trimmed in the order of the module docstring until it fits (or only the
    envelope, the kept hints and the shortened checkpoint are left)."""
    data = brief.model_dump(mode="json")
    if _size(data) <= max_chars:
        return brief
    data["truncated"] = True
    data["attention"] = sorted(data["attention"], key=lambda item: attention_rank(item["kind"]))
    steps: tuple[Callable[[dict[str, Any], int, int], int], ...] = (
        _drop_tail("others_work"),
        _drop_tail_unless("others_leases", _controller_lease),
        _drop_tail("hints", floor=keep_hints),
        _checkpoint(checkpoint_chars),
        _actor_labels,
        _collapse_kinds,
        _drop_tail("others_leases"),  # the controller leases left
        _progress,
        _drop_tail("my_work"),
        _drop_tail("attention"),
        _drop_tail("my_leases"),
    )
    for _ in range(3):  # per-item sizes are estimates: measure again and repeat if needed
        size = _size(data)
        for step in steps:
            if size <= max_chars:
                break
            size = step(data, size, max_chars)
        if _size(data) <= max_chars:
            break
    return Brief.model_validate(data)
