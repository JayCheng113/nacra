"""Input parsing and output shaping done by the MCP layer itself.

The control plane enforces every rule; this module only makes the agent-facing surface safe and small:

* :func:`fit_brief` guarantees the ``brief`` result fits the caller's token budget,
* :func:`cap_rollout_chunk` guarantees ``rollout_read`` never returns more than the byte cap, and
  :func:`fit_rollout_chunk` shortens it further to fit ``limits.mcp_result_max_bytes``,
* :func:`event_page_view` marks the events whose data carries text written by a trial, a worker or a
  principal ``untrusted`` (every kind but :data:`TRUSTED_EVENT_KINDS`),
* :func:`fit_event_page`, :func:`fit_query`, :func:`fit_plan` and :func:`fit_items` keep results under
  ``limits.mcp_result_max_bytes`` (an event larger than ``limits.mcp_event_max_bytes`` keeps its small
  data fields and lists the others under ``data._omitted``),
* :func:`parse_campaign_spec` accepts a spec as an object or as YAML text, at most
  :data:`MAX_SPEC_CHARS` characters either way (an object measured as compact JSON, a text also once
  its YAML aliases are expanded, and nested at most :data:`~nacra.core.yaml_load.YAML_MAX_DEPTH`
  levels), and reports schema errors without echoing input values (naming the allowed keys where a
  key is unknown),
* :func:`require_read_only_sql` rejects anything but a ``SELECT`` / ``WITH`` statement early (the
  catalog enforces the same rule).
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import typing
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from nacra.core.api import (
    CAMPAIGN_SPEC_MAX_CHARS,
    CAMPAIGN_SPEC_SIZE_FIX,
    EventPage,
    Mutation,
    QueryResult,
    RolloutChunk,
    TaskDetail,
)
from nacra.core.briefs import trim_brief
from nacra.core.errors import InvalidRequest
from nacra.core.ids import OpIdInfo, check_op_id
from nacra.core.models import Brief, CampaignSpec, Event, Plan, Principal
from nacra.core.text import json_safe
from nacra.core.yaml_load import YamlTooDeep, load_yaml
from nacra.mcp.views import EVENTS_CUT_HINT, DecisionView, EventPageView, EventView, PlanView, TaskView

__all__ = [
    "CHARS_PER_TOKEN",
    "COMPACT_DROPPED",
    "MAX_SPEC_CHARS",
    "OMITTED_KEY",
    "PLAN_LIST_MAX",
    "QUERY_PAGE_HINT",
    "TRUSTED_EVENT_KINDS",
    "cap_rollout_chunk",
    "chunk_bytes",
    "estimate_tokens",
    "event_page_view",
    "event_view",
    "fit_brief",
    "fit_event_page",
    "fit_items",
    "fit_plan",
    "fit_query",
    "fit_rollout_chunk",
    "fit_task",
    "json_size",
    "parse_campaign_spec",
    "require_op_id",
    "require_read_only_sql",
    "rollout_room",
    "shorten_event",
]

OMITTED_KEY = "_omitted"
"""Key added to the ``data`` of a shortened event: ``{"keys": [...], "bytes": <size of the full data>}``,
``keys`` naming the fields left out or cut short."""

PLAN_LIST_MAX = 100
"""``campaign_apply`` lists at most this many planned trials in ``create`` (and ids in ``cancel``)."""

_EVENT_FIELD_MAX = 512  # data fields at most this large (compact JSON) survive shortening
_CELL_MAX = 2000  # string cells longer than this are cut when a single row would not fit

CHARS_PER_TOKEN = 3
"""Conservative characters-per-token estimate for compact JSON (real tokenizers average more)."""

MAX_SPEC_CHARS = CAMPAIGN_SPEC_MAX_CHARS
"""Largest campaign spec ``campaign_apply`` accepts: characters of YAML text, or of an object's JSON."""

_KEEP_HINTS = 1
_CHECKPOINT_CHARS = 280


def _json_len(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def json_size(value: Any) -> int:
    """Size in bytes of ``value`` as compact UTF-8 JSON (models are dumped in JSON mode first), with
    unsafe characters escaped as the tool result's text writes them (:func:`~nacra.core.text.json_safe`)."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", by_alias=True)
    return len(json_safe(json.dumps(value, ensure_ascii=False, separators=(",", ":"))).encode("utf-8"))


TRUSTED_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "system.started",
        "system.resumed",
        "campaign.decided",
        "controller.acquired",
        "controller.released",
        "controller.expired",
        "plan.approved",
        "trial.created",
        "trial.leased",
        "verdict.stale",
        "task.head_moved",
        "workspace.opened",
        "workspace.closed",
        "workspace.expired",
        "policy.deleted",
        "host.offline",
        "host.online",
        "host.draining",
        "host.resumed",
        "host.forgotten",
        "token.revoked",
        "catalog.rebuilt",
    }
)
"""Event kinds whose data the control plane writes from ids, numbers, enums, times, names and
principal labels only. ``events_wait`` marks every other kind ``untrusted`` (a kind added later too):
their data carries text that a trial, a worker or a principal wrote, such as a committed outcome's
error, metrics and extra keys, phase messages, cancel, retry and failure reasons, notes, decisions,
work items, verdict reasons and evidence, commit messages, campaign specs, policy descriptions and
labels."""


def event_view(event: Event, *, compact: bool = False) -> EventView:
    """``event`` as ``events_wait`` returns it, ``untrusted`` unless its kind is trusted. ``compact``
    gives the principal as its label and leaves out the hash chain (about 200 bytes an event)."""
    fields: dict[str, Any] = {**dict(event), "untrusted": event.kind not in TRUSTED_EVENT_KINDS}
    if compact:
        fields.update(principal=event.principal.label, prev_hash=None, hash=None)
    return EventView.model_validate(fields)


def event_page_view(page: EventPage, *, compact: bool = False) -> EventPageView:
    """``page`` with each event as an :class:`~nacra.mcp.views.EventView` (see :func:`event_view`)."""
    return EventPageView(
        events=[event_view(e, compact=compact) for e in page.events],
        next_seq=page.next_seq,
        timed_out=page.timed_out,
    )


_SUMMARY_FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("trial.committed", "outcome"): ("status", "passed", "reward"),
    ("trial.committed", "record"): ("verdict", "reward"),
}
"""Data fields a shortened event cuts short instead of leaving out: (kind, key) -> the fields kept.
Their summaries get room before any other field, so a shortened event always keeps them."""

COMPACT_DROPPED: dict[str, tuple[str, ...]] = {
    "trial.committed": ("bundle", "bundle_digest"),
}
"""Data fields a compact event (``events_wait(compact=true)``) always leaves out, named under
``data._omitted``: kind -> keys. A committed trial's bundle (``bundle_digest`` repeats
``bundle.digest``) would otherwise take most of the compact budget; ``results_query`` over ``files``
lists the bundle's members."""


_E = typing.TypeVar("_E", Event, EventView)
_P = typing.TypeVar("_P", EventPage, EventPageView)


def shorten_event(event: _E, max_bytes: int, *, compact: bool = False) -> _E:
    """``event`` unchanged if it fits ``max_bytes``; else a copy whose ``data`` keeps the small fields
    in their order and names the others under ``data._omitted`` (with the size of the full data). A
    field of :data:`_SUMMARY_FIELDS` (a committed trial's ``outcome`` and verdict ``record``) is cut
    short to its summary fields instead of left out, and those summaries are given room first, so the
    other fields cannot crowd them out; ``_omitted.keys`` names it too. ``compact`` also leaves out
    the fields of :data:`COMPACT_DROPPED`, whatever the size."""
    data = event.data
    dropped = set(COMPACT_DROPPED.get(event.kind, ())) & set(data) if compact else set()
    if not dropped and json_size(event) <= max_bytes:
        return event
    envelope = json_size(event.model_copy(update={"data": {}}))
    budget = max(0, max_bytes - envelope - 200)  # room for the _omitted note
    summaries: dict[str, dict[str, Any]] = {}
    used = 2
    for key, value in data.items():  # the summaries first: room for them is held back
        fields = _SUMMARY_FIELDS.get((event.kind, key))
        if fields and isinstance(value, dict) and key not in dropped:
            summary = {f: value[f] for f in fields if f in value}
            size = json_size({key: summary})
            if used + size <= budget:
                summaries[key] = summary
                used += size
    kept: dict[str, Any] = {}
    omitted: list[str] = []
    for key, value in data.items():
        if key in dropped:
            omitted.append(key)
            continue
        size = json_size({key: value})
        if key in summaries:  # the whole field where it fits in place of its summary
            held = json_size({key: summaries[key]})
            if size <= _EVENT_FIELD_MAX and used - held + size <= budget:
                kept[key] = value
                used += size - held
            else:
                kept[key] = summaries[key]
                omitted.append(key)
            continue
        if size <= _EVENT_FIELD_MAX and used + size <= budget:
            kept[key] = value
            used += size
            continue
        omitted.append(key)
    note_keys = omitted if json_size(omitted) <= 1000 else [*omitted[:20], "..."]
    kept[OMITTED_KEY] = {"keys": note_keys, "bytes": json_size(data)}
    return event.model_copy(update={"data": kept})


def fit_event_page(page: _P, max_bytes: int, event_max_bytes: int, *, compact: bool = False) -> _P:
    """Shorten oversized events (``compact``: see :func:`shorten_event`) and end the page before
    ``max_bytes``; ``next_seq`` then points at the last event returned, so a loop on ``next_seq``
    reaches every event. An :class:`~nacra.mcp.views.EventPageView` that ends early says so
    (``truncated=true`` and a ``hint``), so a short page is not taken for "caught up"."""
    events: list[Any] = []
    view = isinstance(page, EventPageView)
    room = {"events": [], "truncated": True, "hint": EVENTS_CUT_HINT} if view else {"events": []}
    used = json_size(page.model_copy(update=room))
    for event in page.events:
        event = shorten_event(event, event_max_bytes, compact=compact)
        size = json_size(event) + 1
        if events and used + size > max_bytes:
            break
        events.append(event)
        used += size
    if len(events) == len(page.events) and all(a is b for a, b in zip(events, page.events, strict=True)):
        return page
    update: dict[str, Any] = {"events": events}
    if len(events) < len(page.events):
        update.update(next_seq=events[-1].seq, timed_out=False)
        if view:
            update.update(truncated=True, hint=EVENTS_CUT_HINT)
    return page.model_copy(update=update)


def _cut_cells(row: list[Any]) -> list[Any]:
    return [
        v[:_CELL_MAX] + f"\u2026[{len(v) - _CELL_MAX} more characters]"
        if isinstance(v, str) and len(v) > _CELL_MAX
        else v
        for v in row
    ]


QUERY_PAGE_HINT = (
    "rows were cut at {kept} (the row cap or the MCP result cap): page with ORDER BY <a unique key> "
    "LIMIT <n> OFFSET <rows already read>, narrow the WHERE, or select fewer or shorter columns"
)


def fit_query(result: QueryResult, max_bytes: int) -> QueryResult:
    """Keep the leading rows that fit ``max_bytes`` (``truncated=true`` when rows were cut). A first
    row that alone is too large is kept with its long text cells shortened. A truncated result
    carries a ``hint`` saying how to read the rest."""
    if result.truncated and result.hint is None:
        result = result.model_copy(update={"hint": QUERY_PAGE_HINT.format(kept=len(result.rows))})
    used = json_size(result.model_copy(update={"rows": [], "hint": QUERY_PAGE_HINT}))
    rows: list[list[Any]] = []
    cut = False
    for row in result.rows:
        size = json_size(row) + 1
        if used + size > max_bytes:
            cut = True
            if not rows:
                short_row = _cut_cells(row)
                if used + json_size(short_row) + 1 <= max_bytes:
                    rows.append(short_row)
            break
        rows.append(row)
        used += size
    if not cut:
        return result
    hint = QUERY_PAGE_HINT.format(kept=len(rows))
    return result.model_copy(update={"rows": rows, "truncated": True, "hint": hint})


def fit_items(items: list[Any], max_bytes: int) -> tuple[list[Any], bool]:
    """The leading ``items`` whose compact JSON fits ``max_bytes``, and whether any were left out."""
    kept: list[Any] = []
    used = 2
    for item in items:
        size = json_size(item) + 1
        if used + size > max_bytes:
            return kept, True
        kept.append(item)
        used += size
    return kept, False


def fit_plan(mutation: Mutation[Plan], max_bytes: int, list_max: int = PLAN_LIST_MAX) -> Mutation[PlanView]:
    """``campaign_apply``'s result as a :class:`~nacra.mcp.views.PlanView`: complete totals and per-arm
    counts, with ``create``/``cancel`` listing at most ``list_max`` entries (and fitting ``max_bytes``)."""
    plan = mutation.result
    by_arm: dict[str, int] = {}
    for trial in plan.create:
        by_arm[trial.arm] = by_arm.get(trial.arm, 0) + 1
    budget = max(1024, max_bytes // 2)
    create, cut_create = fit_items(plan.create[:list_max], budget)
    cancel, cut_cancel = fit_items(plan.cancel[:list_max], budget // 4)
    truncated = cut_create or cut_cancel or len(plan.create) > list_max or len(plan.cancel) > list_max
    view = PlanView.model_validate(
        {
            **plan.model_dump(mode="python"),
            "create": create,
            "cancel": cancel,
            "create_total": len(plan.create),
            "cancel_total": len(plan.cancel),
            "create_by_arm": by_arm,
            "lists_truncated": truncated,
        }
    )
    return Mutation[PlanView](
        op_id=mutation.op_id,
        replayed=mutation.replayed,
        seq=mutation.seq,
        warnings=mutation.warnings,
        result=view,
    )


def fit_task(detail: TaskDetail, max_bytes: int, caller: Principal | None = None) -> TaskView:
    """``task_get``'s result as a :class:`~nacra.mcp.views.TaskView` under ``max_bytes``: the complete
    ``stale`` list first, then the decisions, then as much evidence as fits (oldest first). A decision
    another principal than ``caller`` proposed is marked ``untrusted``."""
    total = detail.evidence_total if detail.evidence_total is not None else len(detail.evidence)
    marked = [DecisionView.of(d, caller) for d in detail.decisions]
    view = TaskView.model_validate(
        {
            **detail.model_dump(mode="python", exclude={"decisions"}),
            "decisions": marked,
            "evidence_total": total,
            "stale_total": len(detail.stale),
        }
    )
    if json_size(view) <= max_bytes:
        return view
    hint = (
        "cut to fit the MCP result cap: results_query over the trials view (columns task, verdict, "
        "dep_key, kind) and trial_list(verdict=STALE) list every trial; task_get(kind=..., "
        "stale_only=true) returns less evidence"
    )
    empty = view.model_copy(update={"evidence": [], "stale": [], "decisions": [], "hint": hint})
    room = max_bytes - json_size(empty) - 64  # the flags set below
    stale, stale_cut = fit_items(detail.stale, room)
    room -= json_size(stale)
    decisions, decisions_cut = fit_items(marked, room)
    room -= json_size(decisions)
    evidence, evidence_cut = fit_items(detail.evidence, room)
    return empty.model_copy(
        update={
            "stale": stale,
            "decisions": decisions,
            "evidence": evidence,
            "truncated": detail.truncated or evidence_cut,
            "stale_truncated": stale_cut,
            "decisions_truncated": decisions_cut,
        }
    )


def estimate_tokens(value: Any) -> int:
    """Estimated token count of ``value`` serialized as compact JSON."""
    return math.ceil(_json_len(value) / CHARS_PER_TOKEN)


def fit_brief(brief: Brief, budget_tokens: int) -> Brief:
    """Return ``brief`` unchanged if it fits ``budget_tokens``, else a copy trimmed like the control
    plane trims it (:func:`nacra.core.briefs.trim_brief`: other people's work and non-controller
    leases, hints, the checkpoint text, actor objects, attention kinds collapsed into counted items,
    other people's controller leases, then progress, and the caller's own leases last), with
    ``truncated=True`` and a hint saying how to see more."""
    budget = budget_tokens * CHARS_PER_TOKEN
    if _json_len(brief.model_dump(mode="json")) <= budget:
        return brief
    note = (
        f"brief trimmed to fit budget_tokens={budget_tokens}; call brief with a larger budget_tokens "
        "or a narrower scope to see everything"
    )
    reserve = _json_len(note) + 32  # the note and "truncated": true are added at the end
    trimmed = trim_brief(
        brief, max(0, budget - reserve), keep_hints=_KEEP_HINTS, checkpoint_chars=_CHECKPOINT_CHARS
    )
    return trimmed.model_copy(update={"hints": [*trimmed.hints, note], "truncated": True})


def chunk_bytes(chunk: RolloutChunk) -> bytes:
    """The member bytes a chunk carries."""
    if chunk.encoding == "base64":
        try:
            return base64.b64decode(chunk.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidRequest("rollout chunk is not valid base64") from exc
    return chunk.data.encode("utf-8")


def cap_rollout_chunk(chunk: RolloutChunk, max_bytes: int) -> RolloutChunk:
    """Never return more than ``max_bytes`` of member data, whatever the server sent; ``next_offset``
    is always set (offset + member bytes in ``data``)."""
    raw = chunk_bytes(chunk)
    if len(raw) <= max_bytes:
        if chunk.next_offset is None:
            return chunk.model_copy(update={"next_offset": chunk.offset + len(raw)})
        return chunk
    encoding = chunk.encoding
    if encoding == "utf-8":
        data = raw[:max_bytes].decode("utf-8", errors="ignore")  # never split a character
        if not data and max_bytes > 0:
            # max_bytes is smaller than the first character: its raw bytes as base64, so the
            # chunk still advances (as store.reader.rollout_chunk does; round 8, C13 follow-up)
            encoding = "base64"
    if encoding == "base64":
        data = base64.b64encode(raw[:max_bytes]).decode("ascii")
    kept = len(base64.b64decode(data)) if encoding == "base64" else len(data.encode("utf-8"))
    return chunk.model_copy(
        update={"data": data, "encoding": encoding, "eof": False, "next_offset": chunk.offset + kept}
    )


_ROLLOUT_ENVELOPE = 2048  # bytes of a rollout_read result besides its data (ids, path, numbers)


def rollout_room(max_bytes: int) -> int:
    """Member bytes one ``rollout_read`` result can carry under ``max_bytes``, as base64 (4 bytes per
    3) and with room for the rest of the result."""
    return max(1, (max_bytes - _ROLLOUT_ENVELOPE) * 3 // 4)


def fit_rollout_chunk(chunk: RolloutChunk, max_bytes: int) -> RolloutChunk:
    """``chunk`` unchanged if its compact JSON fits ``max_bytes``; else the leading part of its data
    that fits (text that JSON escapes grows, e.g. control characters), with ``eof=false`` and
    ``next_offset`` where it stops, so a reader continues from there."""
    size = json_size(chunk)
    if size <= max_bytes:
        return chunk
    keep = len(chunk_bytes(chunk))
    overhead = json_size(chunk.model_copy(update={"data": ""}))
    room = max_bytes - overhead - 64
    if room <= 0:
        return chunk  # nothing fits: the result cap error says so
    fitted = chunk
    for _ in range(32):
        keep = max(1, min(keep - 1, keep * room // max(1, size - overhead)))
        fitted = cap_rollout_chunk(chunk, keep)
        size = json_size(fitted)
        if size <= max_bytes or keep == 1:
            break
    return fitted


def _expanded_chars(value: Any, limit: int) -> int:
    """About how many characters ``value`` takes with every shared reference (a YAML alias) written
    out where it is used: a string its length plus one, any other scalar two, a list or mapping two
    plus its items and keys. A YAML text without aliases never counts more than its own length.

    Every item is charged one character when it is pushed (no item counts less) and the rest when it
    is popped, and a list or mapping pushes its items only while the total, their charge included,
    stays within ``limit``. So the stack never holds more than ``limit`` items and counting stops
    after at most ``limit`` steps, whatever the value: one whose aliases repeat it a billion times,
    or an anchor that contains itself many times over (``&n [*n, *n, ...]``)."""
    total = 1  # the value itself, pushed
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict | list | tuple):
            total += 1 + (2 * len(item) if isinstance(item, dict) else len(item))
            if total > limit:  # before pushing: its items never reach the stack
                return total
            if isinstance(item, dict):
                stack.extend(item.keys())
                stack.extend(item.values())
            else:
                stack.extend(item)
        else:
            total += len(item) if isinstance(item, str) else 1
            if total > limit:
                return total
    return total


def _where(exc: yaml.YAMLError) -> str:
    mark = getattr(exc, "problem_mark", None)
    return f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""


def parse_campaign_spec(spec: dict[str, Any] | str) -> CampaignSpec:
    """A :class:`CampaignSpec` from an object or YAML/JSON text. Raises ``InvalidRequest`` listing the
    location and message of each schema error (never the offending values). Text is bounded twice,
    before parsing (its length) and after (what its YAML aliases expand to, see
    :func:`_expanded_chars`), so the schema validation never sees more than :data:`MAX_SPEC_CHARS`
    characters' worth of spec; while it is parsed, its nesting is bounded too
    (:func:`~nacra.core.yaml_load.load_yaml`: PyYAML recurses once per level)."""
    if isinstance(spec, str):
        if len(spec) > MAX_SPEC_CHARS:
            raise InvalidRequest(
                f"campaign spec text is longer than {MAX_SPEC_CHARS} characters",
                max_chars=MAX_SPEC_CHARS,
                fix=CAMPAIGN_SPEC_SIZE_FIX,
            )
        try:
            loaded = load_yaml(spec)  # nesting bounded: PyYAML recurses once per level
        except YamlTooDeep as exc:
            raise InvalidRequest(
                f"campaign spec nests deeper than {exc.max_depth} levels" + _where(exc),
                max_depth=exc.max_depth,
                fix="flatten the spec: params hold scalars only, and no other part of a campaign spec "
                "nests more than a few levels",
            ) from None
        except yaml.YAMLError as exc:
            raise InvalidRequest(
                f"campaign spec is not valid YAML{_where(exc)}",
                fix="correct the YAML there (indentation, quoting) (MCP: or pass the spec as an object)",
            ) from None
        if _expanded_chars(loaded, MAX_SPEC_CHARS) > MAX_SPEC_CHARS:
            raise InvalidRequest(
                f"campaign spec text expands to more than {MAX_SPEC_CHARS} characters once its YAML "
                "aliases are written out (an alias repeats everything its anchor holds)",
                max_chars=MAX_SPEC_CHARS,
                fix="use fewer aliases, or write the shared part out once where it is needed; "
                + CAMPAIGN_SPEC_SIZE_FIX,
            )
    else:
        loaded = spec
        size = _json_len(spec)
        if size > MAX_SPEC_CHARS:
            raise InvalidRequest(
                f"campaign spec object is {size} characters of JSON, more than {MAX_SPEC_CHARS}",
                size=size,
                max_chars=MAX_SPEC_CHARS,
                fix=CAMPAIGN_SPEC_SIZE_FIX,
            )
    if not isinstance(loaded, dict):
        raise InvalidRequest(
            "campaign spec must be a mapping (campaign.yaml content or an object)",
            fix="pass a mapping with at least name, tasks and arms (see the campaign_apply description)",
        )
    try:
        return CampaignSpec.model_validate(loaded)
    except ValidationError as exc:
        errors = []
        for err in exc.errors(include_url=False, include_input=False, include_context=False):
            item: dict[str, Any] = {
                "loc": ".".join(str(p) for p in err["loc"]),
                "msg": err["msg"],
                "type": err["type"],
            }
            allowed = _allowed_keys(err["loc"], err["type"])
            if allowed:
                item["allowed_keys"] = allowed
            errors.append(item)
        listed = (
            " (allowed_keys lists the keys accepted there)"
            if any("allowed_keys" in e for e in errors)
            else ""
        )
        raise InvalidRequest(
            f"campaign spec is invalid ({len(errors)} error{'s' if len(errors) != 1 else ''})",
            errors=errors,
            fix=f"correct the fields at each errors[].loc{listed}",
        ) from None


def _model_of(annotation: Any) -> type[BaseModel] | None:
    """The pydantic model inside ``annotation`` (``X``, ``X | None``, ``list[X]``), if any."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in typing.get_args(annotation):
        found = _model_of(arg)
        if found is not None:
            return found
    return None


def _allowed_keys(loc: tuple[Any, ...], kind: str) -> list[str]:
    """For a campaign spec error at ``loc``: the keys allowed there (an unknown key), or the keys of
    the object expected there (a missing or wrongly shaped object)."""
    if kind not in ("extra_forbidden", "model_type", "model_attributes_type", "dict_type", "missing"):
        return []
    model: type[BaseModel] | None = CampaignSpec
    path = list(loc[:-1]) if kind == "extra_forbidden" else list(loc)
    for part in path:
        if model is None:
            return []
        if isinstance(part, int):
            continue
        field = model.model_fields.get(str(part))
        if field is None:
            return []
        model = _model_of(field.annotation)
    return sorted(model.model_fields) if model is not None else []


_SQL_COMMENT = re.compile(r"\s*(?:--[^\n]*(?:\n|$)|/\*.*?\*/)", re.DOTALL)
_SQL_FIRST_WORD = re.compile(r"[\s(]*([A-Za-z]+)")


_SQL_FIRST_WORDS = ("SELECT", "WITH", "DESCRIBE")


def require_read_only_sql(sql: str) -> None:
    """Reject statements that do not start with ``SELECT``, ``WITH`` or ``DESCRIBE`` (comments
    skipped; ``DESCRIBE <view>`` lists a view's columns). The catalog checks again that the text is
    exactly one statement that only reads (DuckDB runs ``DESCRIBE`` as a ``SELECT``)."""
    pos = 0
    while m := _SQL_COMMENT.match(sql, pos):
        if m.end() == pos:
            break
        pos = m.end()
    first = _SQL_FIRST_WORD.match(sql, pos)
    if first is None or first.group(1).upper() not in _SQL_FIRST_WORDS:
        raise InvalidRequest(
            "results_query accepts a single read-only SELECT, WITH or DESCRIBE <view> statement",
            fix="rewrite the query as one SELECT/WITH over the views trials, attempts, grades, verdicts "
            "and files (DESCRIBE <view> lists a view's columns)",
        )


def require_op_id(op_id: str) -> OpIdInfo:
    """Validate an op_id before sending it (the control plane checks it again)."""
    return check_op_id(op_id)
