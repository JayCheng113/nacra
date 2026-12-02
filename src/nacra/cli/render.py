"""Output helpers: ``--json`` prints the result models; otherwise short tables and summaries.

Everything a principal or a trial wrote (task labels, policy sources, reasons, notes, warnings,
error details) can reach a human's terminal, so every human-format line goes through :func:`echo`,
:func:`echo_table` (each cell through :func:`safe_text`) or :func:`echo_error`, which show control,
bidirectional and tag characters as visible escapes (``\\x1b``, ``\\u202e``; see
:mod:`nacra.core.text`). A one-line labelled field that holds such text (a reason, a decision's
text, an error's detail, a server warning: :func:`echo_warning`) escapes line feeds too
(:func:`safe_text` with ``multiline=False``), and
multi-line text (a checkpoint, an error message's lines after its first) is printed as an indented
block (:func:`echo_block`), so neither can start a line of its own. JSON
output goes through :func:`echo_json` / :func:`echo_json_text`, which write those characters as
``\\uXXXX`` escapes: the same JSON values, nothing a terminal acts on.
``policy show`` writes a policy's CEL through :func:`cel_safe_source` (CEL escapes, the same logic).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

import typer
from pydantic import BaseModel

from nacra.core.api import Mutation
from nacra.core.clock import human_ts
from nacra.core.errors import NacraError
from nacra.core.models import Principal
from nacra.core.text import (
    MULTILINE,
    escape_bounded,
    escape_unsafe,
    json_safe,
    unsafe_positions,
    unsafe_problem,
)

__all__ = [
    "BLOCK_PREFIX",
    "cel_safe_comment",
    "cel_safe_source",
    "detail_text",
    "echo",
    "echo_block",
    "echo_error",
    "echo_json",
    "echo_json_text",
    "echo_mutation_notes",
    "echo_table",
    "echo_warning",
    "jsonable",
    "label",
    "labels_text",
    "outcome_error_text",
    "safe_text",
    "ts",
]


def safe_text(value: Any, *, multiline: bool = True) -> str:
    """``str(value)`` with control, bidirectional and tag characters escaped (visible). With
    ``multiline=False`` line feeds and tabs are escaped too (``\\n``, ``\\t``), so a table cell or a
    one-line field cannot start a forged line."""
    return escape_unsafe(str(value), allow=MULTILINE if multiline else "")


OUTCOME_ERROR_SHOWN = 500
"""How many characters of an outcome's ``error`` ``trials get`` prints (``--json`` has it whole)."""


def outcome_error_text(error: str, limit: int = OUTCOME_ERROR_SHOWN) -> str:
    """An outcome's ``error`` (adapter text) for one line of human output: escaped as by
    :func:`safe_text` with ``multiline=False``, cut to ``limit`` characters without splitting an
    escape, an ellipsis ending a cut one (round 11, C15)."""
    shown = escape_bounded(error, limit)
    return shown if shown == escape_unsafe(error, allow="") else f"{shown}\u2026"


def echo(message: Any = "", *, err: bool = False, nl: bool = True) -> None:
    """``typer.echo`` of :func:`safe_text` of ``message``: the CLI prints human-format text only
    through this (or the table and error helpers built on it)."""
    typer.echo(safe_text(message), err=err, nl=nl)


BLOCK_PREFIX = "  | "
"""What :func:`echo_block` starts every line of another principal's multi-line text with."""


def echo_block(text: Any, *, err: bool = False, prefix: str = BLOCK_PREFIX) -> None:
    """Multi-line text a principal or a trial wrote (a checkpoint, a note), set apart from Nacra's
    own lines: each of its lines, escaped as by :func:`safe_text` (line feeds kept as line breaks),
    is printed after ``prefix``, so no line of it starts at column 0 and passes for a line Nacra
    prints itself (``hint:``, ``attention:``, a table row)."""
    for line in safe_text(text).split("\n"):
        echo(f"{prefix}{line}".rstrip(), err=err)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, list | tuple):
        return [jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    return obj


def echo_json_text(text: str) -> None:
    """JSON text (one document, or one line of ``events --json``) with unsafe characters written as
    ``\\uXXXX`` escapes."""
    typer.echo(json_safe(text))


def echo_json(obj: Any) -> None:
    echo_json_text(json.dumps(jsonable(obj), indent=2, ensure_ascii=False))


def ts(value: datetime | None) -> str:
    return human_ts(value) if value is not None else "-"


def label(principal: Principal | None) -> str:
    """``principal``'s label as a one-line field (:func:`safe_text`, ``multiline=False``), so a label
    stored with a line feed in it cannot start a line of the CLI's own output."""
    return safe_text(principal.label, multiline=False) if principal is not None else "-"


def labels_text(labels: Mapping[str, str], sep: str = ",") -> str:
    """``k=v`` pairs sorted by key, each value on one line (:func:`safe_text`, ``multiline=False``)."""
    return sep.join(f"{k}={safe_text(v, multiline=False)}" for k, v in sorted(labels.items()))


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, datetime):
        return ts(value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list | tuple):
        return ",".join(_cell(v) for v in value) or "-"
    return safe_text(value, multiline=False)


def echo_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    names = [safe_text(h, multiline=False) for h in headers]  # query columns come from the caller's SQL
    cells = [[_cell(v) for v in row] for row in rows]
    widths = [len(h) for h in names]
    for row in cells:
        widths = [max(w, len(c)) for w, c in zip(widths, row, strict=True)]
    typer.echo("  ".join(h.upper().ljust(w) for h, w in zip(names, widths, strict=True)).rstrip())
    for row in cells:
        typer.echo("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())


def echo_warning(warning: Any, *, err: bool = True, indent: str = "") -> None:
    """``warning: <text>`` of a server warning on one line (line feeds and tabs escaped,
    :func:`safe_text` with ``multiline=False``): a warning can quote what a principal or a trial
    wrote (a task file's path, a reason), which then cannot start a line of the CLI's own."""
    echo(f"{indent}warning: {safe_text(warning, multiline=False)}", err=err)


def echo_mutation_notes(result: Mutation[Any]) -> None:
    """Replay notice and server warnings (each one line, :func:`echo_warning`), on stderr so stdout
    stays the result."""
    if result.replayed:
        echo(f"note: replayed the stored result of op_id {result.op_id}", err=True)
    for warning in result.warnings:
        echo_warning(warning)


DETAIL_MAX_CHARS = 240
"""A list or object detail of an error whose JSON is longer than this is summarised in human output
(:func:`detail_text`); ``--json`` prints every detail whole."""
DETAIL_ITEMS = 5
"""How many items of a long list detail human output shows (then the count)."""
DETAIL_TEXT_MAX_CHARS = 500
"""A text detail of an error longer than this (a proposal's reason quoted in a verdict conflict, up
to 2000 characters) is cut in human output, with its length; the ``fix`` never is, and ``--json``
prints every detail whole."""


def _item(value: Any) -> str:
    if isinstance(value, str):
        return safe_text(value, multiline=False)
    return json_safe(json.dumps(value, ensure_ascii=False, default=str))


def _items(values: Sequence[Any], most: int = DETAIL_ITEMS) -> str:
    shown = ", ".join(_item(v) for v in values[:most])
    return shown + (f", ... ({len(values)} in all)" if len(values) > most else "")


def _preview_summary(preview: Mapping[str, Any]) -> str:
    """A workspace merge preview (``MergePreview``, whose lists the task store cuts at one limit,
    ``truncated`` then true) in one short line: clean or its conflicts, how many paths changed on
    each side (``N+`` for a list that was cut: one as long as the longest), and its hint."""
    lists = {
        key: list(preview.get(key) or [])
        for key in ("conflicts", "unmerged", "messages", "workspace_paths", "head_paths")
    }
    longest = max(len(v) for v in lists.values())

    def count(key: str) -> str:
        n = len(lists[key])
        return f"{n}+" if preview.get("truncated") and n == longest else str(n)

    if preview.get("clean"):
        parts = ["clean"]
    else:
        found = [f"{count('conflicts')} file(s) with conflict markers"]
        if lists["conflicts"]:
            found[0] += f" ({_items(lists['conflicts'], 3)})"
        if lists["unmerged"]:
            found.append(f"{count('unmerged')} unmerged path(s)")
        parts = ["conflicts: " + ", ".join(found)]
    parts.append(
        f"{count('workspace_paths')} path(s) changed in the workspace, {count('head_paths')} on the head"
    )
    if preview.get("hint"):
        parts.append(f"hint: {safe_text(preview['hint'], multiline=False)}")
    return "; ".join(parts) + "; --json shows the whole preview"


def detail_text(value: Any, *, whole_text: bool = False) -> str:
    """One error detail as one line of human output: a string escaped (line feeds too), anything
    else as JSON, unsafe characters as ``\\uXXXX``. A long list shows its first
    :data:`DETAIL_ITEMS` items and the count; a workspace merge preview its summary
    (:func:`_preview_summary`); another long object its keys with its scalar values and the size of
    its lists and objects; a text longer than :data:`DETAIL_TEXT_MAX_CHARS` its start and its
    length, unless ``whole_text`` (the ``fix``). Each long form ends with ``--json`` for all."""
    if isinstance(value, str):
        if whole_text or len(value) <= DETAIL_TEXT_MAX_CHARS:
            return safe_text(value, multiline=False)
        cut = safe_text(value[: DETAIL_TEXT_MAX_CHARS - 1], multiline=False)
        return f"{cut}… ({len(value)} characters; --json shows all)"
    whole = json_safe(json.dumps(value, ensure_ascii=False, default=str))
    if isinstance(value, Mapping) and "clean" in value and "workspace_paths" in value:
        return _preview_summary(value)
    if len(whole) <= DETAIL_MAX_CHARS:
        return whole
    if isinstance(value, list | tuple):
        return _items(list(value)) + "; --json shows all"
    if isinstance(value, Mapping):
        fields = []
        for key, item in value.items():
            if isinstance(item, list | tuple | Mapping):
                fields.append(f"{safe_text(key, multiline=False)}: [{len(item)}]")
            else:
                fields.append(f"{safe_text(key, multiline=False)}: {_item(item)[:60]}")
        return "{" + ", ".join(fields) + "}; --json shows all"
    return whole


def echo_error(err: NacraError, *, as_json: bool = False) -> None:
    """``error: <code>: <message>`` plus the details an operator acts on (rule, holder, ...), then
    the ``fix`` last, on stderr; with ``as_json`` the wire form ``{"error": {...}}`` on stdout
    instead. An error can quote text another principal wrote (a proposal's reason, a policy's fix),
    so each detail is one line (line feeds escaped, :func:`safe_text` with ``multiline=False``) and
    the message's further lines (a CEL parse error's snippet) are an indented block
    (:func:`echo_block`): neither starts a line of its own. A long list or object detail (a merge
    preview of 200 paths) is summarised and a long text detail (another principal's reason) cut
    (:func:`detail_text`), so the message and the fix, which is shown whole, stay in view."""
    if as_json:
        echo_json_text(json.dumps({"error": err.to_dict()}, indent=2, ensure_ascii=False, default=str))
        return
    first, _, rest = str(err.message).partition("\n")
    echo(f"error: {err.code}: {first}", err=True)
    if rest:
        echo_block(rest, err=True)
    details = [(k, v) for k, v in err.details.items() if k != "fix"]
    if "fix" in err.details:
        details.append(("fix", err.details["fix"]))
    for key, value in details:
        if value in (None, [], {}, ""):
            continue
        echo(f"  {key}: {detail_text(value, whole_text=key == 'fix')}", err=True)


# ============================================================================ CEL for policy show

_LITERALS = frozenset({"STRING_LIT", "MLSTRING_LIT", "BYTES_LIT"})
# cel-python's escape sequences (celpy.evaluation.CEL_ESCAPES_PAT) or one character, line feeds
# included: how cel-python reads the value of a cooked literal
_CEL_ESCAPE = re.compile(
    r"\\[abfnrtv\"'\\]|\\\d{3}|\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|.", re.S
)
_OPENING = re.compile(r"([bBrR]*)('''|\"\"\"|'|\")")


def _cel_char(ch: str) -> str:
    code = ord(ch)
    return f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def _cel_bytes(ch: str) -> str:
    return "".join(f"\\x{b:02x}" for b in ch.encode("utf-8", "surrogatepass"))


def _gap(text: str) -> tuple[str, int]:
    """Whitespace and comments between CEL tokens: CR and form feed (CEL whitespace) become spaces,
    other unsafe characters (only comments can hold them) the text of their CEL escape."""
    count = 0
    out: list[str] = []
    unsafe = set(unsafe_positions(text, MULTILINE))
    for i, ch in enumerate(text):
        if i in unsafe:
            count += 1
            out.append(" " if ch in "\r\x0c" else _cel_char(ch))
        else:
            out.append(ch)
    return "".join(out), count


def _literal(token: str) -> tuple[str, int]:
    """A string or bytes literal with the same value and no unsafe character (line feed and tab
    kept), and how many characters were rewritten. A cooked literal gets ``\\uXXXX`` escapes (bytes:
    the UTF-8 bytes as ``\\xHH``), and its lone backslashes, which cel-python reads as themselves,
    are written ``\\\\``; a raw literal, which holds no escapes, becomes the cooked literal of its
    value."""
    opening = _OPENING.match(token)
    if opening is None or unsafe_problem(token, allow=MULTILINE) is None:
        return token, 0
    prefix, quote = opening.groups()
    body = token[opening.end() : len(token) - len(quote)]
    raw, is_bytes = "r" in prefix.lower(), "b" in prefix.lower()
    count = 0
    out: list[str] = []
    marked = set(unsafe_positions(body, MULTILINE))
    if raw:  # the value is the body as written (raw bytes: each character's code point as a byte)
        for i, ch in enumerate(body):
            if ch in ("\\", quote[0]):
                out.append("\\" + ch)
                continue
            unsafe = i in marked
            count += unsafe
            if is_bytes and ord(ch) >= 0x80:
                out.append(f"\\x{ord(ch):02x}" if ord(ch) < 0x100 else _cel_char(ch))
            else:
                out.append(_cel_char(ch) if unsafe else ch)
        return ("b" if is_bytes else "") + quote + "".join(out) + quote, count
    for match in _CEL_ESCAPE.finditer(body):
        piece = match.group()
        if piece == "\\":
            out.append("\\\\")
        elif len(piece) == 1 and match.start() in marked:
            count += 1
            out.append(_cel_bytes(piece) if is_bytes else _cel_char(piece))
        else:
            out.append(piece)
    return prefix + quote + "".join(out) + quote, count


def cel_safe_source(source: str) -> tuple[str, int]:
    """``source`` with every control, bidirectional and tag character (line feed and tab kept)
    rewritten so that it is the same CEL: inside string and bytes literals as CEL escapes
    (``\\u001b``, ``\\u202e``), CR and form feed between tokens as spaces, and in comments as the
    text of the escape. Returns the text and how many characters were rewritten (0: ``source``
    itself). When anything was rewritten the text hashes differently from ``source``.

    A source this version cannot parse (so it never compiled here) gets the escapes everywhere."""
    if unsafe_problem(source, allow=MULTILINE) is None:
        return source, 0
    spans: list[tuple[int, int]] = []
    try:
        import lark

        from nacra.policy.cel import parse

        tree = parse(source)
        spans = sorted(
            {
                (token.start_pos, token.end_pos)
                for token in tree.scan_values(lambda v: isinstance(v, lark.Token) and v.type in _LITERALS)
                if token.start_pos is not None and token.end_pos is not None
            }
        )
    except Exception:  # it does not parse: escape everywhere (it cannot compile anyway)
        spans = []
    out: list[str] = []
    count = pos = 0
    for start, end in spans:
        if start < pos:  # tokens never overlap; skip rather than garble if one did
            continue
        gap, n = _gap(source[pos:start])
        literal, m = _literal(source[start:end])
        out += [gap, literal]
        count += n + m
        pos = end
    tail, n = _gap(source[pos:])
    out.append(tail)
    return "".join(out), count + n


def cel_safe_comment(text: str) -> tuple[str, int]:
    """A header comment value (a policy's description or fix) with unsafe characters written as the
    text of their CEL escape, and how many there were."""
    return _gap(text)
