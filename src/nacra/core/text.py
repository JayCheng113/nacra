"""Text a terminal must not interpret: control, bidirectional and tag characters.

Principals and trials write free text that the CLI prints (task labels, policy sources, reasons,
notes, warnings, adapter output). A raw ESC can move the cursor, erase lines, set the window title or
write the clipboard (OSC 52); bidirectional controls (U+202E, U+2066-U+2069) reorder what a reviewer
reads; tag characters (U+E0000-U+E007F) spell ASCII text no one sees. :func:`escape_unsafe` makes
such characters visible (``\\x1b``, ``\\u202e``) for display, and :func:`json_safe` turns them into
``\\uXXXX`` escapes inside JSON text, which leaves every JSON value the same.

A character is *unsafe* when it is a control character (Unicode category ``Cc``: C0 controls, DEL,
C1 controls), a line or paragraph separator (``Zl``/``Zp``), a lone surrogate (``Cs``), one of
Unicode's bidirectional controls (:data:`BIDI_CONTROLS`: U+061C, U+200E, U+200F, U+202A-U+202E,
U+2066-U+2069), or a tag character outside an emoji flag tag sequence (:func:`flag_tags`: the flags
of England, Scotland and Wales are U+1F3F4, a subdivision id in tag letters, then U+E007F). Other
format characters are text: the zero-width joiner and non-joiner (Persian, Indic scripts, emoji ZWJ
sequences), the soft hyphen, the zero-width space of scripts written without spaces. Line feed and
tab are allowed where text may span lines (``allow``). An unassigned code point or a noncharacter
(category ``Cn``: U+2065, U+FDD0) is not refused (a newer Unicode version may assign it, a new
emoji say), but :func:`escape_unsafe` shows it escaped too, since a terminal draws nothing for it.

:func:`unsafe_problem` and :func:`refuse_unsafe` are the input-side check. By default (an owner
decision that is easy to change: drop the :func:`refuse_unsafe` calls) new policy sources
(``policy_put`` and ``policies/*.cel``) and new task label values (``task.toml`` ``[metadata]`` at
import and commit, and labels set through ``task_import``) refuse these characters; a policy can
write them as CEL escapes inside a string literal (``\\u001b``, ``\\u202e``). Output escapes them
always, so a value stored before the check is still shown escaped.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence

from nacra.core.errors import InvalidRequest

__all__ = [
    "BIDI_CONTROLS",
    "CEL_SOURCE_FIX",
    "INVISIBLE_CATEGORIES",
    "LABEL_VALUE_FIX",
    "MULTILINE",
    "UNSAFE_CATEGORIES",
    "escape_bounded_note",
    "escape_char",
    "escape_unsafe",
    "flag_tags",
    "has_visible",
    "is_unsafe",
    "json_safe",
    "quote_untrusted",
    "refuse_unsafe",
    "strip_invisible_edges",
    "unsafe_positions",
    "unsafe_problem",
    "with_article",
]

UNSAFE_CATEGORIES = frozenset({"Cc", "Zl", "Zp", "Cs"})
"""Unicode categories a terminal may act on (controls, line and paragraph separators) or that are
not text (a lone surrogate)."""

BIDI_CONTROLS = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
"""Unicode's bidirectional controls (the ``Bidi_Control`` property): the marks, embeddings,
overrides and isolates that reorder how text is shown."""

MULTILINE = "\n\t"
"""The characters :func:`escape_unsafe` keeps by default (text that may span lines)."""

# a candidate is anything but printable ASCII (line feed and tab too, unless allowed); most text
# has few, so the category lookup runs only for what may be unsafe
_CANDIDATES = re.compile(r"[^\t\n\x20-\x7e]")
_CANDIDATES_ONE_LINE = re.compile(r"[^\x20-\x7e]")
_SHORT = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}
_TAG_FIRST, _TAG_LAST = "\U000e0000", "\U000e007f"  # the last is the cancel tag
# an emoji flag tag sequence (UTS #51): the black flag, a CLDR subdivision id (a region of two
# letters or three digits and one to four letters or digits, lower case) in tag characters, then
# the cancel tag
_FLAG_TAGS = re.compile("\U0001f3f4[\U000e0030-\U000e0039\U000e0061-\U000e007a]{3,7}\U000e007f")


def is_unsafe(ch: str, allow: str = "") -> bool:
    """Whether the character ``ch`` is unsafe to print (see the module docstring), unless in
    ``allow``. A tag character is unsafe on its own; :func:`unsafe_positions` keeps those of an emoji
    flag tag sequence."""
    if ch in allow:
        return False
    return (
        ch in BIDI_CONTROLS or _TAG_FIRST <= ch <= _TAG_LAST or unicodedata.category(ch) in UNSAFE_CATEGORIES
    )


def flag_tags(text: str) -> frozenset[int]:
    """The positions in ``text`` of the tag characters that belong to an emoji flag tag sequence
    (U+1F3F4, a subdivision id in tag characters, U+E007F): they draw one flag, so they are text."""
    if _TAG_LAST not in text:
        return frozenset()
    return frozenset(i for m in _FLAG_TAGS.finditer(text) for i in range(m.start() + 1, m.end()))


def unsafe_positions(text: str, allow: str = "") -> list[int]:
    """The positions of the unsafe characters of ``text`` outside ``allow``, in order (the tag
    characters of an emoji flag tag sequence are not unsafe)."""
    keep = flag_tags(text)
    return [
        i
        for i, ch in enumerate(text)
        if not ("\x20" <= ch <= "\x7e") and i not in keep and is_unsafe(ch, allow)
    ]


INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Cn", "Zs", "Zl", "Zp", "Mn", "Me"})
"""Unicode categories :func:`has_visible` does not count as visible on their own: controls, format
characters (the zero-width space, joiners, bidi controls, tag characters), lone surrogates,
unassigned code points and noncharacters (U+2065, U+FDD0: nothing to draw), spaces and separators,
and combining marks (they draw only on a base character)."""

_BLANK_LETTERS = frozenset("\u115f\u1160\u3164\uffa0\u2800")
"""Characters of a letter or symbol category that draw nothing: the Hangul fillers and the blank
braille pattern."""


def has_visible(text: str) -> bool:
    """Whether ``text`` has a character a reader can see: one that is not whitespace, not of
    :data:`INVISIBLE_CATEGORIES` and not a blank letter (a Hangul filler, the blank braille pattern).
    A reason made only of zero-width or format characters (``\u200b\u200b``) is blank by this rule,
    as one of spaces is."""
    return any(
        not ch.isspace() and ch not in _BLANK_LETTERS and unicodedata.category(ch) not in INVISIBLE_CATEGORIES
        for ch in text
    )


_EDGE_CATEGORIES = frozenset({"Cf", "Cn"})


def strip_invisible_edges(text: str) -> str:
    """``text`` without leading and trailing whitespace, format characters (``Cf``: a zero-width
    space, a bidi mark, a BOM) and unassigned code points or noncharacters (``Cn``): the rule a
    reason is normalised by, so ``"quota\u200b"`` is ``quota``. The tag characters that end an
    emoji flag tag sequence (:func:`flag_tags`) are kept: they are part of the flag."""
    keep = flag_tags(text)

    def edge(i: int) -> bool:
        ch = text[i]
        return i not in keep and (ch.isspace() or unicodedata.category(ch) in _EDGE_CATEGORIES)

    start, end = 0, len(text)
    while start < end and edge(start):
        start += 1
    while end > start and edge(end - 1):
        end -= 1
    return text[start:end]


def quote_untrusted(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters (an ellipsis ends a cut one) as a JSON string literal,
    for a system message that quotes what a trial or another principal wrote: the quotes keep it
    apart from the system's own words, and characters that are not printable (control, bidi and
    other format characters, line and paragraph separators) are escaped. ``brief`` attention items,
    placement reasons and verdict conflicts all quote this way."""
    cut = text if len(text) <= limit else text[: max(0, limit - 1)] + "\u2026"
    literal = json.dumps(cut, ensure_ascii=False)
    return "".join(c if c.isprintable() else json.dumps(c)[1:-1] for c in literal)


def with_article(word: str) -> str:
    """``word`` after the indefinite article its first letter takes: ``an auditor``, ``an INFRA``,
    ``an approval``, ``a viewer``, ``a GENUINE_PASS``. A vowel letter takes ``an``: the words it is
    used for (role, hook and verdict names) have no silent or spelled-out first letter."""
    return f"{'an' if word[:1].lower() in 'aeiou' else 'a'} {word}"


def escape_char(ch: str) -> str:
    """The visible form of ``ch``: ``\\n``, ``\\t``, ``\\r``, ``\\xHH`` below U+0100, ``\\uHHHH`` in
    the Basic Multilingual Plane, else ``\\UHHHHHHHH``."""
    if ch in _SHORT:
        return _SHORT[ch]
    code = ord(ch)
    if code < 0x100:
        return f"\\x{code:02x}"
    if code < 0x10000:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def escape_unsafe(text: str, *, allow: str = MULTILINE) -> str:
    """``text`` with every unsafe character (except those in ``allow``) and every unassigned code
    point or noncharacter (``Cn``, which a terminal draws as nothing) as its :func:`escape_char`
    form. Pass ``allow=""`` for one-line fields (table cells), so a line feed cannot forge a row."""

    keep = flag_tags(text)

    def replace(match: re.Match[str]) -> str:
        ch = match.group()
        if match.start() in keep:
            return ch
        return escape_char(ch) if is_unsafe(ch, allow) or unicodedata.category(ch) == "Cn" else ch

    candidates = _CANDIDATES if "\n" in allow and "\t" in allow else _CANDIDATES_ONE_LINE
    return candidates.sub(replace, text)


def escape_bounded(text: str, limit: int, *, allow: str = "") -> str:
    """``text`` as :func:`escape_unsafe` writes it (one line by default), cut to ``limit`` characters
    without splitting an escape: when the escaped text is too long, whole characters are kept, each
    in its escaped form, while they fit. A release detail is cut this way by the worker before it
    sends it and by the control plane before it stores it (round 10, C13)."""
    escaped = escape_unsafe(text, allow=allow)
    if len(escaped) <= limit:
        return escaped
    out: list[str] = []
    used = 0
    for ch in text:
        piece = escape_unsafe(ch, allow=allow)
        if used + len(piece) > limit:
            break
        out.append(piece)
        used += len(piece)
    return "".join(out)


def escape_bounded_note(text: str, limit: int, markers: Sequence[str], *, sep: str = "; ") -> str:
    """:func:`escape_bounded` (nothing allowed), except that a trailing note survives the cut: the
    text from the last ``sep`` followed by one of ``markers`` (or the whole text when it starts with
    one) is escaped and bounded to ``limit // 2`` on its own, and the text before it gets the room
    left. Escaping grows each control character to 4-6 characters, so cutting the escaped whole
    would drop a note that fit the raw text (a release detail's ``logs withheld: ...`` note after
    an adapter's ANSI-coloured message: round 10 review)."""
    escaped = escape_unsafe(text, allow="")
    if len(escaped) <= limit:
        return escaped
    at = max((text.rfind(sep + m) for m in markers), default=-1)
    if at < 0:
        return escape_bounded(text, limit)
    note = escape_bounded(text[at + len(sep) :], limit // 2)
    head = escape_bounded(text[:at], max(0, limit - len(note) - len(sep)))
    return f"{head}{sep}{note}" if head else note


def _json_escape(ch: str) -> str:
    code = ord(ch)
    if code < 0x10000:
        return f"\\u{code:04x}"
    code -= 0x10000  # a UTF-16 surrogate pair, as JSON writes characters beyond the BMP
    return f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}"


def json_safe(text: str) -> str:
    """JSON text (from ``json.dumps``) with every unsafe character written as a ``\\uXXXX`` escape.
    Outside strings JSON text is printable ASCII and whitespace, and ``json.dumps`` already escapes
    line feeds and tabs inside strings, so only string contents change and every value is the same."""

    keep = flag_tags(text)

    def replace(match: re.Match[str]) -> str:
        ch = match.group()
        return _json_escape(ch) if match.start() not in keep and is_unsafe(ch, "\n\t") else ch

    return _CANDIDATES.sub(replace, text)


def unsafe_problem(
    text: str,
    *,
    allow: str = "",
    line_offset: int = 0,
    first_column_offset: int = 0,
    counted_in: str | None = None,
) -> str | None:
    """``None`` when ``text`` has no unsafe character outside ``allow``; else where the first one is,
    for an error message: ``U+001B (\\x1b) at line 2, column 7`` (``at position 7`` for one-line
    text) and how many there are. ``text`` that starts inside a larger one (the CEL of a policy file,
    after its header) counts in that one: ``line_offset`` lines come before it, and its first line
    starts at column ``first_column_offset`` + 1. With ``counted_in`` (a value that is one line by
    rule, such as a label's), the place is a character count in it, whatever it holds:
    ``at character 7 of its value``."""
    found = unsafe_positions(text, allow)
    if not found:
        return None
    first = found[0]
    ch = text[first]
    if counted_in is not None:
        where = f"character {first + 1} of {counted_in}"
    elif "\n" in text or line_offset or first_column_offset:
        line = text.count("\n", 0, first) + 1
        column = first - (text.rfind("\n", 0, first) + 1) + 1
        column += first_column_offset if line == 1 else 0
        where = f"line {line + line_offset}, column {column}"
    else:
        where = f"position {first + 1}"
    more = f" (and {len(found) - 1} more)" if len(found) > 1 else ""
    return f"U+{ord(ch):04X} ({escape_char(ch)}) at {where}{more}"


CEL_SOURCE_FIX = (
    "write the character as a CEL escape inside a string literal (\\u001b for ESC, \\u202e for U+202E; "
    "`nacra policy show` prints a stored policy that way); outside a string literal it is not CEL"
)
"""The fix of a policy source refused for a raw control, bidirectional or tag character."""

LABEL_VALUE_FIX = (
    "remove the character from the label value (labels are one line of plain text; control, "
    "bidirectional and tag characters are not allowed in new values)"
)
"""The fix of a task label value refused for a control, bidirectional or tag character."""


def refuse_unsafe(
    text: str,
    *,
    what: str,
    fix: str,
    allow: str = "",
    line_offset: int = 0,
    first_column_offset: int = 0,
    counted_in: str | None = None,
    **details: object,
) -> None:
    """Raise ``InvalidRequest`` (with ``fix`` and ``details``) when ``text`` holds an unsafe
    character outside ``allow``, naming ``what`` and where the character is (counted as
    :func:`unsafe_problem` says)."""
    problem = unsafe_problem(
        text,
        allow=allow,
        line_offset=line_offset,
        first_column_offset=first_column_offset,
        counted_in=counted_in,
    )
    if problem is not None:
        raise InvalidRequest(
            f"{what} holds a raw control, bidirectional or tag character: {problem}", fix=fix, **details
        )
