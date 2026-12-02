"""Policy files: ``policies/<name>.cel`` with metadata in header comments.

A policy file is a CEL expression preceded by ``//`` header comments::

    // hook: placement
    // description: Tasks labelled timing=sensitive run only on hosts whose work disk is an SSD.
    // fix: Run the task on a host whose work disk probed as SSD, or change its timing label.
    // decision: D-3
    !("timing" in task.labels && task.labels.timing == "sensitive") || host.facts.work_disk.kind == "ssd"

* The header is every comment or blank line before the first line of CEL. Recognised keys are
  ``hook`` (required), ``description``, ``fix`` and ``decision`` (repeatable; ``D-n`` ids separated by
  commas or spaces). ``description`` and ``fix`` may span several lines; the lines are joined. Other
  comment lines are ignored.
* The policy name is the file stem; :attr:`Policy.source` is the CEL text after the header, and
  :attr:`Policy.hash` is ``digest_bytes(source)``. Editing only the header (the fix text, say) keeps the
  hash, because the hash identifies the logic that was evaluated.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from nacra.core.errors import InvalidRequest
from nacra.core.ids import digest_bytes
from nacra.core.models import Policy, PolicyHook, Principal

__all__ = [
    "HEADER_KEYS",
    "body_offset",
    "format_policy_file",
    "load_policy_dir",
    "load_policy_file",
    "locate_in_file",
    "make_policy",
    "parse_policy_text",
    "policy_hash",
    "refuse_raw_characters",
]

HEADER_KEYS = ("hook", "description", "fix", "decision")
"""Header comment keys of a policy file."""

_HEADER_RE = re.compile(r"^//\s*(?P<key>[A-Za-z][A-Za-z0-9_-]*)\s*:\s?(?P<value>.*)$")
_DECISION_RE = re.compile(r"^D-[1-9][0-9]*$")
_HOOKS = ", ".join(h.value for h in PolicyHook)


def policy_hash(source: str) -> str:
    """The hash recorded on every evaluation of a policy: ``digest_bytes(source)``."""
    return digest_bytes(source.encode("utf-8"))


def _hook(value: str | PolicyHook, *, name: str) -> PolicyHook:
    try:
        return PolicyHook(value)
    except ValueError:
        raise InvalidRequest(
            f"policy {name!r}: unknown hook {value!r} (expected one of: {_HOOKS})", policy=name
        ) from None


def _decisions(values: Iterable[str], *, name: str) -> list[str]:
    out: list[str] = []
    for value in values:
        for item in re.split(r"[,\s]+", value.strip()):
            if not item:
                continue
            if not _DECISION_RE.fullmatch(item):
                raise InvalidRequest(f"policy {name!r}: {item!r} is not a decision id (D-<n>)", policy=name)
            if item not in out:
                out.append(item)
    return out


def make_policy(
    name: str,
    hook: str | PolicyHook,
    source: str,
    *,
    description: str = "",
    fix: str = "",
    decisions: Iterable[str] = (),
    updated_by: Principal | None = None,
    updated_at: datetime | None = None,
    version: int = 1,
) -> Policy:
    """Build a :class:`Policy` with its hash. Surrounding whitespace of ``source`` is not part of it.

    Raises ``InvalidRequest`` for a bad name, hook, decision id or an empty source. The CEL itself is
    checked by ``PolicyEngine.compile``.
    """
    hook = _hook(hook, name=name)
    source = source.strip()
    if not source:
        raise InvalidRequest(f"policy {name!r} has no CEL expression", policy=name)
    try:
        return Policy(
            name=name,
            hook=hook,
            source=source,
            hash=policy_hash(source),
            description=" ".join(description.split()),
            fix=" ".join(fix.split()),
            decisions=_decisions(decisions, name=name),
            updated_by=updated_by,
            updated_at=updated_at,
            version=version,
        )
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'policy'}: {e['msg']}" for e in exc.errors())
        raise InvalidRequest(f"invalid policy {name!r}: {problems}", policy=name) from None


def parse_policy_text(
    name: str,
    text: str,
    *,
    hook: str | PolicyHook | None = None,
    updated_by: Principal | None = None,
    updated_at: datetime | None = None,
) -> Policy:
    """Parse the text of a policy file (header comments + CEL) into a :class:`Policy`.

    ``hook`` may be given by the caller (for example an API call that names it); it must then agree
    with a ``// hook:`` header if the text has one.
    """
    meta: dict[str, list[str]] = {key: [] for key in HEADER_KEYS}
    lines = text.splitlines()
    body_start = _body_start(lines)
    for line in lines[:body_start]:
        match = _HEADER_RE.match(line.strip())
        if match and match["key"].lower() in meta:
            meta[match["key"].lower()].append(match["value"].strip())
    body = "\n".join(lines[body_start:])

    hooks = {_hook(h, name=name) for h in meta["hook"]}
    if len(hooks) > 1:
        raise InvalidRequest(f"policy {name!r} names more than one hook", policy=name)
    header_hook = next(iter(hooks), None)
    given_hook = _hook(hook, name=name) if hook is not None else None
    if header_hook and given_hook and header_hook is not given_hook:
        raise InvalidRequest(
            f"policy {name!r}: header says hook {header_hook.value!r}, but {given_hook.value!r} was given",
            policy=name,
        )
    chosen = header_hook or given_hook
    if chosen is None:
        raise InvalidRequest(f"policy {name!r} needs a '// hook: <{_HOOKS}>' header line", policy=name)
    return make_policy(
        name,
        chosen,
        body,
        description=" ".join(meta["description"]),
        fix=" ".join(meta["fix"]),
        decisions=meta["decision"],
        updated_by=updated_by,
        updated_at=updated_at,
    )


def _body_start(lines: list[str]) -> int:
    """Index of the first line of CEL: the header is every comment or blank line before it."""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("//"):
            return i
    return len(lines)


def body_offset(text: str) -> tuple[int, int]:
    """Where the CEL of a policy file's ``text`` starts: the number of header lines before it, and
    the indentation of its first line (which the stored source drops). A position the parser or a
    check counts in the stored source plus these is the position in the file."""
    lines = text.splitlines()
    skipped = _body_start(lines)
    first = lines[skipped] if skipped < len(lines) else ""
    return skipped, len(first) - len(first.lstrip())


def refuse_raw_characters(source: str, text: str, *, what: str, **details: object) -> None:
    """R5 C04 (an owner default): refuse a policy whose CEL ``source`` holds a raw control, format or
    bidirectional character other than line feed and tab, naming its line and column in ``text``,
    the file (or the sent text with its header lines) the source was parsed from."""
    from nacra.core.text import CEL_SOURCE_FIX, refuse_unsafe

    lines, indent = body_offset(text)
    refuse_unsafe(
        source,
        what=what,
        fix=CEL_SOURCE_FIX,
        allow="\n\t",
        line_offset=lines,
        first_column_offset=indent,
        **details,
    )


def locate_in_file(exc: InvalidRequest, file_name: str, text: str) -> InvalidRequest:
    """``exc``, a CEL parse error of the expression of policy file ``file_name`` (whose text is
    ``text``), with the line and column counted in the file: the parser counts from the first line
    of the expression, after the ``//`` header lines (and without the indentation of that line,
    which the stored source drops). Other errors come back unchanged."""
    line, column = exc.details.get("line"), exc.details.get("column")
    if not isinstance(line, int) or "CEL parse error" not in exc.message:
        return exc
    lines = text.splitlines()
    skipped = _body_start(lines)
    first = lines[skipped] if skipped < len(lines) else ""
    file_line = line + skipped
    file_column = (
        column + len(first) - len(first.lstrip()) if line == 1 and isinstance(column, int) else column
    )
    where = f"at line {line}, column {column}"
    header = f", after its {skipped} header line(s)" if skipped else ""
    located = (
        f"at line {file_line}, column {file_column} of {file_name} (line {line} of the expression{header})"
    )
    message = exc.message.replace(where, located, 1) if where in exc.message else f"{exc.message} ({located})"
    details = {**exc.details, "file": file_name, "file_line": file_line, "file_column": file_column}
    return InvalidRequest(message, **details)


def load_policy_file(path: Path, *, updated_by: Principal | None = None) -> Policy:
    """Read ``<name>.cel``; ``updated_at`` is the file's modification time."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
        mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidRequest(f"cannot read policy file {path.name}: {exc}", path=str(path)) from None
    policy = parse_policy_text(path.stem, text, updated_by=updated_by, updated_at=mtime)
    # owner default (R5 C04), as policy_put; the position is the file's, as for a parse error
    refuse_raw_characters(policy.source, text, what=f"the CEL of policy file {path.name}", path=str(path))
    return policy


def load_policy_dir(directory: Path, *, updated_by: Principal | None = None) -> list[Policy]:
    """Every ``*.cel`` file directly in ``directory`` (dotfiles skipped), sorted by name.

    A missing directory means no policies. All files are read before anything is raised, so one
    ``InvalidRequest`` lists every bad file (``details["errors"]``).
    """
    directory = Path(directory)
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise InvalidRequest(f"{directory} is not a directory", path=str(directory))
    policies: list[Policy] = []
    errors: list[str] = []
    for path in sorted(directory.glob("*.cel")):
        if path.name.startswith(".") or not path.is_file():
            continue
        try:
            policies.append(load_policy_file(path, updated_by=updated_by))
        except InvalidRequest as exc:
            errors.append(f"{path.name}: {exc.message}")
    if errors:
        raise InvalidRequest(
            f"{len(errors)} invalid policy file(s) in {directory}:\n" + "\n".join(errors), errors=errors
        )
    return policies


def format_policy_file(policy: Policy) -> str:
    """The text of ``policies/<name>.cel`` for ``policy`` (inverse of :func:`parse_policy_text`)."""
    lines = [f"// hook: {policy.hook.value}"]
    if policy.description:
        lines.append(f"// description: {policy.description}")
    if policy.fix:
        lines.append(f"// fix: {policy.fix}")
    lines.extend(f"// decision: {d}" for d in policy.decisions)
    lines.append(policy.source)
    return "\n".join(lines) + "\n"
