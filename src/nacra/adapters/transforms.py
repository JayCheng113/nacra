"""Named staging transforms: small, tested edits that make a task fit one harness version.

A harness release sometimes changes what it accepts in ``task.toml``. Instead of editing tasks or
patching the harness, an arm lists transforms by name (``harness.transforms``); the adapter applies
them to a private copy of the staged task and the names actually applied are recorded on the trial
(``Trial.transforms``), so every result says exactly what ran.

Every edit is checked by re-parsing ``task.toml``: the result must equal the original data with
exactly the intended change, otherwise the transform fails instead of guessing.

Built-in transforms:

``strip-verifier-extras``
    Keep only ``timeout_sec`` (plus any keys listed in ``harness.options.verifier_keep``) in the
    ``[verifier]`` table and drop its sub-tables, for harness versions that predate other verifier
    settings.
``pin-image-digest``
    Replace ``[environment].docker_image`` with the digest-pinned reference given for it in
    ``harness.options.image_digests`` (``{"repo:tag": "repo@sha256:<64 hex>"}``), so every trial
    of the arm runs the same image bytes.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["TRANSFORMS", "StagingTransform", "TransformError", "apply_transforms"]


class TransformError(ValueError):
    """A transform could not be applied safely (unknown name, unparsable or ambiguous task.toml)."""


@dataclass(frozen=True)
class StagingTransform:
    name: str
    description: str
    apply: Callable[[Path, Mapping[str, Any]], bool]  # (task dir, harness options) -> changed?


# ------------------------------------------------------------------------------- toml editing

_HEADER = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(?:#.*)?$")
_KEY = re.compile(
    r"^\s*((?:[A-Za-z0-9_-]+|\"[^\"]*\"|'[^']*')(?:\s*\.\s*(?:[A-Za-z0-9_-]+|\"[^\"]*\"|'[^']*'))*)\s*="
)


def _norm_table(name: str) -> tuple[str, ...]:
    return tuple(part.strip().strip("\"'") for part in name.split("."))


def _load(text: str, what: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise TransformError(f"{what}: task.toml does not parse: {exc}") from exc


def _value_span(lines: list[str], start: int) -> int:
    """Index after the last line of the key/value starting at ``lines[start]`` (multi-line aware)."""
    first = lines[start]
    value = first.split("=", 1)[1]
    for end in range(start + 1, min(len(lines), start + 500) + 1):
        candidate = "x =" + value + "".join(lines[start + 1 : end])
        try:
            tomllib.loads(candidate)
            return end
        except tomllib.TOMLDecodeError:
            continue
    raise TransformError(f"cannot find the end of the value on line {start + 1}")


def _table_ranges(lines: list[str]) -> list[tuple[tuple[str, ...], int, int]]:
    """(table path, header line, end line) for every table header; root table is ``()``."""
    headers = [(i, _norm_table(m.group(1))) for i, line in enumerate(lines) if (m := _HEADER.match(line))]
    ranges = [((), -1, headers[0][0] if headers else len(lines))]
    for n, (i, name) in enumerate(headers):
        end = headers[n + 1][0] if n + 1 < len(headers) else len(lines)
        ranges.append((name, i, end))
    return ranges


def _read_task_toml(task_dir: Path) -> tuple[Path, str]:
    path = task_dir / "task.toml"
    if not path.is_file():
        raise TransformError("task.toml not found")
    return path, path.read_text(encoding="utf-8")


# ------------------------------------------------------------------- strip-verifier-extras


def _strip_verifier_extras(task_dir: Path, options: Mapping[str, Any]) -> bool:
    path, text = _read_task_toml(task_dir)
    original = _load(text, "strip-verifier-extras")
    verifier = original.get("verifier")
    if not isinstance(verifier, dict):
        return False
    keep = {"timeout_sec", *(str(k) for k in options.get("verifier_keep", []) or [])}
    drop_keys = {k for k in verifier if k not in keep}
    if not drop_keys:
        return False
    lines = text.splitlines(keepends=True)
    remove: set[int] = set()
    for table, header, end in _table_ranges(lines):
        if table == ("verifier",):
            i = header + 1
            while i < end:
                m = _KEY.match(lines[i])
                if m and _norm_table(m.group(1))[0] in drop_keys:
                    span_end = _value_span(lines, i)
                    remove.update(range(i, span_end))
                    i = span_end
                else:
                    i += 1
        elif len(table) > 1 and table[0] == "verifier" and table[1] in drop_keys:
            remove.update(range(header, end))
    edited = "".join(line for i, line in enumerate(lines) if i not in remove)
    expected = deepcopy(original)
    expected["verifier"] = {k: v for k, v in verifier.items() if k in keep}
    if _load(edited, "strip-verifier-extras") != expected:
        raise TransformError("strip-verifier-extras: could not edit task.toml safely (unusual layout)")
    path.write_text(edited, encoding="utf-8")
    return True


# ------------------------------------------------------------------------ pin-image-digest

_DIGEST_REF = re.compile(r"^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$")
_IMAGE_LINE = re.compile(r"^(\s*docker_image\s*=\s*)([\"'])([^\"'\n]*)\2(\s*(?:#.*)?)$")


def _pin_image_digest(task_dir: Path, options: Mapping[str, Any]) -> bool:
    path, text = _read_task_toml(task_dir)
    original = _load(text, "pin-image-digest")
    env = original.get("environment")
    image = env.get("docker_image") if isinstance(env, dict) else None
    if not isinstance(image, str) or not image:
        return False
    if "@sha256:" in image:
        return False  # already pinned
    digests = options.get("image_digests") or {}
    if not isinstance(digests, Mapping) or image not in digests:
        raise TransformError(
            f"pin-image-digest: no digest given for image {image!r} in harness.options.image_digests"
        )
    pinned = str(digests[image])
    if not _DIGEST_REF.match(pinned):
        raise TransformError(f"pin-image-digest: {pinned!r} is not a 'repo@sha256:<64 hex>' reference")
    lines = text.splitlines(keepends=True)
    changed = 0
    for table, header, end in _table_ranges(lines):
        if table != ("environment",):
            continue
        for i in range(header + 1, end):
            body = lines[i].rstrip("\r\n")
            m = _IMAGE_LINE.match(body)
            if m and m.group(3) == image:
                newline = lines[i][len(body) :]
                lines[i] = f'{m.group(1)}"{pinned}"{m.group(4)}{newline}'
                changed += 1
    edited = "".join(lines)
    expected = deepcopy(original)
    expected["environment"]["docker_image"] = pinned
    if changed != 1 or _load(edited, "pin-image-digest") != expected:
        raise TransformError("pin-image-digest: could not edit task.toml safely (unusual layout)")
    path.write_text(edited, encoding="utf-8")
    return True


TRANSFORMS: dict[str, StagingTransform] = {
    t.name: t
    for t in (
        StagingTransform(
            "strip-verifier-extras",
            "keep only timeout_sec (and harness.options.verifier_keep) in [verifier]",
            _strip_verifier_extras,
        ),
        StagingTransform(
            "pin-image-digest",
            "pin [environment].docker_image to the digest in harness.options.image_digests",
            _pin_image_digest,
        ),
    )
}


def apply_transforms(names: Sequence[str], task_dir: Path, options: Mapping[str, Any]) -> list[str]:
    """Apply ``names`` in order to the (writable) ``task_dir``. Returns the names that changed
    something, in order. Raises :class:`TransformError` for an unknown name or an unsafe edit."""
    unknown = [n for n in names if n not in TRANSFORMS]
    if unknown:
        raise TransformError(f"unknown staging transform(s) {unknown}; known: {sorted(TRANSFORMS)}")
    applied = []
    for name in names:
        if TRANSFORMS[name].apply(task_dir, options):
            applied.append(name)
    return applied
