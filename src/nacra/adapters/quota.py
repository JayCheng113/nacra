"""Recognise quota, rate-limit and usage-limit failures and parse when the account resets.

A quota failure says nothing about the agent: it is classified ``infra`` with ``reason="quota"``,
``retryable=True`` (the trial is requeued, never counted) and ``account_cooldown_until`` set to the
reset time when the provider's message states one. This module only recognises messages; it never
rotates accounts or works around a limit.

A quota signal counts the same whatever the outcome: a rate-limited run that still passed is
``infra``/``quota`` too, so quota hits cannot bias pass rates upwards (retrying only the failures
would). An arm that wants quota-hit passes counted opts in with ``harness.options.quota_on_pass:
count`` (:func:`quota_on_pass`), knowing that this counts rate-limited passes but retries
rate-limited failures.

Adapters classify quota from provider-originated signals only: the command program's own
``result.json`` (``infra: "quota"``) or the harness's error type (Harbor's exception class). Free text
(stderr, agent logs) is also written by the task and the agent, so a task about HTTP 429 or rate
limiters would otherwise vanish from pass rates; matching it is opt-in per arm with
``harness.options.quota_patterns``: ``true`` for :data:`QUOTA_PATTERNS`, or a list of the user's own
regular expressions (see :func:`text_quota_patterns`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta

from nacra.core.models import Classification, ClassKind

__all__ = [
    "QUOTA_EXCEPTION",
    "QUOTA_PATTERNS",
    "QUOTA_REASON",
    "find_quota_message",
    "parse_reset_time",
    "quota_classification",
    "quota_on_pass",
    "text_quota_patterns",
]

QUOTA_REASON = "quota"
MAX_COOLDOWN = timedelta(days=31)

QUOTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"usage[ _-]?limits?[ _-]?(?:reached|exceeded|hit)", re.IGNORECASE),
    re.compile(r"(?:reached|hit|exceeded) (?:your|the|its) (?:\w+ )?usage limit", re.IGNORECASE),
    re.compile(r"\brate[ _-]?limit(?:ed|[ _-]?(?:error|exceeded|reached))\b", re.IGNORECASE),
    re.compile(r"\bquota[ _-]?(?:exceeded|reached|exhausted)\b", re.IGNORECASE),
    re.compile(r"exceeded (?:your |the )?(?:current )?quota", re.IGNORECASE),
    re.compile(r"\binsufficient_quota\b|\bRESOURCE_EXHAUSTED\b"),
    re.compile(r"\b429\b[^\n]{0,60}too many requests|too many requests[^\n]{0,60}\b429\b", re.IGNORECASE),
    re.compile(
        r"(?:status(?:[ _]?code)?|http(?:/[\d.]+)?|error code)[\"']?\s*[:=]?\s*429\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:5-hour|five-hour|daily|weekly|monthly|session) limit (?:reached|exceeded)", re.IGNORECASE
    ),
)
"""Messages that mean "this account is out of quota or rate limited right now"."""

QUOTA_EXCEPTION = re.compile(r"RateLimit|Quota|ResourceExhausted|TooManyRequests|UsageLimit", re.IGNORECASE)
"""Exception class names (a harness's structured error type) that report a provider quota limit."""


def text_quota_patterns(option: object) -> tuple[re.Pattern[str], ...]:
    """The free-text patterns an arm opted into with ``harness.options.quota_patterns``.

    ``true`` -> :data:`QUOTA_PATTERNS`; a list of strings -> those regular expressions (case
    insensitive); absent, ``false`` or empty -> none (the default). Raises ``ValueError`` for
    anything else or an invalid expression."""
    if option is None or option is False:
        return ()
    if option is True:
        return QUOTA_PATTERNS
    if isinstance(option, list) and all(isinstance(p, str) and p for p in option):
        try:
            return tuple(re.compile(p, re.IGNORECASE) for p in option)
        except re.error as exc:
            raise ValueError(f"harness.options.quota_patterns: invalid expression ({exc})") from exc
    raise ValueError("harness.options.quota_patterns must be true, false or a list of regular expressions")


def quota_on_pass(option: object) -> str:
    """``harness.options.quota_on_pass``: ``"infra"`` (default: a quota signal makes even a passing
    outcome ``infra``/``quota``) or ``"count"`` (a passing outcome is counted despite the signal).
    Raises ``ValueError`` for anything else."""
    if option is None or option == "infra":
        return "infra"
    if option == "count":
        return "count"
    raise ValueError("harness.options.quota_on_pass must be 'infra' (the default) or 'count'")


_UNITS = {
    "ms": 0.001,
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
}

_EPOCH_AFTER_PIPE = re.compile(r"limit[^|\n]{0,40}\|\s*(\d{10})(?:\d{3})?\b", re.IGNORECASE)
_ISO_AFTER_RESET = re.compile(
    r"(?:reset|resets|retry|available|try again)[^\n\d]{0,30}"
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE,
)
_RETRY_AFTER = re.compile(
    r"retry[-_ ]after[\"']?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)?\b", re.IGNORECASE
)
_DURATION = re.compile(
    r"(?:try again|retry|resets?|available again)\s+in\s+"
    r"((?:\d+(?:\.\d+)?\s*(?:ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b"
    r"(?:\s*(?:,|and)\s*|\s*))+)",
    re.IGNORECASE,
)
_DURATION_PART = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b", re.IGNORECASE
)
_CLOCK_TIME = re.compile(
    r"resets?(?:\s+at)?\s+(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)\s*(?:\(([A-Za-z_]+(?:/[A-Za-z_+-]+)*)\))?",
    re.IGNORECASE,
)


def find_quota_message(
    texts: Iterable[str | None], patterns: Sequence[re.Pattern[str]] = QUOTA_PATTERNS
) -> str | None:
    """The first line (trimmed to 300 chars) of ``texts`` that matches one of ``patterns``."""
    for text in texts:
        if not text:
            continue
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                start = text.rfind("\n", 0, m.start()) + 1
                end = text.find("\n", m.end())
                line = text[start : end if end != -1 else len(text)].strip()
                return line[:300]
    return None


def _bounded(dt: datetime, now: datetime) -> datetime | None:
    if now < dt <= now + MAX_COOLDOWN:
        return dt
    return None


def _parse_iso(text: str) -> datetime | None:
    text = text.replace(" ", "T", 1)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _clock_reset(m: re.Match[str], now: datetime) -> datetime | None:
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    if not (1 <= hour <= 12 and 0 <= minute < 60):
        return None
    pm = m.group(3).lower().startswith("p")
    hour = hour % 12 + (12 if pm else 0)
    tz_name = m.group(4) or "UTC"
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError:  # pragma: no cover - zoneinfo is stdlib since 3.9
        return None
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    local_now = now.astimezone(tz)
    candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= local_now:
        candidate += timedelta(days=1)
    return candidate.astimezone(UTC)


def parse_reset_time(text: str | None, now: datetime) -> datetime | None:
    """When the limit resets, if ``text`` says so (bounded to the next 31 days).

    Understands ``... limit reached|<unix seconds>``, ISO 8601 timestamps after "reset"/"retry",
    ``Retry-After: <seconds>``, "try again in 1h2m" style durations and "resets 5pm (Area/City)".
    """
    if not text:
        return None
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    m = _EPOCH_AFTER_PIPE.search(text)
    if m:
        dt = _bounded(datetime.fromtimestamp(int(m.group(1)), tz=UTC), now)
        if dt:
            return dt
    m = _ISO_AFTER_RESET.search(text)
    if m:
        parsed = _parse_iso(m.group(1))
        if parsed and (dt := _bounded(parsed, now)):
            return dt
    m = _RETRY_AFTER.search(text)
    if m:
        seconds = float(m.group(1)) * (0.001 if (m.group(2) or "").lower() == "ms" else 1)
        if seconds > 0 and (dt := _bounded(now + timedelta(seconds=seconds), now)):
            return dt
    m = _DURATION.search(text)
    if m:
        total = sum(float(n) * _UNITS[u.lower()] for n, u in _DURATION_PART.findall(m.group(1)))
        if total > 0 and (dt := _bounded(now + timedelta(seconds=total), now)):
            return dt
    m = _CLOCK_TIME.search(text)
    if m:
        dt = _clock_reset(m, now)
        if dt and (dt := _bounded(dt, now)):
            return dt
    return None


def quota_classification(
    texts: Iterable[str | None], now: datetime, patterns: Sequence[re.Pattern[str]] = QUOTA_PATTERNS
) -> Classification | None:
    """``infra``/``quota`` (retryable, with the parsed cooldown) if any text matches ``patterns``.

    Only pass texts that come from the provider or the harness's own error channel, with patterns the
    arm opted into (:func:`text_quota_patterns`); never the task's or the agent's free output by
    default."""
    texts = [t for t in texts if t]
    if not patterns or find_quota_message(texts, patterns) is None:
        return None
    until = None
    for text in texts:
        until = parse_reset_time(text, now)
        if until:
            break
    return Classification(
        kind=ClassKind.INFRA, reason=QUOTA_REASON, retryable=True, account_cooldown_until=until
    )
