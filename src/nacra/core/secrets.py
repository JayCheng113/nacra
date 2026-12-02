"""The one place a secret value may live in memory: :class:`Canary`.

A canary is a credential value the worker injected into a trial. The scrubber searches bundles for it
(raw, base64 and JSON-escaped) before anything is uploaded. Its value is a :class:`~pydantic.SecretStr`,
so ``repr``/``str`` never show it, and :func:`nacra.core.ids.canonical_json` refuses to serialize it.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from pydantic import SecretStr

from nacra.core.text import quote_untrusted

__all__ = [
    "ESCAPED_START",
    "KEY_START",
    "KEY_START_US",
    "SECRETISH_RE",
    "URL_SECRET_PARAM_RE",
    "Canary",
    "looks_like_secret",
    "redact_url",
    "url_credential_problem",
]

ESCAPED_START = r"(?<=\\[nrtbf])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2})"
"""An escape or an encoded byte right before a key starts a word too: a JSON escape (``\\n``,
``\\r``, ``\\t``, ``\\b``, ``\\f``, ``\\uXXXX``: agent transcripts are JSON, so an echoed key often
follows ``\\n``) or a percent-encoded byte (``%3D``, ``%20`` in URLs and form bodies). Each
alternative is a fixed-width lookbehind, usable in ``str`` and ``bytes`` patterns."""

KEY_START = r"(?:(?<![A-Za-z0-9_-])|" + ESCAPED_START + ")"
"""The left boundary of a prefixed key (the scrubber's and :data:`SECRETISH_RE`'s): no letter,
digit, ``_`` or ``-`` right before it, so ``task-...``, ``risk-ant-...`` and ``flask-...`` are
words, not keys; or an escape (:data:`ESCAPED_START`)."""

KEY_START_US = r"(?:(?<![A-Za-z0-9])|" + ESCAPED_START + ")"
""":data:`KEY_START` that also lets a distinctive prefix follow ``_`` or ``-``
(``PROVIDER_KEY_sk-ant-...``, a branch name or slug ``Hotfix-ghp_...``): no word ends in such a
prefix, while plain ``sk-`` keeps :data:`KEY_START` (``flask-sk-...`` is a word)."""

SECRETISH_RE = re.compile(
    # a plain sk- key starts a word and has a digit or an upper-case letter in its body, so
    # hyphenated words ("flask-upgrade-check", "risk-assessment", "sk-learn-regression") pass
    KEY_START
    + r"sk-(?=[a-z_-]*[A-Z0-9])[A-Za-z0-9_-]{8,}|"
    + KEY_START_US
    + r"(?:sk_(?:live|test)_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|ya29\.[A-Za-z0-9_-]{10,}|yhr_[A-Za-z0-9_-]{20,})"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{20,}"
)
"""Text shaped like a credential (provider keys, OAuth access tokens, Nacra tokens, bearer headers).

Used to refuse free text (specs, notes, policies, env values) that would put a secret into the event
log. It is a shape check, not a scrubber: the worker's scrubber still searches every bundle. Prefixed
keys must start a word (the scrubber's boundary, :data:`KEY_START`; distinctive prefixes may follow
``_`` or ``-``, :data:`KEY_START_US`), and an ``sk-`` key's body needs a digit or an upper-case
letter, so ordinary hyphenated words are not refused."""


def looks_like_secret(text: str) -> bool:
    """Whether ``text`` contains something shaped like a credential (see :data:`SECRETISH_RE`)."""
    return bool(SECRETISH_RE.search(text))


URL_SECRET_PARAM_RE = re.compile(
    r"(^|[_.-])(key|apikey|token|accesstoken|authtoken|apitoken|sessiontoken|secret|password|passwd|"
    r"pass|passphrase|passcode|pwd|auth|authorization|bearer|session|sessionid|sid|jwt|sig|"
    r"signature|credentials?)$",
    re.IGNORECASE,
)
"""A URL query, fragment or path parameter name that carries a credential (``api_key``, ``key``,
``access_token``, ``pass``, ``bearer``, ``session``, ``sig``, ``X-Api-Key``): an account's
``base_url`` may not set one."""

_LONG_OPAQUE = re.compile(r"^[A-Za-z0-9+/_=.~-]{40,}$")
"""A long opaque value (a key, a token, a signature) in a URL part."""

_RANDOM_OPAQUE = re.compile(r"^[A-Za-z0-9+/_=.~-]{32,}$")
_RANDOM_RUN = re.compile(r"[A-Za-z0-9]{24,}")
"""A shorter opaque value: 32+ characters of a key alphabet holding a run of 24+ letters and digits
without a separator that mixes lower- and upper-case letters with digits, as random keys do. Lower-
case hex ids, dashed UUIDs and model names (``meta-llama/Llama-3.1-8B-Instruct``: short pieces
between separators) stay allowed below 40 characters (round 10, C16)."""


def _mixed(run: str) -> bool:
    return any(c.islower() for c in run) and any(c.isupper() for c in run) and any(c.isdigit() for c in run)


def _random(value: str) -> bool:
    return bool(_RANDOM_OPAQUE.match(value)) and any(_mixed(m.group(0)) for m in _RANDOM_RUN.finditer(value))


def _opaque(value: str) -> bool:
    return bool(_LONG_OPAQUE.match(value)) or _random(value)


def _secret_param(name: str, value: str) -> bool:
    return bool(value) and (
        bool(URL_SECRET_PARAM_RE.search(name)) or looks_like_secret(value) or _opaque(value)
    )


_ITEM_SEP = re.compile(r"([&;])")
"""What separates query or fragment items: ``&``, and ``;`` too (some servers split on it)."""


def _decoded(text: str) -> str:
    try:
        return urllib.parse.unquote_plus(text, errors="strict")
    except UnicodeDecodeError:
        return urllib.parse.unquote_plus(text)


def _secret_item(item: str) -> bool:
    """Whether one query or fragment item (``name=value``, or a bare ``value``) carries a
    credential. A bare item is a value: ``?<token>`` and ``#<token>`` are checked as one; a bare
    item that holds ``=``, ``&`` or ``;`` once percent-decoded (``sig%3D...``) is checked as the
    items it decodes to as well."""
    name, sep, value = item.partition("=")
    if not sep:
        bare = _decoded(name)
        if looks_like_secret(bare) or _opaque(bare):
            return True
        return bare != name and any(c in bare for c in "=&;") and any(_secret_item(i) for i in _items(bare))
    return _secret_param(_decoded(name), _decoded(value))


def _items(text: str) -> list[str]:
    return [item for item in _ITEM_SEP.split(text) if item and item not in "&;"]


def _secret_segment(segment: str) -> bool:
    """Whether one path segment carries a credential: secret-shaped or random-looking
    (:data:`_RANDOM_OPAQUE`; a long lower-case hex id names a resource, so the 40+ character rule
    of query values does not apply), percent-decoded or not, or a path parameter (``/v1;key=...``,
    the items after the first ``;``) that would be refused as a query item."""
    head, _sep, params = segment.partition(";")
    decoded = _decoded(head)
    if looks_like_secret(segment) or looks_like_secret(decoded) or _random(head) or _random(decoded):
        return True
    return any(_secret_item(item) for item in _items(params))


def url_credential_problem(url: str) -> str | None:
    """Why ``url`` cannot be an account's ``base_url``, or ``None``. Events and account lists show
    a ``base_url`` to every user and the worker hands it to the trial (``NACRA_MODEL_BASE_URL``),
    so it must name the endpoint only: an ``http`` or ``https`` URL with a host, no user name or
    password (``user:pass@``), no query or fragment item (split on ``&`` and ``;``) named like a
    credential or holding a secret-shaped or long opaque value (a bare item, ``?<token>``, counts
    as a value), no path segment or path parameter (``/v1;key=...``) that is secret-shaped or
    random-looking, and nothing secret-shaped elsewhere, percent-encoded or not (round 9, C02;
    round 10, C16). Opaque means 40+ characters of a key alphabet, or random-looking: 32+ holding
    a 24+ character letter-and-digit run that mixes lower- and upper-case letters with digits. A
    shape check with limits: a short credential under an ordinary name (``?q=hunter2``), a
    lower-case 32-39 character token or a lower-case 40+ character path segment is not recognised.
    A built-in safety check, not a policy: the key belongs in the account's credential."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # a malformed port raises
    except ValueError as exc:
        return f"is not a URL ({exc})"
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return "must be an http or https URL with a host (https://api.example.com/v1)"
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        return "holds a user name or password (user:pass@); put the credential in the account's credential"
    for where, text in (("query", parts.query), ("fragment", parts.fragment)):
        for item in _items(text):
            if _secret_item(item):
                name, sep, _value = item.partition("=")
                name = _decoded(name)
                named = "" if not sep or looks_like_secret(name) else f" ({quote_untrusted(name, 40)})"
                return (
                    f"has a {where} parameter that looks like a credential{named}; put the key in "
                    "the account's credential (inject_env), not in the URL"
                )
    if looks_like_secret(url) or looks_like_secret(_decoded(url)):
        return "contains a value that looks like a credential; put it in the account's credential"
    if any(_secret_segment(segment) for segment in parts.path.split("/")):
        return (
            "has a path segment or path parameter that looks like a credential; put it in the "
            "account's credential"
        )
    return None


def redact_url(url: str) -> str:
    """``url`` with what :func:`url_credential_problem` refuses taken out: the user name and
    password dropped, a credential-like query or fragment item's value (or a bare item) replaced
    by ``REDACTED``, a path segment that is secret-shaped once percent-decoded replaced, and any
    other secret-shaped text replaced too. A URL it does not refuse is returned unchanged. For
    ``base_url`` values stored before the check (round 9, C02)."""
    if url_credential_problem(url) is None:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return "REDACTED"
    netloc = parts.netloc.rpartition("@")[2]

    def clean(text: str) -> str:
        out: list[str] = []
        for piece in _ITEM_SEP.split(text):
            if piece in ("", "&", ";") or not _secret_item(piece):
                out.append(piece)
                continue
            name, sep, _value = piece.partition("=")
            out.append(f"{name}=REDACTED" if sep else "REDACTED")
        return "".join(out)

    def segment(seg: str) -> str:
        if not _secret_segment(seg):
            return seg
        head, sep, params = seg.partition(";")
        if sep and not _secret_segment(head):
            return f"{head};{clean(params)}"  # only a path parameter (/v1;key=...) holds it
        return "REDACTED"

    path = "/".join(segment(seg) for seg in parts.path.split("/"))
    out = urlunsplit((parts.scheme, netloc, path, clean(parts.query), clean(parts.fragment)))
    out = SECRETISH_RE.sub("REDACTED", out)
    if looks_like_secret(_decoded(out)):
        # a secret spelled with encoded bytes outside the path (an encoded host, say): drop the rest
        return urlunsplit((parts.scheme, "REDACTED", "", "", ""))
    return out


@dataclass(frozen=True, slots=True)
class Canary:
    name: str  # e.g. "account:<name>:env:<VAR>"; reported in findings instead of the value
    value: SecretStr = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.value, SecretStr):
            raise TypeError("Canary.value must be a SecretStr")
        if len(self.value.get_secret_value()) < 8:
            raise ValueError("canary values shorter than 8 characters cannot be scrubbed reliably")
