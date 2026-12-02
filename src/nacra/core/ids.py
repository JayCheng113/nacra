"""Identifiers, digests and op_id helpers.

* Entity ids are ``<prefix>_<ULID>`` (for example ``tr_01JD3Z...``). ULIDs sort by creation time and
  are monotonic within one process.
* Decision ids are ``D-<n>`` with ``n`` assigned by the control plane.
* Content digests are ``blake3:<64 hex>`` over raw bytes, or over :func:`canonical_json` for objects.
* Git object ids (task versions, subtrees, commits) are plain lowercase hex (40 for SHA-1 repos,
  64 for SHA-256 repos).
* An ``op_id`` is ``<intent>:<key>``. The intent names what the caller is trying to do
  (``campaign.apply``, ``trial.cancel``); the key identifies this particular instance of the intent
  and must be derived from the intent's inputs, so that retrying the same intent yields the same
  op_id and the server replays the original result instead of acting twice.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from datetime import UTC, date, datetime
from enum import Enum, StrEnum
from pathlib import Path, PurePath
from typing import Any

import blake3

from nacra.core.clock import format_ts
from nacra.core.errors import InvalidRequest

__all__ = [
    "DIGEST_PREFIX",
    "IdPrefix",
    "OpIdInfo",
    "blake3_hex",
    "canonical_json",
    "check_op_id",
    "decision_id",
    "default_session_id",
    "digest_bytes",
    "digest_file",
    "digest_json",
    "is_digest",
    "is_git_oid",
    "is_ulid",
    "make_op_id",
    "new_hasher",
    "new_id",
    "new_ulid",
    "parse_decision_id",
    "parse_id",
    "ulid_time",
]

# --------------------------------------------------------------------------------------- ULIDs

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CROCKFORD_INDEX = {c: i for i, c in enumerate(_CROCKFORD)}
_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_RAND_BITS = 80
_RAND_MAX = (1 << _RAND_BITS) - 1

_ulid_lock = threading.Lock()
_ulid_last_ms = -1
_ulid_last_rand = 0


def _encode_base32(value: int, length: int) -> str:
    out = []
    for _ in range(length):
        out.append(_CROCKFORD[value & 31])
        value >>= 5
    return "".join(reversed(out))


def new_ulid(*, ts_ms: int | None = None) -> str:
    """A 26-character ULID. Without ``ts_ms`` the result is monotonic within this process."""
    global _ulid_last_ms, _ulid_last_rand
    if ts_ms is not None:
        if not 0 <= ts_ms < (1 << 48):
            raise ValueError("ULID timestamp out of range")
        return _encode_base32((ts_ms << _RAND_BITS) | secrets.randbits(_RAND_BITS), 26)
    with _ulid_lock:
        ms = time.time_ns() // 1_000_000
        if ms <= _ulid_last_ms:
            ms = _ulid_last_ms
            rand = _ulid_last_rand + 1
            if rand > _RAND_MAX:  # astronomically unlikely; borrow the next millisecond
                ms, rand = ms + 1, secrets.randbits(_RAND_BITS - 1)
        else:
            rand = secrets.randbits(_RAND_BITS - 1)  # leave headroom for increments
        _ulid_last_ms, _ulid_last_rand = ms, rand
    return _encode_base32((ms << _RAND_BITS) | rand, 26)


def is_ulid(text: str) -> bool:
    return bool(_ULID_RE.fullmatch(text))


def ulid_time(ulid: str) -> datetime:
    """Creation time encoded in a ULID (millisecond precision)."""
    if not is_ulid(ulid):
        raise ValueError(f"not a ULID: {ulid!r}")
    value = 0
    for ch in ulid[:10]:
        value = (value << 5) | _CROCKFORD_INDEX[ch]
    return datetime.fromtimestamp(value / 1000, tz=UTC)


# ------------------------------------------------------------------------------------ entity ids


class IdPrefix(StrEnum):
    """Prefixes of generated entity ids. The prefix tells a reader (and an agent) what an id is."""

    TRIAL = "tr"
    CAMPAIGN = "cmp"
    LEASE = "ls"
    WORKSPACE = "ws"
    WORK_ITEM = "wi"
    PLAN = "pl"
    HOST = "h"
    JOURNAL = "jn"
    JOB = "job"
    SESSION = "ses"
    UPLOAD = "up"
    TOKEN = "tok"  # noqa: S105 (an id prefix, not a secret)


_ID_RE = re.compile(r"^(?P<prefix>[a-z]{1,8})_(?P<ulid>[0-7][0-9A-HJKMNP-TV-Z]{25})$")


def new_id(prefix: IdPrefix | str) -> str:
    """``<prefix>_<ULID>``, e.g. ``tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C``."""
    prefix = str(prefix)
    if not re.fullmatch(r"[a-z]{1,8}", prefix):
        raise ValueError(f"bad id prefix {prefix!r}")
    return f"{prefix}_{new_ulid()}"


def parse_id(entity_id: str) -> tuple[str, str]:
    """Split ``tr_01J...`` into ``("tr", "01J...")``; raises ``ValueError`` if malformed."""
    m = _ID_RE.fullmatch(entity_id)
    if not m:
        raise ValueError(f"not a Nacra id: {entity_id!r}")
    return m["prefix"], m["ulid"]


def default_session_id(token_id: str) -> str:
    """``ses_<ULID of tok_...>``: the agent session a token acts as when no other session is named."""
    return f"{IdPrefix.SESSION.value}_{parse_id(token_id)[1]}"


_DECISION_RE = re.compile(r"^D-(?P<n>[1-9][0-9]*)$")


def decision_id(n: int) -> str:
    if n < 1:
        raise ValueError("decision numbers start at 1")
    return f"D-{n}"


def parse_decision_id(text: str) -> int:
    m = _DECISION_RE.fullmatch(text)
    if not m:
        raise ValueError(f"not a decision id: {text!r}")
    return int(m["n"])


_GIT_OID_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


def is_git_oid(text: str) -> bool:
    return bool(_GIT_OID_RE.fullmatch(text))


# --------------------------------------------------------------------------------------- digests

DIGEST_PREFIX = "blake3:"
_DIGEST_RE = re.compile(r"^blake3:[0-9a-f]{64}$")


def _json_default(obj: Any) -> Any:
    # Imported lazily: pydantic is heavy and ids must stay importable on its own.
    from pydantic import BaseModel, SecretStr

    if isinstance(obj, SecretStr):
        raise TypeError("refusing to serialize a secret into canonical JSON")
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, datetime):
        return format_ts(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, set | frozenset):
        return sorted(obj)
    if isinstance(obj, bytes):
        raise TypeError("bytes are not JSON; hash them with digest_bytes() instead")
    raise TypeError(f"cannot canonicalize {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, no whitespace, UTF-8, no NaN/Infinity.

    Used for every hash over structured data (spec hashes, policy hashes, dep keys, event chain).
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")


def blake3_hex(data: bytes) -> str:
    return blake3.blake3(data).hexdigest()


def digest_bytes(data: bytes) -> str:
    """``blake3:<hex>`` of raw bytes."""
    return DIGEST_PREFIX + blake3_hex(data)


def digest_json(obj: Any) -> str:
    """``blake3:<hex>`` of :func:`canonical_json` of ``obj``."""
    return digest_bytes(canonical_json(obj))


class _Hasher:
    """Incremental digest; ``new_hasher().update(chunk) ... .digest()`` -> ``blake3:<hex>``."""

    __slots__ = ("_h", "size")

    def __init__(self) -> None:
        self._h = blake3.blake3()
        self.size = 0

    def update(self, data: bytes) -> _Hasher:
        self._h.update(data)
        self.size += len(data)
        return self

    def digest(self) -> str:
        return DIGEST_PREFIX + self._h.hexdigest()


def new_hasher() -> _Hasher:
    return _Hasher()


def digest_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Streaming ``blake3:<hex>`` of a file's bytes."""
    h = new_hasher()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.digest()


def is_digest(text: str) -> bool:
    return bool(_DIGEST_RE.fullmatch(text))


# ---------------------------------------------------------------------------------------- op ids

_INTENT = r"[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*"
_INTENT_RE = re.compile(rf"^{_INTENT}$")
_OP_ID_RE = re.compile(rf"^(?P<intent>{_INTENT}):(?P<key>[A-Za-z0-9][A-Za-z0-9._:@/+=-]{{0,159}})$")
_LOOSE_OP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/+=-]{0,199}$")
OP_KEY_HEX_CHARS = 24


def make_op_id(intent: str, *parts: Any) -> str:
    """Derive an op_id from an intent and the inputs that identify this instance of it.

    >>> make_op_id("trial.cancel", ["tr_01J..."], "duplicate")  # doctest: +SKIP
    'trial.cancel:3b0c9f...'

    The same intent and parts always give the same op_id, so a retry after a crash or a context
    reset is deduplicated by the server. Pass everything that distinguishes *this* request (the
    spec hash, the trial ids, the task and base version) and nothing that changes between retries
    (timestamps, random values).
    """
    if not _INTENT_RE.fullmatch(intent):
        raise InvalidRequest(f"bad op_id intent {intent!r}; use dotted lowercase like 'campaign.apply'")
    if not parts:
        raise InvalidRequest("make_op_id needs at least one part that identifies the request")
    key = digest_json(list(parts))[len(DIGEST_PREFIX) :][:OP_KEY_HEX_CHARS]
    return f"{intent}:{key}"


class OpIdInfo:
    """Result of :func:`check_op_id`."""

    __slots__ = ("intent", "key", "op_id", "warning")

    def __init__(self, op_id: str, intent: str | None, key: str, warning: str | None) -> None:
        self.op_id = op_id
        self.intent = intent
        self.key = key
        self.warning = warning

    def __repr__(self) -> str:
        return f"OpIdInfo(op_id={self.op_id!r}, intent={self.intent!r}, warning={self.warning!r})"


def check_op_id(op_id: str) -> OpIdInfo:
    """Validate an op_id. Raises :class:`InvalidRequest` if unusable.

    An op_id without an intent prefix is accepted but carries a ``warning`` that the server returns
    to the caller, because such ids are usually random and defeat deduplication.
    """
    if not isinstance(op_id, str) or not op_id:
        raise InvalidRequest(
            "op_id is required for every mutation",
            fix="pass op_id='<intent>:<hash of the inputs that identify the request>'",
        )
    m = _OP_ID_RE.fullmatch(op_id)
    if m:
        return OpIdInfo(op_id, m["intent"], m["key"], None)
    if _LOOSE_OP_ID_RE.fullmatch(op_id):
        return OpIdInfo(
            op_id,
            None,
            op_id,
            "op_id has no '<intent>:' prefix; derive it as '<intent>:<hash of the inputs that identify the "
            "request>' (e.g. 'trial.cancel:<hash>') so a retry sends the same op_id and dedupes",
        )
    raise InvalidRequest(
        f"malformed op_id {op_id!r}",
        op_id=op_id,
        fix="use '<intent>:<key>': the intent is lowercase words joined by '.', '_' or '-' (e.g. "
        "trial.cancel), the key 1-160 characters of A-Z a-z 0-9 . _ : @ / + = - (a hash of the inputs "
        "that identify the request; nacra.core.ids.make_op_id derives one)",
    )
