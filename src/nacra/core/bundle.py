"""Rollout bundle format ``nacra-bundle/1`` and the blob-store key layout.

Each attempt of a trial produces one bundle (an INFRA attempt that is retried keeps its own bundle):

* ``bundle.tar.zst``: a POSIX tar of the trial's output directory, compressed as *seekable* zstd
  (independent frames of at most ``frame_size`` uncompressed bytes plus a seek table), so any
  member can be read with a range GET without decompressing the whole archive. Members are sorted
  by path, with uid/gid 0, mode from the source and mtime 0 for reproducibility.
* ``index.json``: a :class:`BundleIndex` listing every file with its size, BLAKE3 digest and either
  its byte offset inside the *uncompressed* tar stream (``storage = "inline"``) or ``storage =
  "cas"`` when the file is stored once as a content-addressed blob (files of at least
  ``cas_threshold`` bytes; they are not present in the tar).
* ``result.json`` (the adapter :class:`~nacra.core.models.Outcome`) and, when the adapter produced
  one, ``trajectory.json`` are also stored as small separate blobs for fast catalog ingest.

Inside the tar the layout is::

    trial.json          Trial snapshot (spec, attempt, lease epoch, launched_by); never secrets
    facts.json          HostFacts snapshot taken when the lease was granted
    result.json         adapter Outcome
    classification.json adapter Classification
    adapter/            adapter stdout/stderr and the JSON-RPC transcript (scrubbed)
    output/             everything the adapter's ``collect`` placed in its output directory

Keys in the blob store (relative to the store root) are produced by the helpers below; nothing
else may invent key layouts.
"""

from __future__ import annotations

import posixpath
from datetime import datetime
from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import AfterValidator, Field, model_validator

from nacra.core.ids import DIGEST_PREFIX, is_digest
from nacra.core.types import Digest, NacraModel, OmitWhenUnset

__all__ = [
    "BUNDLE_FORMAT",
    "CAS_THRESHOLD_BYTES",
    "DEFAULT_FRAME_SIZE",
    "REFERENCE_TRAJECTORY_FORMAT",
    "RELEASE_NOTE_MARKERS",
    "SCRUB_WITHHELD_NOTE",
    "TRAJECTORY_FORMAT_PATTERN",
    "BundleEntry",
    "BundleIndex",
    "BundleRef",
    "EntryStorage",
    "ScrubFinding",
    "ScrubReport",
    "TrajectoryFormat",
    "UploadKind",
    "UploadObject",
    "UploadTarget",
    "bundle_key",
    "bundle_prefix",
    "cas_key",
    "index_key",
    "result_key",
    "trajectory_key",
    "validate_member_path",
]

BUNDLE_FORMAT = "nacra-bundle/1"
CAS_THRESHOLD_BYTES = 1 << 20  # 1 MiB
DEFAULT_FRAME_SIZE = 1 << 20  # 1 MiB of uncompressed data per zstd frame
SCRUB_WITHHELD_NOTE = "logs withheld: the scrubber found "
"""The note a worker appends to a release detail when its scan of the attempt's logs found something
(the :class:`ScrubFinding` rule names follow it, a credential's starting with ``canary:``)."""
RELEASE_NOTE_MARKERS = (SCRUB_WITHHELD_NOTE, "logs not kept: ", "(logs not kept: ")
"""How the notes a worker appends to a release detail (after ``"; "``) start: escaping and cutting
the detail keeps the last one whole (:func:`nacra.core.text.escape_bounded_note`)."""


def validate_member_path(path: str) -> str:
    """Bundle member paths are relative POSIX paths without ``..``, empty or absolute parts."""
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        raise ValueError(f"bad bundle member path {path!r}")
    norm = posixpath.normpath(path)
    if norm != path or norm == "." or norm.startswith("../") or norm == "..":
        raise ValueError(f"bundle member path must be normalized and relative: {path!r}")
    return path


def _check_digest(value: str) -> str:
    if not is_digest(value):
        raise ValueError(f"expected 'blake3:<64 hex>', got {value!r}")
    return value


MemberPath = Annotated[str, AfterValidator(validate_member_path)]


class EntryStorage(StrEnum):
    INLINE = "inline"  # inside bundle.tar.zst at ``offset``
    CAS = "cas"  # stored once under cas_key(digest)


class BundleEntry(NacraModel):
    path: MemberPath
    size: int = Field(ge=0)
    digest: Digest
    mode: int = 0o644
    storage: EntryStorage = EntryStorage.INLINE
    offset: int | None = Field(
        default=None, ge=0, description="byte offset of the member data in the uncompressed tar stream"
    )

    @model_validator(mode="after")
    def _offset_matches_storage(self) -> BundleEntry:
        if self.storage is EntryStorage.INLINE and self.offset is None:
            raise ValueError(f"inline entry {self.path!r} needs an offset")
        if self.storage is EntryStorage.CAS and self.offset is not None:
            raise ValueError(f"cas entry {self.path!r} must not have an offset")
        return self


class BundleIndex(NacraModel):
    format: Literal["nacra-bundle/1"] = BUNDLE_FORMAT
    trial: str
    attempt: int = Field(default=1, ge=1)
    created_at: datetime
    frame_size: int = Field(default=DEFAULT_FRAME_SIZE, gt=0)
    cas_threshold: int = Field(default=CAS_THRESHOLD_BYTES, gt=0)
    entries: list[BundleEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sorted_unique(self) -> BundleIndex:
        paths = [e.path for e in self.entries]
        if paths != sorted(paths):
            raise ValueError("bundle index entries must be sorted by path")
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate bundle member path")
        return self

    def find(self, path: str) -> BundleEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    @property
    def total_size(self) -> int:
        return sum(e.size for e in self.entries)

    @property
    def cas_digests(self) -> list[str]:
        return sorted({e.digest for e in self.entries if e.storage is EntryStorage.CAS})


TRAJECTORY_FORMAT_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._+/-]{0,63}$"
"""What a :data:`TrajectoryFormat` tag (or version) matches."""

TrajectoryFormat = Annotated[str, Field(pattern=TRAJECTORY_FORMAT_PATTERN)]
"""A trajectory format tag or its version, such as ``openai-messages`` and ``1`` (see
:data:`REFERENCE_TRAJECTORY_FORMAT`)."""

REFERENCE_TRAJECTORY_FORMAT = ("openai-messages", "1")
"""The optional reference trajectory format (``nacra/schemas/trajectory-openai-messages-1.json``):
OpenAI chat messages plus per-step action, observation and reward. Adapters may use any tag."""


class BundleRef(OmitWhenUnset, NacraModel):
    """What a worker reports on commit and what a Trial records once committed.

    ``trajectory_format`` / ``trajectory_format_version``: the tag the adapter gave the bundle's
    trajectory (``CollectResult.trajectory_format``), so exporters and trainers dispatch on it
    instead of guessing; a tag, not a schema the core checks. Left out while unset."""

    OMIT_WHEN_UNSET: ClassVar[frozenset[str]] = frozenset({"trajectory_format", "trajectory_format_version"})

    trial: str
    attempt: int = Field(default=1, ge=1)
    key: str  # bundle_key(trial, attempt)
    digest: Digest  # of bundle.tar.zst bytes
    size: int = Field(ge=0)
    index_digest: Digest  # of index.json bytes
    entries: int = Field(ge=0)
    cas: list[Digest] = Field(default_factory=list)  # digests of CAS blobs the index references
    trajectory_format: TrajectoryFormat | None = None
    trajectory_format_version: TrajectoryFormat | None = None


# ------------------------------------------------------------------------------- scrub reports


class ScrubFinding(NacraModel):
    """One hit of the secret scrubber. Never contains the matched value."""

    path: str
    rule: str  # "canary:<name>:raw|base64|json" or "regex:<name>"
    offset: int | None = None


class ScrubReport(NacraModel):
    clean: bool
    findings: list[ScrubFinding] = Field(default_factory=list)
    scanned_files: int = 0
    scanned_bytes: int = 0
    excluded: list[str] = Field(default_factory=list)  # paths skipped (declared credential paths)

    @model_validator(mode="after")
    def _clean_iff_no_findings(self) -> ScrubReport:
        if self.clean == bool(self.findings):
            raise ValueError("clean must be true exactly when there are no findings")
        return self


# ------------------------------------------------------------------------------------- uploads


class UploadKind(StrEnum):
    BUNDLE = "bundle"
    INDEX = "index"
    RESULT = "result"
    TRAJECTORY = "trajectory"
    CAS = "cas"


class UploadObject(NacraModel):
    kind: UploadKind
    digest: Digest
    size: int = Field(ge=0)


class UploadTarget(NacraModel):
    """Where to PUT one object. ``exists`` means the store already has it (skip the upload)."""

    kind: UploadKind
    digest: Digest
    key: str
    exists: bool = False
    method: Literal["PUT"] = "PUT"
    url: str | None = None  # presigned backend URL or nacrad's /v1/uploads/{token}
    headers: dict[str, str] = Field(default_factory=dict)
    expires_at: datetime | None = None


# ---------------------------------------------------------------------------------- key layout


def bundle_prefix(trial: str, attempt: int = 1) -> str:
    """``bundles/<trial>/a<attempt>/``."""
    if "/" in trial or not trial:
        raise ValueError(f"bad trial id {trial!r}")
    if attempt < 1:
        raise ValueError("attempts start at 1")
    return f"bundles/{trial}/a{attempt}/"


def bundle_key(trial: str, attempt: int = 1) -> str:
    return bundle_prefix(trial, attempt) + "bundle.tar.zst"


def index_key(trial: str, attempt: int = 1) -> str:
    return bundle_prefix(trial, attempt) + "index.json"


def result_key(trial: str, attempt: int = 1) -> str:
    return bundle_prefix(trial, attempt) + "result.json"


def trajectory_key(trial: str, attempt: int = 1) -> str:
    return bundle_prefix(trial, attempt) + "trajectory.json"


def cas_key(digest: str) -> str:
    """``cas/blake3/ab/cd/<hex>`` for ``blake3:abcd...``."""
    _check_digest(digest)
    hexpart = digest[len(DIGEST_PREFIX) :]
    return f"cas/blake3/{hexpart[:2]}/{hexpart[2:4]}/{hexpart}"
