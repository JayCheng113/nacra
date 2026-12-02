"""Helpers for the rollout write path: upload -> verify digest -> commit -> prune.

Server side (nacrad):

1. :func:`plan_upload_targets` answers ``upload_targets``: one :class:`UploadTarget` per offered
   object, keyed only by :mod:`nacra.core.bundle` helpers. CAS objects that the store already holds
   come back with ``exists=True`` (dedupe: the worker skips them). Others get a presigned ``PUT`` from
   the backend, or, when it cannot presign, the proxy URL the control plane hands in (its
   ``PUT /v1/uploads/{token}`` route). Workers never hold bucket credentials.
2. :func:`accept_upload` handles a proxied ``PUT``: it hashes the body *before* storing it and
   refuses a body whose digest differs from the target, so a bad upload never lands in the store.
3. Before recording ``trial.committed``, the control plane calls
   :meth:`~nacra.store.reader.StoreBundleReader.verify` on the worker's :class:`BundleRef`, which
   re-hashes every uploaded object (presigned uploads bypass step 2).

Worker side:

4. :func:`push_bundle` uploads every object of a :class:`~nacra.store.builder.LocalBundle` that its
   target does not mark ``exists`` (through a caller-supplied ``put``: a presigned URL or
   ``WorkerAPI.put_upload``).
5. After ``commit_trial`` returns, :func:`prune_spool` deletes the local trial directory, but only if
   the returned trial is ``committed`` with exactly this bundle; anything else keeps the spool and
   raises :class:`Conflict`.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import BinaryIO

from nacra.core.bundle import (
    BundleRef,
    UploadKind,
    UploadObject,
    UploadTarget,
    bundle_key,
    cas_key,
    index_key,
    result_key,
    trajectory_key,
)
from nacra.core.errors import Conflict, InvalidRequest, NotFound
from nacra.core.ids import new_hasher
from nacra.core.interfaces import BlobStore, BuiltBundle
from nacra.core.models import Trial, TrialState

__all__ = [
    "DEFAULT_UPLOAD_TTL_S",
    "ProxyUrl",
    "PushSummary",
    "UploadPut",
    "accept_upload",
    "object_key",
    "plan_upload_targets",
    "prune_spool",
    "push_bundle",
]

DEFAULT_UPLOAD_TTL_S = 900.0
_SPOOL_MEMORY = 8 << 20
_COPY = 1 << 20

ProxyUrl = Callable[[UploadObject, str], tuple[str, Mapping[str, str]]]
"""``proxy(object, key) -> (url, headers)`` for an upload through nacrad (``/v1/uploads/{token}``)."""

UploadPut = Callable[[UploadTarget, BinaryIO], None]
"""``put(target, stream)``: send one object to ``target.url`` (or ``WorkerAPI.put_upload``)."""


def object_key(trial: str, attempt: int, obj: UploadObject) -> str:
    """The store key of one upload object (the only place upload keys are derived)."""
    try:
        match obj.kind:
            case UploadKind.BUNDLE:
                return bundle_key(trial, attempt)
            case UploadKind.INDEX:
                return index_key(trial, attempt)
            case UploadKind.RESULT:
                return result_key(trial, attempt)
            case UploadKind.TRAJECTORY:
                return trajectory_key(trial, attempt)
            case UploadKind.CAS:
                return cas_key(obj.digest)
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from None
    raise InvalidRequest(f"unknown upload kind {obj.kind!r}")


def _check_objects(objects: Sequence[UploadObject]) -> None:
    counts: dict[UploadKind, int] = {}
    cas: set[str] = set()
    for obj in objects:
        counts[obj.kind] = counts.get(obj.kind, 0) + 1
        if obj.kind is UploadKind.CAS:
            if obj.digest in cas:
                raise InvalidRequest(f"CAS object {obj.digest} offered twice")
            cas.add(obj.digest)
    for kind in (UploadKind.BUNDLE, UploadKind.INDEX, UploadKind.RESULT):
        if counts.get(kind, 0) != 1:
            raise InvalidRequest(f"an upload needs exactly one {kind.value} object")
    if counts.get(UploadKind.TRAJECTORY, 0) > 1:
        raise InvalidRequest("an upload has at most one trajectory object")


def plan_upload_targets(
    store: BlobStore,
    trial: str,
    attempt: int,
    objects: Sequence[UploadObject],
    *,
    now: datetime,
    ttl_s: float = DEFAULT_UPLOAD_TTL_S,
    proxy: ProxyUrl | None = None,
) -> list[UploadTarget]:
    """Targets for ``WorkerAPI.upload_targets`` (same order as ``objects``).

    ``exists=True`` only for CAS blobs already stored with the offered size. Without a presign
    capability and without ``proxy`` the target has no ``url`` (in-process uploads).
    """
    _check_objects(objects)
    targets: list[UploadTarget] = []
    for obj in objects:
        key = object_key(trial, attempt, obj)
        exists = False
        if obj.kind is UploadKind.CAS:
            try:
                exists = store.size(key) == obj.size
            except NotFound:
                exists = False
        url: str | None = None
        headers: dict[str, str] = {}
        if not exists:
            presign = _presign(store, key, ttl_s, cas=obj.kind is UploadKind.CAS)
            if presign is not None:
                url, headers = presign[0], dict(presign[1])
            elif proxy is not None:
                proxied = proxy(obj, key)
                url, headers = proxied[0], dict(proxied[1])
        targets.append(
            UploadTarget(
                kind=obj.kind,
                digest=obj.digest,
                key=key,
                exists=exists,
                url=url,
                headers=headers,
                expires_at=now + timedelta(seconds=ttl_s) if url else None,
            )
        )
    return targets


def _presign(store: BlobStore, key: str, ttl_s: float, *, cas: bool) -> tuple[str, Mapping[str, str]] | None:
    if cas:
        try:
            return store.presign_put(key, ttl_s, if_not_exists=True)  # type: ignore[call-arg]
        except TypeError:
            pass  # a BlobStore without the optional keyword
    return store.presign_put(key, ttl_s)


def accept_upload(
    store: BlobStore, target: UploadTarget, data: bytes | BinaryIO, *, max_bytes: int | None = None
) -> int:
    """Store a proxied upload after checking its digest; returns its size.

    A CAS blob that is already stored is not rewritten. Raises :class:`Conflict` on a digest
    mismatch (nothing is stored) and :class:`InvalidRequest` when the body exceeds ``max_bytes``.
    """
    if isinstance(data, bytes | bytearray | memoryview):
        body = bytes(data)
        if max_bytes is not None and len(body) > max_bytes:
            raise InvalidRequest("upload exceeds the size limit", limit=max_bytes)
        digest = new_hasher().update(body).digest()
        _check_digest(target, digest)
        if not (target.kind is UploadKind.CAS and store.exists(target.key)):
            store.put(target.key, body)
        return len(body)
    with tempfile.SpooledTemporaryFile(max_size=_SPOOL_MEMORY) as spool:
        hasher = new_hasher()
        while chunk := data.read(_COPY):
            hasher.update(chunk)
            if max_bytes is not None and hasher.size > max_bytes:
                raise InvalidRequest("upload exceeds the size limit", limit=max_bytes)
            spool.write(chunk)
        _check_digest(target, hasher.digest())
        if not (target.kind is UploadKind.CAS and store.exists(target.key)):
            spool.seek(0)
            store.put(target.key, spool)  # type: ignore[arg-type]
        return hasher.size


def _check_digest(target: UploadTarget, digest: str) -> None:
    if digest != target.digest:
        raise Conflict(
            f"uploaded {target.kind.value} does not match its digest",
            key=target.key,
            current=digest,
            expected=target.digest,
        )


@dataclass(slots=True)
class PushSummary:
    uploaded: list[UploadTarget] = field(default_factory=list)
    skipped: list[UploadTarget] = field(default_factory=list)  # exists=True (CAS dedupe)
    uploaded_bytes: int = 0


def push_bundle(built: BuiltBundle, targets: Sequence[UploadTarget], put: UploadPut) -> PushSummary:
    """Upload every object of ``built`` whose target is not ``exists``.

    Every offered object must have exactly one target and no target may be unknown, otherwise
    :class:`Conflict` is raised before anything is sent.
    """
    offered = {(o.kind, o.digest): o for o in built.upload_objects()}
    by_object: dict[tuple[UploadKind, str], UploadTarget] = {}
    for target in targets:
        ident = (target.kind, target.digest)
        if ident not in offered:
            raise Conflict(f"upload target for an object that was not offered: {target.kind.value}")
        if ident in by_object:
            raise Conflict(f"two upload targets for the same {target.kind.value} object")
        by_object[ident] = target
    missing = [o for ident, o in offered.items() if ident not in by_object]
    if missing:
        raise Conflict(
            f"no upload target for {len(missing)} object(s)", kinds=[o.kind.value for o in missing]
        )
    summary = PushSummary()
    for ident, target in by_object.items():
        if target.exists:
            summary.skipped.append(target)
            continue
        path = _local_path(built, ident[0], ident[1])
        with open(path, "rb") as stream:
            put(target, stream)
        summary.uploaded.append(target)
        summary.uploaded_bytes += offered[ident].size
    return summary


def _local_path(built: BuiltBundle, kind: UploadKind, digest: str) -> Path:
    local_path = getattr(built, "local_path", None)
    if callable(local_path):
        return Path(local_path(kind, digest))
    if kind is UploadKind.CAS:
        return Path(built.cas_files[digest])
    paths = {
        UploadKind.BUNDLE: built.bundle_path,
        UploadKind.INDEX: built.index_path,
        UploadKind.RESULT: built.result_path,
        UploadKind.TRAJECTORY: built.trajectory_path,
    }
    path = paths.get(kind)
    if path is None:
        raise Conflict(f"no local file for the {kind.value} object")
    return Path(path)


def prune_spool(spool_dir: Path, *, ref: BundleRef, committed: Trial, keep: bool = False) -> bool:
    """Delete ``spool_dir`` once ``committed`` (what ``commit_trial`` returned) proves the server holds
    exactly ``ref``. Returns ``True`` if the directory was deleted, ``False`` when ``keep`` is set.

    Raises :class:`Conflict` (and deletes nothing) if the trial is not committed with this bundle,
    and :class:`InvalidRequest` if ``spool_dir`` does not look like this trial's spool directory
    (it must be an absolute, real directory with the trial id among its path parts).
    """
    if committed.id != ref.trial or committed.state is not TrialState.COMMITTED or committed.bundle is None:
        raise Conflict(
            "trial is not committed; keeping the spool",
            current=committed.state.value,
            expected=TrialState.COMMITTED.value,
            trial=ref.trial,
        )
    if (
        committed.bundle.digest != ref.digest
        or committed.bundle.attempt != ref.attempt
        or committed.bundle.index_digest != ref.index_digest
    ):
        raise Conflict(
            "the committed bundle is not the one in this spool; keeping it",
            current=committed.bundle.digest,
            expected=ref.digest,
            trial=ref.trial,
        )
    spool = Path(spool_dir)
    if not spool.is_absolute() or spool.is_symlink() or not spool.is_dir() or ref.trial not in spool.parts:
        raise InvalidRequest(f"refusing to prune {spool}: not this trial's spool directory")
    if keep:
        return False
    shutil.rmtree(spool)
    return True
