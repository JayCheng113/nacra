"""Build ``nacra-bundle/1`` bundles from a worker's trial directory.

:class:`SeekableBundleBuilder` packs the trial layout described in :mod:`nacra.core.bundle` into

* ``bundle.tar.zst``: a POSIX (pax) tar of every file below the CAS threshold, sorted by path, with
  uid/gid 0, mtime 0 and the source permission bits, compressed as seekable zstd with frames of at
  most ``frame_size`` uncompressed bytes (at most :data:`~nacra.store.seekable.MAX_FRAME_SIZE`),
  each with a zstd content checksum (so a range read detects a corrupted frame). The same input
  always yields the same bytes;
* ``index.json``: the :class:`~nacra.core.bundle.BundleIndex` (canonical JSON): path, size, BLAKE3
  digest, mode, and either the member's data offset in the uncompressed tar stream or
  ``storage = "cas"`` for files of at least ``cas_threshold`` bytes, which stay out of the tar and
  are uploaded once under :func:`~nacra.core.bundle.cas_key`;
* ``result.json`` (required at the top level of the trial directory; it must be a valid
  :class:`~nacra.core.models.Outcome`) and, when present and below the CAS threshold,
  ``trajectory.json`` as small separate objects.

Symlinks and special files are never followed or packed (they are reported in
:attr:`LocalBundle.skipped`), and the ``exclude`` globs (the adapter's credential paths) are applied
exactly like :class:`~nacra.store.scrub.CanaryScrubber` applies them. Scrub before you build: the
builder trusts that the directory is clean.
"""

from __future__ import annotations

import json
import os
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import pyzstd

from nacra.core.bundle import (
    CAS_THRESHOLD_BYTES,
    DEFAULT_FRAME_SIZE,
    BundleEntry,
    BundleIndex,
    BundleRef,
    EntryStorage,
    UploadKind,
    UploadObject,
    bundle_key,
    bundle_prefix,
)
from nacra.core.errors import InvalidRequest
from nacra.core.ids import canonical_json, digest_bytes, digest_file, new_hasher
from nacra.core.models import Outcome
from nacra.store._tree import (
    OutputChanged,
    StopCheck,
    TreeFile,
    check_stop,
    member_bound,
    open_nofollow,
    scan_tree,
)
from nacra.store.seekable import MAX_FRAME_SIZE, MIN_FRAME_SIZE

__all__ = [
    "BUNDLE_FILE",
    "INDEX_FILE",
    "RESULT_FILE",
    "TRAJECTORY_CANDIDATES",
    "TRAJECTORY_FILE",
    "TRIAL_FILE",
    "LocalBundle",
    "SeekableBundleBuilder",
]

BUNDLE_FILE = "bundle.tar.zst"
INDEX_FILE = "index.json"
RESULT_FILE = "result.json"
TRIAL_FILE = "trial.json"
TRAJECTORY_FILE = "trajectory.json"
TRAJECTORY_CANDIDATES = ("trajectory.json", "output/trajectory.json")
"""Member paths probed for a trajectory when ``build(trajectory=None)``."""

_SNAPSHOT_MAX = 4 << 20  # a trial.json larger than this is not a worker snapshot
_BLOCK = tarfile.BLOCKSIZE
_COPY_BUFSIZE = 1 << 20


@dataclass(frozen=True, slots=True)
class LocalBundle:
    """A built bundle on local disk (implements :class:`~nacra.core.interfaces.BuiltBundle`)."""

    index: BundleIndex
    bundle_path: Path
    index_path: Path
    result_path: Path
    trajectory_path: Path | None
    cas_files: dict[str, Path]  # digest -> source file of each CAS entry
    bundle_digest: str
    bundle_size: int
    index_digest: str
    index_size: int
    result_digest: str
    result_size: int
    trajectory_digest: str | None = None
    trajectory_size: int | None = None
    skipped: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (path, reason) not packed
    excluded: tuple[str, ...] = field(default_factory=tuple)  # paths matched by exclude globs

    def ref(self) -> BundleRef:
        """What the worker reports in ``commit_trial``."""
        return BundleRef(
            trial=self.index.trial,
            attempt=self.index.attempt,
            key=bundle_key(self.index.trial, self.index.attempt),
            digest=self.bundle_digest,
            size=self.bundle_size,
            index_digest=self.index_digest,
            entries=len(self.index.entries),
            cas=self.index.cas_digests,
        )

    def upload_objects(self) -> list[UploadObject]:
        """Every object to offer to ``upload_targets`` (bundle, index, result, trajectory, CAS)."""
        objects = [
            UploadObject(kind=UploadKind.BUNDLE, digest=self.bundle_digest, size=self.bundle_size),
            UploadObject(kind=UploadKind.INDEX, digest=self.index_digest, size=self.index_size),
            UploadObject(kind=UploadKind.RESULT, digest=self.result_digest, size=self.result_size),
        ]
        if self.trajectory_digest is not None and self.trajectory_size is not None:
            objects.append(
                UploadObject(
                    kind=UploadKind.TRAJECTORY, digest=self.trajectory_digest, size=self.trajectory_size
                )
            )
        sizes = {e.digest: e.size for e in self.index.entries if e.storage is EntryStorage.CAS}
        objects.extend(
            UploadObject(kind=UploadKind.CAS, digest=d, size=sizes[d]) for d in sorted(self.cas_files)
        )
        return objects

    def local_path(self, kind: UploadKind, digest: str) -> Path:
        """The local file that holds the object ``(kind, digest)``."""
        kind = UploadKind(kind)
        if kind is UploadKind.CAS:
            if digest not in self.cas_files:
                raise InvalidRequest(f"no CAS file with digest {digest}")
            return self.cas_files[digest]
        paths = {
            UploadKind.BUNDLE: (self.bundle_path, self.bundle_digest),
            UploadKind.INDEX: (self.index_path, self.index_digest),
            UploadKind.RESULT: (self.result_path, self.result_digest),
        }
        if self.trajectory_path is not None and self.trajectory_digest is not None:
            paths[UploadKind.TRAJECTORY] = (self.trajectory_path, self.trajectory_digest)
        if kind not in paths or paths[kind][1] != digest:
            raise InvalidRequest(f"no {kind.value} object with digest {digest}")
        return paths[kind][0]


class _CountingWriter:
    """File-like sink that forwards to the zstd writer and tracks the uncompressed offset."""

    def __init__(self, sink: BinaryIO) -> None:
        self._sink = sink
        self._pos = 0

    def write(self, data: bytes) -> int:
        self._sink.write(data)
        self._pos += len(data)
        return len(data)

    def tell(self) -> int:
        return self._pos

    def flush(self) -> None:
        return None


class _HashingReader:
    """Reads a file for tarfile while hashing exactly the bytes that go into the archive."""

    def __init__(self, raw: BinaryIO, should_stop: StopCheck | None = None) -> None:
        self._raw = raw
        self.hasher = new_hasher()
        self._should_stop = should_stop

    def read(self, size: int = -1) -> bytes:
        check_stop(self._should_stop)
        data = self._raw.read(size)
        self.hasher.update(data)
        return data


def _digest_member(member: TreeFile, should_stop: StopCheck | None) -> str:
    """Streaming digest of a CAS member's ``member.size`` bytes, asking ``should_stop`` every
    chunk. Never reads more than one byte past it: a member that holds more raises
    :class:`OutputChanged`, one that holds fewer :class:`InvalidRequest` (round 11, C03)."""
    hasher = new_hasher()
    left = member.size
    with os.fdopen(open_nofollow(member.abspath), "rb") as f:
        while left > 0 and (chunk := f.read(min(_COPY_BUFSIZE, left))):
            check_stop(should_stop)
            hasher.update(chunk)
            left -= len(chunk)
        if left > 0:
            raise InvalidRequest(f"{member.path} changed size while it was being bundled")
        if f.read(1):
            raise OutputChanged(member.path, f"more than its {member.size} bytes")
    return hasher.digest()


def _read_bounded(member: TreeFile) -> bytes:
    """All of ``member`` (``member.size`` bytes); :class:`OutputChanged` when it holds more."""
    with os.fdopen(open_nofollow(member.abspath), "rb") as f:
        data = f.read(member.size + 1)
    if len(data) > member.size:
        raise OutputChanged(member.path, f"more than its {member.size} bytes")
    return data


def _tarinfo(member: TreeFile) -> tarfile.TarInfo:
    info = tarfile.TarInfo(member.path)
    info.size = member.size
    info.mode = member.mode
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.type = tarfile.REGTYPE
    return info


def _padded(size: int) -> int:
    return -(-size // _BLOCK) * _BLOCK


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


class SeekableBundleBuilder:
    """Implements :class:`~nacra.core.interfaces.BundleBuilder`.

    ``level`` is the zstd compression level (``store.zstd_level`` in the config).
    """

    def __init__(self, *, level: int = 10) -> None:
        if not 1 <= level <= 22:
            raise InvalidRequest("zstd level must be between 1 and 22")
        self.level = level

    def build(
        self,
        trial: str,
        src_dir: Path,
        out_dir: Path,
        *,
        created_at: datetime,
        cas_threshold: int = CAS_THRESHOLD_BYTES,
        frame_size: int = DEFAULT_FRAME_SIZE,
        exclude: Sequence[str] = (),
        attempt: int | None = None,
        trajectory: str | None = None,
        should_stop: StopCheck | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> LocalBundle:
        """Pack ``src_dir`` into ``out_dir`` (created if missing; must not be inside ``src_dir``).

        ``attempt`` defaults to the ``attempt`` of the trial snapshot in ``src_dir/trial.json`` when
        that snapshot belongs to ``trial``, else 1. ``trajectory`` is the member path of the trajectory
        file, if any (for example ``"output/" + CollectResult.trajectory``); by default
        :data:`TRAJECTORY_CANDIDATES` are tried. Raises :class:`InvalidRequest` for a bad trial id or
        attempt, and a missing or invalid ``result.json``. ``should_stop`` is asked between members
        and every chunk read; once it returns true the build raises
        :class:`~nacra.core.interfaces.Stopped` (no bundle).

        No member is read past its size: ``sizes`` (path relative to ``src_dir`` -> size, the
        worker's stamp of the output it checked) when given, else the size the build's walk saw.
        A member that holds more, or is missing from ``sizes`` or has another size there, raises
        :class:`~nacra.core.interfaces.OutputChanged` (round 11, C03).
        """
        if cas_threshold <= 0 or frame_size <= 0:
            raise InvalidRequest("cas_threshold and frame_size must be positive")
        if frame_size > MAX_FRAME_SIZE:
            raise InvalidRequest(
                f"frame_size {frame_size} is larger than the {MAX_FRAME_SIZE} bytes the control plane "
                "accepts per zstd frame",
                fix=f"set store.frame_size in the worker's config.yaml to at most {MAX_FRAME_SIZE}",
            )
        if frame_size < MIN_FRAME_SIZE:
            raise InvalidRequest(
                f"frame_size {frame_size} is smaller than the {MIN_FRAME_SIZE} bytes the control plane "
                "accepts per zstd frame",
                fix=f"set store.frame_size in the worker's config.yaml to at least {MIN_FRAME_SIZE}",
            )
        src = Path(src_dir).absolute()
        out = Path(out_dir).absolute()
        if not src.is_dir():
            raise InvalidRequest(f"trial directory {src} does not exist")
        if out == src or _is_within(out, src):
            raise InvalidRequest("the bundle output directory must be outside the trial directory")

        tree = scan_tree(src, exclude)
        for member in [*tree.files, *tree.invalid]:  # before anything is read
            member_bound(member, src, sizes)
        by_path = {f.path: f for f in tree.files}
        if attempt is None:
            attempt = self._snapshot_attempt(by_path.get(TRIAL_FILE), trial)
        try:
            bundle_prefix(trial, attempt)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        out.mkdir(parents=True, exist_ok=True)
        result_member = by_path.get(RESULT_FILE)
        if result_member is None:
            raise InvalidRequest(f"{RESULT_FILE} is missing from the trial directory")
        result_bytes = _read_bounded(result_member)
        try:
            Outcome.model_validate_json(result_bytes)
        except ValueError as exc:
            raise InvalidRequest(f"{RESULT_FILE} is not a valid outcome: {exc}") from None

        bundle_path = out / BUNDLE_FILE
        entries, cas_files = self._write_tar(bundle_path, tree.files, cas_threshold, frame_size, should_stop)
        index = BundleIndex(
            trial=trial,
            attempt=attempt,
            created_at=created_at,
            frame_size=frame_size,
            cas_threshold=cas_threshold,
            entries=entries,
        )
        index_bytes = canonical_json(index)
        index_path = out / INDEX_FILE
        index_path.write_bytes(index_bytes)
        result_path = out / RESULT_FILE
        result_path.write_bytes(result_bytes)

        traj_path: Path | None = None
        traj_digest: str | None = None
        traj_size: int | None = None
        traj_member = self._find_trajectory(by_path, trajectory)
        if traj_member is not None and traj_member.size < cas_threshold:
            traj_path = out / TRAJECTORY_FILE
            traj_bytes = _read_bounded(traj_member)  # below cas_threshold: small
            traj_path.write_bytes(traj_bytes)
            traj_digest = digest_bytes(traj_bytes)
            traj_size = len(traj_bytes)
        else:
            stale = out / TRAJECTORY_FILE
            if stale.exists():
                stale.unlink()

        return LocalBundle(
            index=index,
            bundle_path=bundle_path,
            index_path=index_path,
            result_path=result_path,
            trajectory_path=traj_path,
            cas_files=cas_files,
            bundle_digest=digest_file(bundle_path),
            bundle_size=bundle_path.stat().st_size,
            index_digest=digest_bytes(index_bytes),
            index_size=len(index_bytes),
            result_digest=digest_bytes(result_bytes),
            result_size=len(result_bytes),
            trajectory_digest=traj_digest,
            trajectory_size=traj_size,
            skipped=tuple(tree.skipped) + tuple((f.path, "invalid member name") for f in tree.invalid),
            excluded=tuple(tree.excluded),
        )

    # ------------------------------------------------------------------------------ helpers
    @staticmethod
    def _snapshot_attempt(member: TreeFile | None, trial: str) -> int:
        """``attempt`` from the worker's ``trial.json`` snapshot of ``trial``; 1 when absent."""
        if member is None or member.size > _SNAPSHOT_MAX:
            return 1
        try:
            with os.fdopen(open_nofollow(member.abspath), "rb") as f:
                snapshot = json.loads(f.read(_SNAPSHOT_MAX + 1))
        except (OSError, ValueError):
            return 1
        if not isinstance(snapshot, dict) or snapshot.get("id") != trial:
            return 1
        value = snapshot.get("attempt")
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else 1

    @staticmethod
    def _find_trajectory(by_path: dict[str, TreeFile], trajectory: str | None) -> TreeFile | None:
        if trajectory is not None:
            member = by_path.get(trajectory)
            if member is None:
                raise InvalidRequest(f"trajectory {trajectory!r} is not a file in the trial directory")
            return member
        for candidate in TRAJECTORY_CANDIDATES:
            if candidate in by_path:
                return by_path[candidate]
        return None

    def _write_tar(
        self,
        bundle_path: Path,
        files: list[TreeFile],
        cas_threshold: int,
        frame_size: int,
        should_stop: StopCheck | None = None,
    ) -> tuple[list[BundleEntry], dict[str, Path]]:
        entries: list[BundleEntry] = []
        cas_files: dict[str, Path] = {}
        option = {pyzstd.CParameter.compressionLevel: self.level, pyzstd.CParameter.checksumFlag: 1}
        with pyzstd.SeekableZstdFile(
            bundle_path, "w", level_or_option=option, max_frame_content_size=frame_size
        ) as zf:
            sink = _CountingWriter(zf)  # type: ignore[arg-type]
            with tarfile.TarFile(
                fileobj=sink,  # type: ignore[arg-type]
                mode="w",
                format=tarfile.PAX_FORMAT,
                encoding="utf-8",
                errors="strict",
            ) as tar:
                tar.copybufsize = _COPY_BUFSIZE
                for member in files:
                    check_stop(should_stop)
                    if member.size >= cas_threshold:
                        digest = _digest_member(member, should_stop)
                        cas_files.setdefault(digest, member.abspath)
                        entries.append(
                            BundleEntry(
                                path=member.path,
                                size=member.size,
                                digest=digest,
                                mode=member.mode,
                                storage=EntryStorage.CAS,
                            )
                        )
                        continue
                    with os.fdopen(open_nofollow(member.abspath), "rb") as raw:
                        reader = _HashingReader(raw, should_stop)
                        try:
                            tar.addfile(_tarinfo(member), reader)  # type: ignore[arg-type]
                        except OSError as exc:
                            raise InvalidRequest(f"cannot bundle {member.path}: {exc}") from None
                    if reader.hasher.size != member.size:
                        raise InvalidRequest(f"{member.path} changed size while it was being bundled")
                    entries.append(
                        BundleEntry(
                            path=member.path,
                            size=member.size,
                            digest=reader.hasher.digest(),
                            mode=member.mode,
                            storage=EntryStorage.INLINE,
                            offset=tar.offset - _padded(member.size),
                        )
                    )
        return entries, cas_files
