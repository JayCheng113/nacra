"""Blob-store tiers on Apache OpenDAL.

Every tier in ``config.yaml`` (``store.tiers``) is one :class:`OpenDalBlobStore`: an OpenDAL scheme
plus its non-secret options. With no tiers configured, Nacra uses one filesystem hot tier at
``<home>/store``. Bundles, indexes, results and CAS blobs go to the hot tier; keys come only from
the helpers in :mod:`nacra.core.bundle`.

Credentials never go in ``config.yaml``. Each backend reads its standard credential chain (for
S3-compatible stores: ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` / ``AWS_SESSION_TOKEN`` or
the shared AWS config files). For options that OpenDAL only accepts directly, name an environment
variable instead of a value: ``<option>_env: VAR`` passes ``$VAR`` as ``<option>`` when the tier is
opened. Secret-looking option keys with literal values are rejected.

Examples (``config.yaml``)::

    store:
      tiers:
        - name: local                     # the default when no tiers are listed
          scheme: fs
          role: hot
          options: {root: store}          # relative to the Nacra home
        - name: bucket
          scheme: s3                      # AWS S3, MinIO, R2, B2, ... (path-style by default)
          role: hot
          options:
            bucket: rollouts
            region: us-east-1
            endpoint: https://s3.example.org
            root: /nacra
        - name: drive                     # cold tier only
          scheme: gdrive
          role: cold
          options: {root: /nacra-cold, refresh_token_env: GDRIVE_REFRESH_TOKEN,
                    client_id_env: GDRIVE_CLIENT_ID, client_secret_env: GDRIVE_CLIENT_SECRET}
        - name: dbx                       # cold tier only
          scheme: dropbox
          role: cold
          options: {root: /nacra-cold, refresh_token_env: DROPBOX_REFRESH_TOKEN,
                    client_id_env: DROPBOX_CLIENT_ID, client_secret_env: DROPBOX_CLIENT_SECRET}
        - name: nas                       # cold tier only; needs an OpenDAL build with sftp
          scheme: sftp
          role: cold
          options: {endpoint: "ssh://nas.example.org:22", user: nacra, key: ~/.ssh/nacra_nas,
                    root: /srv/nacra-cold}

Consumer drives and SFTP (:data:`COLD_TIER_SCHEMES`) have tight rate and file-count limits, so they
may only be ``role: cold``; they are meant to receive large roll-up packs (a later release), never
one object per trial.

The control plane uses every tier through :class:`TieredBlobStore`: new objects go to the first
``role: hot`` tier, reads try it first and then the other hot and warm tiers in order (so changing
the hot tier keeps older bundles readable while the old tier stays listed, for example as
``role: warm``), and each tier is probed once at start-up. A read moves on to the next tier when a
tier does not have the object *or* cannot answer, so an outage of the hot tier keeps bundles on
healthy warm tiers readable; a tier whose call stalled is skipped by reads (asked only when no other
tier has the object, one read at a time) until it answers again.

The filesystem backend writes through a temporary directory inside its root (``.nacra-tmp``):
Nacra writes each object to a file of its own there, syncs it and renames it into place, so a
reader never sees a half-written object, and a write that fails (a full disk, a file-size limit)
removes its file at once. Only a write cut off by a crash leaves its partial file there; files in
it not modified for :data:`FS_TMP_MAX_AGE_S` are removed when the tier opens and by the daemon's
hourly maintenance (:meth:`OpenDalBlobStore.clean_tmp`). A full disk or quota is ``Unavailable``
with ``reason: disk_full`` (``file_too_large`` for a file-size limit, ``permission`` for a root or
temporary directory nacrad cannot write, ``not_a_file`` for a directory or file in the way of the
key), with ``errno`` and a ``fix`` naming the root.

Every operation of a tier is bounded by ``timeout_s`` (default 60 s per call and per I/O chunk;
``null`` disables it; an fs tier's writes are local system calls, not bounded). A backend that
fails or stalls raises :class:`Unavailable`
(``component="blobs"``, HTTP 503) naming the tier, never a generic internal error, and
:meth:`OpenDalBlobStore.health` reports the outcome of the tier's last operation.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import logging
import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

import opendal

from nacra.core.clock import format_ts
from nacra.core.config import NacraConfig, StoreTier
from nacra.core.errors import InvalidRequest, NacraError, NotFound, Unavailable

__all__ = [
    "COLD_TIER_SCHEMES",
    "FS_TMP_DIR",
    "ObjectStat",
    "OpenDalBlobStore",
    "TieredBlobStore",
    "check_key",
    "hot_store",
    "open_stores",
    "open_tier",
    "open_tiered",
    "resolve_tier_options",
]

COLD_TIER_SCHEMES = frozenset({"gdrive", "dropbox", "onedrive", "sftp"})
"""Schemes that are only allowed as ``role: cold``."""

FS_TMP_DIR = ".nacra-tmp"
"""Directory (inside an fs root) used for atomic writes; never listed."""

FS_TMP_MAX_AGE_S = 3600.0
"""A file in :data:`FS_TMP_DIR` not modified for this long belongs to no running write (a running
write modifies its file with every chunk, and a failed one removes it) and is removed: a crash left
it."""

_FS_FULL = {errno.ENOSPC: "disk_full", errno.EDQUOT: "disk_full", errno.EFBIG: "file_too_large"}
"""``OSError`` numbers of a write the file system cannot take, with the ``reason`` reported."""
_FS_SETUP = {
    errno.EACCES: "permission",
    errno.EPERM: "permission",
    errno.EROFS: "permission",
    errno.EISDIR: "not_a_file",
    errno.ENOTDIR: "not_a_file",
}
"""``OSError`` numbers of a write that the tier's set-up refuses until its owner fixes it (the
permissions of the root, or something in the way of the key), with the ``reason`` reported."""

_WRITE_CHUNK = 8 << 20  # streaming writes; >= the 5 MiB minimum part size of S3 multipart uploads
_READ_CHUNK = 8 << 20

_SECRET_KEY_RE = re.compile(
    r"(secret|token|password|passwd|credential|private_key|account_key|sas|session|access_key)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(r"^(sk-|sk_|ya29\.|ghp_|github_pat_|xox[abposr]-|AKIA|ASIA|1//0)")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")

_DAL_ERRORS: tuple[type[BaseException], ...] = tuple(
    obj
    for name in dir(opendal.exceptions)
    if isinstance(obj := getattr(opendal.exceptions, name), type) and issubclass(obj, Exception)
)

T = TypeVar("T")


def check_key(key: str) -> str:
    """Object keys are relative POSIX paths without empty, ``.`` or ``..`` segments."""
    if not isinstance(key, str) or not key or key.startswith("/") or key.endswith("/"):
        raise InvalidRequest(f"bad blob key {key!r}")
    if "\\" in key or "\x00" in key:
        raise InvalidRequest(f"bad blob key {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise InvalidRequest(f"bad blob key {key!r}")
    if key.split("/", 1)[0] == FS_TMP_DIR:
        raise InvalidRequest(f"blob key {key!r} uses the reserved {FS_TMP_DIR}/ prefix")
    return key


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0][:300] if text else type(exc).__name__


def _range_error(exc: BaseException) -> bool:
    """Whether a failed ranged read says the range does not fit the object: OpenDAL's
    ``RangeNotSatisfied`` (fs, memory, an HTTP 416), or another permanent error (S3 answers a
    range that runs past the end with fewer bytes). Never a temporary error (a timeout)."""
    if isinstance(exc, opendal.exceptions.RangeNotSatisfied):
        return True
    if isinstance(exc, opendal.exceptions.NotFound | opendal.exceptions.PermissionDenied):
        return False
    return "(permanent)" in _first_line(exc)


class _LoopThread:
    """One background asyncio loop for the async-only OpenDAL calls (list, presign).

    OpenDAL's blocking lister holds the GIL while it waits for the backend, which would freeze
    every other thread of nacrad during an S3 listing; the async API releases it.
    """

    _lock = threading.Lock()
    _loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def run(cls, factory: Callable[[], Coroutine[Any, Any, T]], timeout: float | None = 300) -> T:
        with cls._lock:
            if cls._loop is None or cls._loop.is_closed():
                loop = asyncio.new_event_loop()
                thread = threading.Thread(target=loop.run_forever, name="nacra-store-io", daemon=True)
                thread.start()
                cls._loop = loop
            loop = cls._loop
        future = asyncio.run_coroutine_threadsafe(factory(), loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise


_WRITE_OPS = frozenset({"put", "delete", "move"})
"""Operations whose outcome :meth:`OpenDalBlobStore.health` keeps apart from reads (see there)."""


class OpenDalBlobStore:
    """A :class:`~nacra.core.interfaces.BlobStore` over one OpenDAL operator.

    ``options`` must already be resolved (see :func:`resolve_tier_options`); they are passed to
    ``opendal.Operator(scheme, **options)`` and never logged.
    """

    def __init__(
        self,
        name: str,
        scheme: str,
        options: Mapping[str, str],
        *,
        role: str = "hot",
        timeout_s: float | None = None,
    ) -> None:
        self.name = name
        self.scheme = scheme
        self.role = role
        self.timeout_s = timeout_s if timeout_s and timeout_s > 0 else None
        self._health_lock = threading.Lock()
        self._last_ok: float | None = None
        self._last_error: tuple[float, str, str | None] | None = None  # (when, message, fix)
        # the last write's outcome (put, delete, move): (when, message, fix), message None when it
        # worked; reads that work do not clear a failed write (a tier can answer reads and refuse writes)
        self._last_write: tuple[float, str | None, str | None] | None = None
        opts = dict(options)
        if scheme == "fs":
            root = opts.get("root")
            if not root:
                raise InvalidRequest(f"store tier {name!r}: the fs scheme needs an absolute 'root'")
            root_path = Path(root).expanduser()
            if not root_path.is_absolute():
                raise InvalidRequest(f"store tier {name!r}: fs root must be absolute, got {root!r}")
            root_path.mkdir(mode=0o700, parents=True, exist_ok=True)
            opts["root"] = str(root_path)
            opts.setdefault("atomic_write_dir", str(root_path / FS_TMP_DIR))
            self._tmp_dir: Path | None = Path(opts["atomic_write_dir"])
            self._fs_root: Path | None = root_path
        else:
            self._tmp_dir = None
            self._fs_root = None
        try:
            self._op = opendal.Operator(scheme, **opts)
            if self.timeout_s is not None:
                self._op = self._op.layer(
                    opendal.layers.TimeoutLayer(timeout=self.timeout_s, io_timeout=self.timeout_s)
                )
        except _DAL_ERRORS as exc:
            raise InvalidRequest(
                f"store tier {name!r}: cannot open OpenDAL scheme {scheme!r}: {_first_line(exc)}"
            ) from None
        self._aop: opendal.AsyncOperator | None = None
        self._caps = self._op.capability()
        self.clean_tmp()

    def clean_tmp(self, max_age_s: float = FS_TMP_MAX_AGE_S) -> tuple[int, int]:
        """Remove partial writes a crash left in an fs tier's temporary directory: files not
        modified for ``max_age_s``. Returns ``(files, bytes)`` removed. Never raises."""
        if self._tmp_dir is None or not self._tmp_dir.is_dir():
            return 0, 0
        cutoff = time.time() - max_age_s
        files = size = 0
        for dirpath, dirnames, filenames in os.walk(self._tmp_dir, topdown=False):
            for name in filenames:
                path = os.path.join(dirpath, name)
                try:
                    st = os.lstat(path)
                    if st.st_mtime < cutoff:
                        os.unlink(path)
                        files, size = files + 1, size + st.st_size
                except OSError:
                    continue
            for name in dirnames:
                path = os.path.join(dirpath, name)
                try:
                    if os.lstat(path).st_mtime < cutoff:
                        os.rmdir(path)  # only when empty
                except OSError:
                    continue
        if files:
            log.warning(
                "store tier %s: removed %d partial write(s) (%d bytes) a crash left in %s",
                self.name,
                files,
                size,
                FS_TMP_DIR,
            )
        return files, size

    def __repr__(self) -> str:
        return f"OpenDalBlobStore(name={self.name!r}, scheme={self.scheme!r}, role={self.role!r})"

    # ----------------------------------------------------------------------------- internals
    @contextmanager
    def _errors(self, op: str, key: str, *, io: bool = True) -> Iterator[None]:
        """Map OpenDAL errors to ``NotFound``/``Unavailable`` and record the tier's health. ``io``:
        whether the operation reached the backend; one that did not (presigning signs locally) never
        marks the tier healthy."""
        write = op in _WRITE_OPS
        try:
            yield
        except opendal.exceptions.NotFound:
            if io:
                self._mark(None)  # the backend answered (a write's outcome stays as it was)
            raise NotFound("blob", key, store=self.name) from None
        except (*_DAL_ERRORS, concurrent.futures.TimeoutError) as exc:
            reason = "timed out" if isinstance(exc, concurrent.futures.TimeoutError) else _first_line(exc)
            message = f"blob store {self.name!r}: {op} {key!r} failed: {type(exc).__name__}: {reason}"
            fix = (
                f"retry (the backend of {self.name!r} may be down or slow for now); `nacra store "
                "tiers` shows whether each tier answers"
            )
            self._mark(message, write=write, fix=fix)
            raise Unavailable("blobs", message, store=self.name, key=key, fix=fix) from None
        if io:
            self._mark(None, write=write)

    def _mark(self, error: str | None, *, write: bool = False, fix: str | None = None) -> None:
        with self._health_lock:
            now = time.time()
            if error is None:
                self._last_ok = now
            else:
                self._last_error = (now, error, fix)
            if write:
                self._last_write = (now, error, fix)

    def health(self) -> dict[str, Any]:
        """``{name, scheme, role, ok, error, fix, since, write_failed}``: ``ok`` is false when the
        tier's most recent operation failed, or its most recent write did (a tier can answer reads
        and stats while it refuses every write: a read-only directory, a bucket policy), until a
        write works again; ``error`` and ``fix`` say how and what to do, ``since`` (Unix time) when
        it failed, ``write_failed`` whether it is the write. No I/O is done."""
        with self._health_lock:
            ok_at, err, last_write = self._last_ok, self._last_error, self._last_write
        failing = err if err is not None and (ok_at is None or err[0] > ok_at) else None
        wrote = last_write if last_write is not None and last_write[1] is not None else None
        shown = wrote if wrote is not None and (failing is None or wrote[0] >= failing[0]) else failing
        return {
            "name": self.name,
            "scheme": self.scheme,
            "role": self.role,
            "ok": shown is None,
            "error": shown[1] if shown is not None else None,
            "fix": shown[2] if shown is not None else None,
            "since": shown[0] if shown is not None else None,
            "write_failed": wrote is not None,
        }

    def _run(self, factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
        return _LoopThread.run(factory, self.timeout_s or 300)

    def _async(self) -> opendal.AsyncOperator:
        if self._aop is None:
            self._aop = self._op.to_async_operator()
        return self._aop

    # ------------------------------------------------------------------------------ protocol
    def put(self, key: str, data: bytes | BinaryIO) -> None:
        check_key(key)
        if self._fs_root is not None and self._tmp_dir is not None:
            self._fs_put(key, data, self._fs_root, self._tmp_dir)
            return
        with self._errors("put", key):
            if isinstance(data, bytes | bytearray | memoryview):
                self._op.write(key, bytes(data))
                return
            first = data.read(_WRITE_CHUNK)
            nxt = data.read(_WRITE_CHUNK) if len(first) == _WRITE_CHUNK else b""
            if not nxt:
                self._op.write(key, first)
                return
            with self._op.open(key, "wb", chunk=_WRITE_CHUNK) as out:
                out.write(first)
                out.write(nxt)
                while chunk := data.read(_WRITE_CHUNK):
                    out.write(chunk)

    def _fs_put(self, key: str, data: bytes | BinaryIO, root: Path, tmp_dir: Path) -> None:
        """An fs tier's write: a file of its own in :data:`FS_TMP_DIR` (``O_EXCL``), synced and
        renamed onto ``root/key`` (the directory synced too), and removed on any failure, so a failed
        write leaves nothing behind (OpenDAL's atomic writer leaves its temporary file)."""
        dest = root / key
        tmp: Path | None = None
        try:
            tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = -1
            while fd < 0:
                tmp = tmp_dir / f"{dest.name[:64]}.{secrets.token_hex(8)}"
                try:
                    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o666)
                except FileExistsError:
                    continue
                except OSError:
                    tmp = None  # nothing was created
                    raise
            assert tmp is not None
            with os.fdopen(fd, "wb") as out:
                if isinstance(data, bytes | bytearray | memoryview):
                    out.write(data)
                else:
                    while chunk := data.read(_WRITE_CHUNK):
                        out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dest)
            tmp = None
            _fsync_dir(dest.parent)
        except OSError as exc:
            raise self._fs_error(exc, key, root) from None
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    log.warning("store tier %s: cannot remove the partial write %s", self.name, tmp)
        self._mark(None, write=True)

    def _fs_error(self, exc: OSError, key: str, root: Path) -> Unavailable:
        """The ``Unavailable`` of an fs tier's failed write: a ``reason`` and a ``fix`` naming the
        root for a full disk or quota (``disk_full``), a file-size limit (``file_too_large``),
        permissions (``permission``: ``EACCES``, ``EPERM``, ``EROFS``) and a directory or file in
        the way of the key (``not_a_file``: ``EISDIR``, ``ENOTDIR``); every one names the errno."""
        number = exc.errno or 0
        message = f"blob store {self.name!r}: put {key!r} failed: {exc.strerror or type(exc).__name__}"
        details: dict[str, Any] = {"store": self.name, "key": key}
        if name := errno.errorcode.get(number):
            details["errno"] = name
        reason = _FS_FULL.get(number) or _FS_SETUP.get(number)
        if reason is not None:
            details["reason"] = reason
        if reason == "disk_full":
            details["fix"] = f"free space (or raise the quota) under {root}; uploads are retried"
        elif reason == "file_too_large":
            details["fix"] = (
                f"raise nacrad's file-size limit (ulimit -f) or use a file system under {root} "
                "that takes files this large; uploads are retried"
            )
        elif reason == "permission":
            details["fix"] = (
                f"make {root} and {root / FS_TMP_DIR} writable by nacrad's user (remount a read-only "
                "file system read-write); uploads are retried"
            )
        elif reason == "not_a_file":
            details["fix"] = (
                f"remove what is in the way of {key!r} under {root} (a directory at the key, or a "
                "file where one of its directories should be); uploads are retried"
            )
        else:
            details["fix"] = (
                f"check the file system under {root} ({name or 'error'}: {exc.strerror or 'unknown'}); "
                "uploads are retried"
            )
        self._mark(message, write=True, fix=details["fix"])
        return Unavailable("blobs", message, **details)

    def put_file(self, key: str, path: Path) -> None:
        with open(path, "rb") as f:
            self.put(key, f)

    def get(self, key: str) -> bytes:
        check_key(key)
        with self._errors("get", key):
            return bytes(self._op.read(key))

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        """Up to ``length`` bytes at ``offset``; shorter at the end of the object, ``b""`` past it."""
        check_key(key)
        if offset < 0 or length < 0:
            raise InvalidRequest("offset and length must be non-negative")
        if length == 0:
            return b""
        with self._errors("get_range", key):
            try:
                return bytes(self._op.read(key, offset=offset, size=length))
            except _DAL_ERRORS as exc:
                if not _range_error(exc):  # a timeout, a 5xx, NotFound: a second call cannot help
                    raise
                # The range runs past the end of the object (most backends refuse it, S3 sends
                # fewer bytes): clamp and read once more.
                size = self._op.stat(key).content_length
                if offset >= size:
                    return b""
                if offset + length <= size:
                    raise
                return bytes(self._op.read(key, offset=offset, size=size - offset))

    def exists(self, key: str) -> bool:
        check_key(key)
        with self._errors("exists", key):
            return bool(self._op.exists(key))

    def size(self, key: str) -> int:
        return self.stat(key).size

    def stat(self, key: str) -> ObjectStat:
        """Size and fingerprint (see :meth:`fingerprint`) from one metadata request."""
        check_key(key)
        with self._errors("stat", key):
            meta = self._op.stat(key)
            if meta.is_dir:
                raise opendal.exceptions.NotFound(key)
        stamp = None
        if meta.etag is not None or meta.version is not None or meta.last_modified is not None:
            stamp = f"{meta.content_length}:{meta.etag}:{meta.version}:{meta.last_modified}"
        return ObjectStat(int(meta.content_length), stamp, self)

    def delete(self, key: str) -> None:
        check_key(key)
        with self._errors("delete", key):
            self._op.delete(key)

    def list(self, prefix: str) -> Iterator[str]:
        """Keys starting with ``prefix`` (a plain string prefix), in lexicographic order."""
        if prefix.startswith("/") or ".." in prefix.split("/"):
            raise InvalidRequest(f"bad list prefix {prefix!r}")
        directory = prefix[: prefix.rfind("/") + 1] if "/" in prefix else ""
        aop = self._async()

        async def collect() -> list[str]:
            keys: list[str] = []
            lister = await aop.list(directory, recursive=True)
            async for entry in lister:
                path = entry.path
                if path.endswith("/") or not path.startswith(prefix):
                    continue
                if path.split("/", 1)[0] == FS_TMP_DIR:
                    continue
                keys.append(path)
            return keys

        with self._errors("list", prefix or "/"):
            try:
                keys = self._run(collect)
            except opendal.exceptions.NotFound:
                keys = []
        return iter(sorted(keys))

    def presign_put(
        self, key: str, ttl_s: float, *, if_not_exists: bool = False
    ) -> tuple[str, dict[str, str]] | None:
        """A presigned ``PUT`` for ``key`` valid for ``ttl_s`` seconds, or ``None`` when the backend
        cannot presign (the upload then goes through nacrad). ``if_not_exists`` makes the signed
        request fail if the object already exists, where the backend supports it."""
        check_key(key)
        if not self._caps.presign_write:
            return None
        aop = self._async()
        guard = bool(if_not_exists and self._caps.write_with_if_not_exists)
        expire = max(1, int(ttl_s))

        async def sign() -> Any:
            if guard:
                return await aop.presign_write(key, expire, if_not_exists=True)
            return await aop.presign_write(key, expire)

        with self._errors("presign", key, io=False):  # signing is local: it says nothing of health
            req = self._run(sign)
        if str(req.method).upper() != "PUT":
            return None
        return str(req.url), {str(k): str(v) for k, v in dict(req.headers).items()}

    # ----------------------------------------------------------------------------- extras
    def fingerprint(self, key: str) -> str | None:
        """A string that changes whenever the object is rewritten (size, etag, version and
        modification time), or ``None`` when the backend reports none of the last three."""
        return self.stat(key).fingerprint

    def move(self, src: str, dst: str) -> None:
        """Move an object to another key (rename, copy + delete, or a streamed copy)."""
        check_key(src)
        check_key(dst)
        with self._errors("move", src):
            if self._caps.rename:
                self._op.rename(src, dst)
                return
            if self._caps.copy:
                self._op.copy(src, dst)
                self._op.delete(src)
                return
        size = self.size(src)

        class _Stream:
            def __init__(self, chunks: Iterator[bytes]) -> None:
                self._chunks, self._buf = chunks, b""

            def read(self, n: int = -1) -> bytes:
                while n < 0 or len(self._buf) < n:
                    nxt = next(self._chunks, None)
                    if nxt is None:
                        break
                    self._buf += nxt
                out, self._buf = (self._buf, b"") if n < 0 else (self._buf[:n], self._buf[n:])
                return out

        self.put(dst, _Stream(self.iter_chunks(src)) if size else b"")  # type: ignore[arg-type]
        self.delete(src)

    def iter_chunks(
        self, key: str, chunk_size: int = _READ_CHUNK, *, stat: ObjectStat | None = None
    ) -> Iterator[bytes]:
        """Stream an object in ``chunk_size`` pieces (used to re-hash large objects); ``stat``, when
        the caller has it, saves the metadata request."""
        size = self.size(key) if stat is None else stat.size
        offset = 0
        while offset < size:
            chunk = self.get_range(key, offset, min(chunk_size, size - offset))
            if not chunk:
                break
            yield chunk
            offset += len(chunk)


# ------------------------------------------------------------------------------------ tiers


def resolve_tier_options(
    tier: StoreTier, *, home: Path | None = None, env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Validate a tier's options and resolve ``<option>_env`` indirections.

    * secret-looking keys (``secret_access_key``, ``refresh_token``, ``password``, ...) with literal
      values are refused: put the value in the environment and use ``<option>_env: VAR``;
    * ``<option>_env: VAR`` becomes ``<option>: $VAR`` (a missing variable is an error that names the
      variable, never a value);
    * a relative fs ``root`` is resolved against ``home``.
    """
    env = os.environ if env is None else env
    if tier.scheme in COLD_TIER_SCHEMES and tier.role != "cold":
        raise InvalidRequest(
            f"store tier {tier.name!r}: scheme {tier.scheme!r} is rate- and file-count-limited and may "
            f"only be used as role: cold",
            tier=tier.name,
        )
    resolved: dict[str, str] = {}
    for key, value in tier.options.items():
        if key.endswith("_env"):
            target = key[: -len("_env")]
            if not target or not _ENV_NAME_RE.fullmatch(str(value)):
                raise InvalidRequest(f"store tier {tier.name!r}: {key} must name an environment variable")
            if str(value) not in env:
                raise InvalidRequest(
                    f"store tier {tier.name!r}: environment variable {value} "
                    f"(for option {target}) is not set",
                    tier=tier.name,
                    variable=str(value),
                )
            resolved[target] = env[str(value)]
            continue
        if _SECRET_KEY_RE.search(key) and not key.endswith(("_path", "_file")):
            raise InvalidRequest(
                f"store tier {tier.name!r}: option {key!r} looks like a credential; keep it out of "
                f"config.yaml and use '{key}_env: <ENV VAR>' or the backend's standard credential chain",
                tier=tier.name,
                option=key,
            )
        if _SECRET_VALUE_RE.match(str(value)):
            raise InvalidRequest(
                f"store tier {tier.name!r}: the value of option {key!r} looks like a credential",
                tier=tier.name,
                option=key,
            )
        resolved[key] = str(value)
    if tier.scheme == "fs":
        root = Path(resolved.get("root", "store")).expanduser()
        if not root.is_absolute():
            if home is None:
                raise InvalidRequest(f"store tier {tier.name!r}: relative fs root needs a home directory")
            root = home / root
        resolved["root"] = str(root)
    if tier.scheme == "sftp" and "key" in resolved:
        resolved["key"] = str(Path(resolved["key"]).expanduser())
    return resolved


def open_tier(
    tier: StoreTier, *, home: Path | None = None, env: Mapping[str, str] | None = None
) -> OpenDalBlobStore:
    """Open one configured tier."""
    options = resolve_tier_options(tier, home=home, env=env)
    return OpenDalBlobStore(tier.name, tier.scheme, options, role=tier.role, timeout_s=tier.timeout_s)


def open_stores(cfg: NacraConfig, *, env: Mapping[str, str] | None = None) -> dict[str, OpenDalBlobStore]:
    """Every configured tier by name (the default fs hot tier when none are configured)."""
    stores: dict[str, OpenDalBlobStore] = {}
    for tier in cfg.store_tiers():
        if tier.name in stores:
            raise InvalidRequest(f"duplicate store tier name {tier.name!r}")
        stores[tier.name] = open_tier(tier, home=cfg.home, env=env)
    return stores


def hot_store(cfg: NacraConfig, *, env: Mapping[str, str] | None = None) -> OpenDalBlobStore:
    """The first ``role: hot`` tier: where bundles, indexes, results and CAS blobs are written."""
    for tier in cfg.store_tiers():
        if tier.role == "hot":
            return open_tier(tier, home=cfg.home, env=env)
    raise InvalidRequest("no store tier has role: hot")


# ------------------------------------------------------------------------------------ tiered

_PROBE_KEY = "probe/nacra-tier-probe"
log = logging.getLogger("nacra.store")


class TieredBlobStore:
    """The control plane's :class:`~nacra.core.interfaces.BlobStore` over every configured tier.

    Writes, deletes and presigned uploads go to the **write tier** (the first ``role: hot`` tier);
    a quarantine move happens in the tier that holds the object (found like a read, skips
    included). Reads (``get``, ``get_range``,
    ``exists``, ``size``, ``fingerprint``) try the write tier first and then the other ``hot`` and
    ``warm`` tiers in ``config.yaml`` order, so bundles written before the hot tier changed stay
    readable when the old tier is kept in the list; ``list`` merges them. Cold tiers are never read
    object by object (they hold roll-up packs).

    A read goes on to the next tier when a tier says ``NotFound`` or raises ``Unavailable``. It is
    ``NotFound`` only when every tier said so; when no tier had the object and some tier could not
    answer, it raises that tier's ``Unavailable`` (the object may be there). A tier whose failed call
    stalled (it took at least half its ``timeout_s``, or 1 s) is **skipped** until it answers again:
    reads ask the other tiers first, so reads of objects on another tier never wait on it; a fast
    failure is not skipped. A skipped tier is asked only when no other tier has the object (the
    write tier holds every new object, and a single tier has no stand-in), by one reader at a time
    (single flight): readers that find that try in flight get an ``Unavailable`` that names the key
    they asked for at once, an answer (the object, or ``NotFound``) ends the skip, and another stall
    keeps it. So an outage costs one timeout per try of the skipped tier, never one per read.
    Writes always go to the write tier.

    A tier that cannot be opened (a missing environment variable, a bad option) is logged and
    reported by :meth:`tiers` instead of stopping the control plane; only the write tier must open.
    """

    def __init__(
        self,
        write: OpenDalBlobStore,
        others: Sequence[OpenDalBlobStore] = (),
        *,
        failed: Mapping[str, tuple[StoreTier, str]] | None = None,
    ) -> None:
        self.write_tier = write
        self.name = write.name
        self.others = [t for t in others if t is not write]
        self.failed = dict(failed or {})  # tier name -> (tier, why it did not open)
        self.monotonic = time.monotonic  # replaced in tests
        self.wall_clock = time.time  # replaced in tests (only for the time a message names)
        self._skip: dict[str, _Stall] = {}  # skipped tier -> the stall that made it skipped
        self._probing: set[str] = set()  # skipped tiers a reader is asking anyway (see _probe)
        self._skip_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"TieredBlobStore(write={self.write_tier.name!r}, read={[t.name for t in self.others]!r})"

    @property
    def read_order(self) -> list[OpenDalBlobStore]:
        return [self.write_tier, *(t for t in self.others if t.role in ("hot", "warm"))]

    def _skipped(self, tier: OpenDalBlobStore) -> _Stall | None:
        with self._skip_lock:
            return self._skip.get(tier.name)

    def _skip_error(self, tier: OpenDalBlobStore, stall: _Stall, op: str, key: str) -> Unavailable:
        """The ``Unavailable`` of a read that a skipped tier could not take: it names the key this
        read asked for; the stall that started the skip is only its ``cause``."""
        at = datetime.fromtimestamp(stall.at, UTC).strftime("%H:%M:%S")
        return Unavailable(
            "blobs",
            f"store tier {tier.name!r} did not answer {op} {key!r}: the tier is skipped since a "
            f"{stall.op} stalled at {at} UTC, and another read is trying it now",
            store=tier.name,
            key=key,
            skipped_since=format_ts(datetime.fromtimestamp(stall.at, UTC)),
            cause=stall.failure.message[:300],
            fix=(
                "retry in a few seconds (a read the tier answers ends the skip); `nacra store tiers` "
                "shows whether the tier answers now"
            ),
        )

    def _call(self, tier: OpenDalBlobStore, op: str, fn: Callable[[OpenDalBlobStore], T]) -> T:
        """``fn(tier)``; an ``Unavailable`` that took long (a stall) skips the tier until it answers."""
        started = self.monotonic()
        try:
            return fn(tier)
        except Unavailable as exc:
            timeout = tier.timeout_s
            elapsed = self.monotonic() - started
            if elapsed >= min(1.0, timeout / 2 if timeout else 1.0):
                with self._skip_lock:
                    renewed = tier.name in self._skip
                    self._skip[tier.name] = _Stall(self.wall_clock(), op, exc)
                if not renewed:
                    log.warning(
                        "store tier %s stalled (%s); reads ask the other tiers first until it answers",
                        tier.name,
                        exc.message,
                    )
            raise

    def _probe(
        self, tier: OpenDalBlobStore, op: str, key: str, fn: Callable[[OpenDalBlobStore], T], stall: _Stall
    ) -> T:
        """``fn`` on a skipped tier after all, one reader at a time (the others get
        :meth:`_skip_error` at once while that try is in flight); an answer, ``NotFound`` included,
        ends the skip, and another stall keeps it."""
        with self._skip_lock:
            if tier.name in self._probing:
                raise self._skip_error(tier, stall, op, key)
            self._probing.add(tier.name)
        try:
            result = self._call(tier, op, fn)
        except NotFound:
            self._unskip(tier)
            raise
        finally:
            with self._skip_lock:
                self._probing.discard(tier.name)
        self._unskip(tier)
        return result

    def _unskip(self, tier: OpenDalBlobStore) -> None:
        with self._skip_lock:
            was = self._skip.pop(tier.name, None)
        if was is not None:
            log.info("store tier %s answers again; reads ask it in order", tier.name)

    def _first(self, op: str, key: str, fn: Callable[[OpenDalBlobStore], T]) -> T:
        """``fn`` on the first readable tier that answers. ``NotFound`` only when every tier said
        so; otherwise the first ``Unavailable`` (a tier that could not answer may hold the object).
        Skipped tiers are asked last, and only when no other tier had the object."""
        missing: NotFound | None = None
        down: Unavailable | None = None
        deferred: list[tuple[OpenDalBlobStore, _Stall]] = []
        for tier in self.read_order:
            stall = self._skipped(tier)
            if stall is not None:
                deferred.append((tier, stall))
                continue
            try:
                return self._call(tier, op, fn)
            except NotFound as exc:
                missing = missing or exc
            except Unavailable as exc:
                down = down or exc
        # No tier that was asked has the object, and a skipped one may (the write tier holds every
        # new object): skipping it now would fail reads that it can answer once it recovered.
        for tier, stall in deferred:
            try:
                return self._probe(tier, op, key, fn, stall)
            except NotFound as exc:
                missing = missing or exc
            except Unavailable as exc:
                down = down or exc
        if down is not None:
            raise down
        assert missing is not None
        raise missing

    # writes: the write tier
    def put(self, key: str, data: bytes | BinaryIO) -> None:
        self.write_tier.put(key, data)

    def put_file(self, key: str, path: Path) -> None:
        self.write_tier.put_file(key, path)

    def delete(self, key: str) -> None:
        self.write_tier.delete(key)

    def presign_put(
        self, key: str, ttl_s: float, *, if_not_exists: bool = False
    ) -> tuple[str, dict[str, str]] | None:
        return self.write_tier.presign_put(key, ttl_s, if_not_exists=if_not_exists)

    def move(self, src: str, dst: str) -> None:
        """Move ``src`` within the tier that holds it, found like a read (the write tier first; a
        skipped tier last, so a quarantine on a warm tier never waits on a stalled hot tier)."""
        tier = self._first("exists", src, lambda t: t if t.exists(src) else _missing(t, src))
        tier.move(src, dst)

    # reads: every readable tier, write tier first
    def get(self, key: str) -> bytes:
        return self._first("get", key, lambda t: t.get(key))

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        return self._first("get_range", key, lambda t: t.get_range(key, offset, length))

    def exists(self, key: str) -> bool:
        """Whether a readable tier has ``key``; ``Unavailable`` when no tier has it and some tier
        could not answer."""
        try:
            return self._first("exists", key, lambda t: t.exists(key) or _missing(t, key))
        except NotFound:
            return False

    def size(self, key: str) -> int:
        return self._first("stat", key, lambda t: t.size(key))

    def stat(self, key: str) -> ObjectStat:
        """:meth:`OpenDalBlobStore.stat` of the first tier that has ``key``; the fingerprint names
        that tier, and ``tier`` is it (pass the stat to :meth:`iter_chunks` to read from it)."""

        def one(tier: OpenDalBlobStore) -> ObjectStat:
            found = tier.stat(key)
            stamp = None if found.fingerprint is None else f"{tier.name}:{found.fingerprint}"
            return ObjectStat(found.size, stamp, found.tier)

        return self._first("stat", key, one)

    def fingerprint(self, key: str) -> str | None:
        return self.stat(key).fingerprint

    def iter_chunks(
        self, key: str, chunk_size: int = _READ_CHUNK, *, stat: ObjectStat | None = None
    ) -> Iterator[bytes]:
        """The object's chunks from the tier that has it (``stat``: the one :meth:`stat` found, with
        no further metadata request)."""
        if stat is not None:
            return stat.tier.iter_chunks(key, chunk_size, stat=stat)
        tier = self._first("exists", key, lambda t: t if t.exists(key) else _missing(t, key))
        return tier.iter_chunks(key, chunk_size)

    def list(self, prefix: str) -> Iterator[str]:
        keys: set[str] = set()
        for tier in self.read_order:
            keys.update(tier.list(prefix))
        return iter(sorted(keys))

    def clean_tmp(self, max_age_s: float = FS_TMP_MAX_AGE_S) -> tuple[int, int]:
        """:meth:`OpenDalBlobStore.clean_tmp` on every opened tier."""
        files = size = 0
        for tier in [self.write_tier, *self.others]:
            f, b = tier.clean_tmp(max_age_s)
            files, size = files + f, size + b
        return files, size

    # status
    def health(self) -> dict[str, Any]:
        return self.write_tier.health()

    def tiers(self, *, probe: bool = True) -> list[dict[str, Any]]:
        """``{name, scheme, role, hot, ok, error}`` for every configured tier; ``probe`` stats a key
        on each opened tier (a missing key is healthy; an error or timeout is not), and a tier that
        answers it whose last write failed is not ok either (:meth:`OpenDalBlobStore.health`: the
        stat says nothing of writes), until a write works again."""
        out: list[dict[str, Any]] = []
        for tier in [self.write_tier, *self.others]:
            ok, error = True, None
            if probe:
                try:
                    tier.exists(_PROBE_KEY)
                except NacraError as exc:
                    ok, error = False, exc.message
                else:
                    status = tier.health()
                    if status["write_failed"]:
                        ok, failed = False, status["error"]
                        error = f"answers reads, but its last write failed: {failed} (fix: {status['fix']})"
            else:
                status = tier.health()
                ok, error = status["ok"], status["error"]
            out.append(
                {
                    "name": tier.name,
                    "scheme": tier.scheme,
                    "role": tier.role,
                    "hot": tier is self.write_tier,
                    "ok": ok,
                    "error": error,
                }
            )
        for name, (spec, why) in self.failed.items():
            out.append(
                {
                    "name": name,
                    "scheme": spec.scheme,
                    "role": spec.role,
                    "hot": False,
                    "ok": False,
                    "error": why,
                }
            )
        return out

    def probe_in_background(self) -> threading.Thread:
        """Probe every tier once in a daemon thread and log the outcome (start-up check)."""

        def run() -> None:
            for status in self.tiers(probe=True):
                if status["ok"]:
                    log.info(
                        "store tier %s (%s, %s) is reachable",
                        status["name"],
                        status["scheme"],
                        status["role"],
                    )
                else:
                    log.error(
                        "store tier %s (%s, %s) is unavailable: %s",
                        status["name"],
                        status["scheme"],
                        status["role"],
                        status["error"],
                    )

        thread = threading.Thread(target=run, name="nacra-store-probe", daemon=True)
        thread.start()
        return thread


def _missing(tier: OpenDalBlobStore, key: str) -> Any:
    raise NotFound("blob", key, store=tier.name)


def _fsync_dir(path: Path) -> None:
    """Make a rename into ``path`` durable (best effort: some file systems cannot sync a directory)."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@dataclass(frozen=True, slots=True)
class ObjectStat:
    """What one metadata request says about an object: its size, its fingerprint (``None`` when the
    backend reports no change stamp) and the tier that holds it."""

    size: int
    fingerprint: str | None
    tier: OpenDalBlobStore


@dataclass(frozen=True, slots=True)
class _Stall:
    """Why a tier is skipped: when (wall clock) and on which operation it stalled, and its error."""

    at: float
    op: str
    failure: Unavailable


def open_tiered(cfg: NacraConfig, *, env: Mapping[str, str] | None = None) -> TieredBlobStore:
    """Every configured tier behind one :class:`TieredBlobStore`; the first ``role: hot`` tier
    must open, the others are reported when they cannot."""
    tiers = cfg.store_tiers()
    names = [t.name for t in tiers]
    if len(names) != len(set(names)):
        raise InvalidRequest("duplicate store tier name in store.tiers")
    write_spec = next((t for t in tiers if t.role == "hot"), None)
    if write_spec is None:
        raise InvalidRequest("no store tier has role: hot")
    write = open_tier(write_spec, home=cfg.home, env=env)
    others: list[OpenDalBlobStore] = []
    failed: dict[str, tuple[StoreTier, str]] = {}
    for tier in tiers:
        if tier is write_spec:
            continue
        try:
            others.append(open_tier(tier, home=cfg.home, env=env))
        except NacraError as exc:
            log.error("store tier %s cannot be opened: %s", tier.name, exc.message)
            failed[tier.name] = (tier, exc.message)
    return TieredBlobStore(write, others, failed=failed)
