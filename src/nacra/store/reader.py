"""Read and verify uploaded bundles without extracting them.

:class:`StoreBundleReader` serves ``rollout_list`` / ``rollout_read`` and the server-side check before
``trial.committed``:

* :meth:`~StoreBundleReader.read` fetches one member: inline members through the seek table (only
  the zstd frames that overlap the requested range are fetched and decompressed), CAS members with
  a range read of their blob;
* :meth:`~StoreBundleReader.verify` re-hashes every uploaded object of a :class:`BundleRef` (bundle,
  index, result, trajectory, every referenced CAS blob) and checks that the index, the ref and the
  seek table agree. ``deep=True`` also decompresses the bundle and re-hashes every inline member.
  A CAS blob is re-hashed unless this reader verified it before *and* the store reports the object
  unchanged since (same :meth:`~nacra.store.blobstore.OpenDalBlobStore.fingerprint`: size, etag,
  version, modification time). A CAS blob whose bytes do not match its name is moved to
  ``quarantine/<its key>.<ULID>`` (a new name for every move, so an earlier copy is never
  overwritten; other committed trials may reference it; nothing is deleted) and the commit fails
  with ``Conflict(reason="cas_mismatch", digest=...)``, so the worker uploads that blob again and
  commits within the same attempt. A missing blob fails with ``reason="cas_missing"`` (its message
  says since when the blob is in quarantine, when an earlier verification moved it there). Every
  object is statted once per verification (size and change stamp from one metadata request) and
  the bundle's seek table is read from the bytes just hashed; a frame larger than the index's
  ``frame_size`` (or :data:`~nacra.store.seekable.MAX_FRAME_SIZE`), an empty frame, a frame other
  than the last that holds less than ``frame_size`` (the builder's layout), or one whose compressed
  size exceeds :func:`~nacra.store.seekable.compress_bound` of its uncompressed size, fails with
  ``reason="frame_corrupt"``, so no committed bundle has a frame that decompresses past that bound,
  and a read of ``n`` bytes fetches at most ``n // frame_size + 2`` frames, each within its bound.
  When ``ref`` is the trial's committed bundle (a ``store verify``), a missing object was verified at
  commit and lost since: it fails with ``reason="missing"`` ("was committed but is missing from the
  store") instead of "was not uploaded".
  Verifications of one blob run one at a time, and a blob is quarantined only if it is still the
  object that was hashed (same fingerprint, or the same bytes when the store has no fingerprint):
  one that was uploaded again meanwhile fails with ``reason="cas_changed"`` (commit again) and is
  left in place, so a verification never takes away a good blob another commit relies on.
"""

from __future__ import annotations

import base64
import contextlib
import itertools
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Literal, TypeVar

from nacra.core.api import RolloutChunk
from nacra.core.bundle import (
    BundleEntry,
    BundleIndex,
    BundleRef,
    EntryStorage,
    bundle_key,
    cas_key,
    index_key,
    result_key,
    trajectory_key,
    validate_member_path,
)
from nacra.core.clock import format_ts
from nacra.core.errors import Conflict, InvalidRequest, NotFound
from nacra.core.ids import digest_bytes, new_hasher, new_ulid, ulid_time
from nacra.core.interfaces import BlobStore
from nacra.store.seekable import (
    MAX_FRAME_SIZE,
    MIN_FRAME_SIZE,
    SeekTable,
    _decompress_frame,
    _decompress_range,
    _frame_chunks,
    iter_uncompressed,
    load_seek_table,
)

__all__ = ["QUARANTINE_PREFIX", "StoreBundleReader", "chunk_text", "hash_object", "rollout_chunk"]

QUARANTINE_PREFIX = "quarantine/"
"""Corrupt objects are moved under this prefix (``quarantine/cas/blake3/...<ULID>``), never deleted."""

_CAS_LOCKS = 64  # verifications of CAS blobs run one at a time per blob (striped by digest)
_CAS_WINDOW = 4 << 20
"""Bytes of a CAS blob a partial read that continues the previous read of that blob fetches at once
(read-ahead, aligned to multiples of this): reading a large member chunk by chunk (``rollout read
--all``, 64 KiB per request) costs one backend request per window instead of one per chunk. Any
other partial read (the first of a blob, or one elsewhere in it) fetches only the bytes asked for,
so peeking at the start or the end of many blobs costs no more than it asks for and leaves the
cache alone. Windows are kept in the frame cache, within its byte budget; a cache smaller than one
window reads only the bytes asked for. An implementation constant, not a policy."""
_CAS_STREAMS = 4
"""Passes through one CAS blob remembered (where their last reads ended, most recent first): a read
that starts at one of them continues that pass (several clients may read one blob)."""
_CAS_TRIM = 3
"""How many bytes before a recorded end a read may start and still continue it: ``rollout_read``
returns a chunk without the UTF-8 character its byte cap cut (up to 3 bytes), so the client's next
offset is that much before the end of the bytes this reader read (text of 3-byte characters, CJK,
has a cut character in almost every 64 KiB chunk)."""

_CAS_COOLDOWN = 2 * _CAS_WINDOW
"""Bytes a pass through a CAS blob reads as exact ranges after its read-ahead window was evicted
before it read it (the windows do not fit in the cache beside the other reads), before it reads
ahead again. An implementation constant, not a policy."""
_CAS_IDLE_S = 10.0
"""Seconds after which a read-ahead slot whose pass stopped reading is given to another pass."""


@dataclass(frozen=True, slots=True)
class _Stream:
    """A pass through a CAS blob: where its last read ended, the last window it read ahead (-1:
    none) and the offset before which it reads exact ranges (after its window was evicted unread)."""

    end: int
    fetched: int = -1
    cool_until: int = 0


_ATTEMPT_RE = re.compile(r"^bundles/(?P<trial>[^/]+)/a(?P<attempt>[1-9][0-9]*)/index\.json$")
_HASH_CHUNK = 8 << 20

K = TypeVar("K")
V = TypeVar("V")


class _Lru(OrderedDict[K, V]):
    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity

    def put(self, key: K, value: V) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.capacity:
            self.popitem(last=False)

    def lookup(self, key: K) -> V | None:
        if key not in self:
            return None
        self.move_to_end(key)
        return self[key]


def _iter_object(store: BlobStore, key: str, size: int) -> Iterator[bytes]:
    iter_chunks = getattr(store, "iter_chunks", None)
    if callable(iter_chunks):
        yield from iter_chunks(key, _HASH_CHUNK)
        return
    offset = 0
    while offset < size:
        chunk = store.get_range(key, offset, min(_HASH_CHUNK, size - offset))
        if not chunk:
            break
        yield chunk
        offset += len(chunk)


@dataclass(frozen=True, slots=True)
class _Meta:
    """An object's size and change stamp from one metadata request (``stat``: the store's own answer,
    handed back to its ``iter_chunks`` so the hash needs no further metadata request)."""

    size: int
    fingerprint: str | None
    stat: object | None = None


def _check_trial(trial: str) -> None:
    try:
        index_key(trial, 1)
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from None


def hash_object(store: BlobStore, key: str) -> tuple[str, int]:
    """Streaming ``(blake3 digest, size)`` of a stored object."""
    size = store.size(key)
    hasher = new_hasher()
    for chunk in _iter_object(store, key, size):
        hasher.update(chunk)
    return hasher.digest(), hasher.size


_ENTRY_OVERHEAD = 256
"""Bytes the frame cache charges per entry besides its data: the bytes object's header, the key
tuple and its strings, and the ordered dict's node (about 200 bytes in CPython), so the byte budget
bounds memory for any frame size (a bundle committed with tiny frames cannot fill the cache with
millions of entries). An implementation constant, not a policy."""


class _FrameCache:
    """Decompressed zstd frames by ``(bundle key, frame number)``, bounded by total bytes (each entry
    charged its length plus :data:`_ENTRY_OVERHEAD`)."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, max_bytes)
        self._frames: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[str, int]) -> bytes | None:
        with self._lock:
            data = self._frames.get(key)
            if data is not None:
                self._frames.move_to_end(key)
            return data

    def put(self, key: tuple[str, int], data: bytes) -> None:
        if len(data) + _ENTRY_OVERHEAD > self.max_bytes:
            return
        with self._lock:
            old = self._frames.pop(key, None)
            if old is not None:
                self._bytes -= len(old) + _ENTRY_OVERHEAD
            self._frames[key] = data
            self._bytes += len(data) + _ENTRY_OVERHEAD
            while self._bytes > self.max_bytes and self._frames:
                _, evicted = self._frames.popitem(last=False)
                self._bytes -= len(evicted) + _ENTRY_OVERHEAD

    def has(self, key: tuple[str, int]) -> bool:
        """Whether ``key`` is cached (without making it recently used)."""
        with self._lock:
            return key in self._frames

    def drop(self, prefix: str | None = None) -> None:
        with self._lock:
            for key in [k for k in self._frames if prefix is None or k[0].startswith(prefix)]:
                self._bytes -= len(self._frames.pop(key)) + _ENTRY_OVERHEAD

    def discard(self, keys: Iterable[tuple[str, int]]) -> None:
        """Drop these entries (those cached), without scanning the cache."""
        with self._lock:
            for key in keys:
                data = self._frames.pop(key, None)
                if data is not None:
                    self._bytes -= len(data) + _ENTRY_OVERHEAD


class _ByteBudget:
    """A counting semaphore over bytes: :meth:`hold` waits until ``n`` more bytes fit in ``limit``
    (a request larger than ``limit`` waits until nothing else is held, then runs alone), so
    concurrent reads that decompress large frames queue instead of stacking their memory."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self.used = 0
        self.peak = 0
        self._cond = threading.Condition()

    @contextlib.contextmanager
    def hold(self, n: int) -> Iterator[None]:
        n = max(0, min(n, self.limit))
        with self._cond:
            while self.used and self.used + n > self.limit:
                self._cond.wait()
            self.used += n
            self.peak = max(self.peak, self.used)
        try:
            yield
        finally:
            with self._cond:
                self.used -= n
                self._cond.notify_all()


class StoreBundleReader:
    """Implements :class:`~nacra.core.interfaces.BundleReader` over one :class:`BlobStore`.

    ``committed_ref(trial)`` returns the committed :class:`BundleRef` of a trial (the control plane
    passes a lookup of ``Trial.bundle``), ``committed_attempt(trial)`` only its attempt. Without them,
    or when they return ``None``, the highest attempt that has an ``index.json`` in the store is used.
    With ``committed_ref``, the index of the committed attempt is checked against
    ``ref.index_digest`` every time it is loaded, so a tampered ``index.json`` is refused
    (``Conflict``, ``reason="index_mismatch"``) instead of mapping paths to the wrong bytes.

    Reads that return a whole member are checked against its digest (``reason="member_mismatch"``,
    or ``"cas_mismatch"`` for a CAS blob); partial range reads are not (inline frames still carry
    zstd checksums). Decompressed frames are kept in an LRU of ``frame_cache_bytes``, so reading many
    small members of one frame fetches and decompresses it once; a partial read of a CAS blob that
    continues an earlier read of it fetches the aligned :data:`_CAS_WINDOW` (4 MiB) windows around
    it into the same LRU, so reading a large member chunk by chunk costs one backend request per
    window, while a first or scattered read fetches only what it asks for. Indexes are cached too
    (:attr:`caches_indexes`); ``index(..., cached=False)`` reads one from the store regardless (a
    catalog rebuild, so its ``files`` rows reflect the store rather than what this process read).
    """

    caches_indexes = True
    """``index`` serves indexes it read before without asking the store; ``cached=False`` asks."""

    def __init__(
        self,
        store: BlobStore,
        *,
        committed_attempt: Callable[[str], int | None] | None = None,
        committed_ref: Callable[[str], BundleRef | None] | None = None,
        cache_size: int = 256,
        frame_cache_bytes: int = 64 << 20,
    ) -> None:
        self.store = store
        self._committed = committed_attempt
        self._committed_ref = committed_ref
        self._lock = threading.Lock()
        self._indexes: _Lru[tuple[str, int], tuple[BundleIndex, str]] = _Lru(cache_size)  # with digest
        self._tables: _Lru[str, SeekTable] = _Lru(cache_size)
        self._verified_cas: _Lru[str, str] = _Lru(cache_size * 16)  # digest -> fingerprint
        self._cas_ends: _Lru[str, tuple[_Stream, ...]] = _Lru(cache_size)  # CAS key -> passes through it
        self._ra_slots: dict[tuple[str, int], float] = {}  # (CAS key, window read ahead) -> last use
        self._cas_locks = tuple(threading.Lock() for _ in range(_CAS_LOCKS))
        self._frames = _FrameCache(frame_cache_bytes)
        # decompressed bytes of uncached inline reads in flight: the cache's budget, and at least two
        # of the largest frames, so one read of any committed bundle always proceeds
        self._inflight = _ByteBudget(max(frame_cache_bytes, 2 * MAX_FRAME_SIZE))

    # ------------------------------------------------------------------------------- lookup
    def attempts(self, trial: str) -> list[int]:
        """Attempts of ``trial`` that have an index in the store, ascending."""
        _check_trial(trial)
        found = []
        for key in self.store.list(f"bundles/{trial}/"):
            m = _ATTEMPT_RE.match(key)
            if m and m["trial"] == trial:
                found.append(int(m["attempt"]))
        return sorted(found)

    def resolve_attempt(self, trial: str, attempt: int | None = None) -> int:
        """``attempt`` itself, or the committed attempt (see the class docstring)."""
        if attempt is not None:
            if attempt < 1:
                raise InvalidRequest("attempts start at 1")
            return attempt
        if self._committed_ref is not None:
            ref = self._committed_ref(trial)
            if ref is not None:
                return ref.attempt
        if self._committed is not None:
            resolved = self._committed(trial)
            if resolved is not None:
                return resolved
        attempts = self.attempts(trial)
        if not attempts:
            raise NotFound("bundle", trial)
        return attempts[-1]

    def _expected_index_digest(self, trial: str, attempt: int) -> str | None:
        if self._committed_ref is None:
            return None
        ref = self._committed_ref(trial)
        return ref.index_digest if ref is not None and ref.attempt == attempt else None

    def index(self, trial: str, attempt: int | None = None, *, cached: bool = True) -> BundleIndex:
        """The bundle index of ``trial`` (the committed attempt unless ``attempt`` is given).
        ``cached=False`` reads it from the store even when an earlier read cached it (``NotFound``
        once the object is gone), and caches what it read."""
        _check_trial(trial)
        att = self.resolve_attempt(trial, attempt)
        expected = self._expected_index_digest(trial, att)
        if cached:
            with self._lock:
                hit = self._indexes.lookup((trial, att))
            if hit is not None and (expected is None or hit[1] == expected):
                return hit[0]
        key = index_key(trial, att)
        try:
            raw = self.store.get(key)
        except NotFound:
            raise NotFound("bundle", trial, attempt=att) from None
        digest = digest_bytes(raw)
        if expected is not None and digest != expected:
            raise Conflict(
                f"index.json of {trial} a{att} does not match the committed index digest",
                reason="index_mismatch",
                trial=trial,
                key=key,
                current=digest,
                expected=expected,
            )
        index = self._parse_index(raw, trial, att)
        with self._lock:
            self._indexes.put((trial, att), (index, digest))
        return index

    @staticmethod
    def _parse_index(raw: bytes, trial: str, attempt: int) -> BundleIndex:
        try:
            index = BundleIndex.model_validate_json(raw)
        except ValueError as exc:
            raise Conflict(f"index.json of {trial} a{attempt} is invalid: {exc}") from None
        if index.trial != trial or index.attempt != attempt:
            raise Conflict(
                "index.json belongs to another trial or attempt",
                current=f"{index.trial}/a{index.attempt}",
                expected=f"{trial}/a{attempt}",
            )
        return index

    def entries(self, trial: str, prefix: str = "", attempt: int | None = None) -> list[BundleEntry]:
        """Index entries whose path starts with ``prefix`` (``rollout_list``)."""
        return [e for e in self.index(trial, attempt).entries if e.path.startswith(prefix)]

    def entry(self, trial: str, path: str, attempt: int | None = None) -> BundleEntry:
        try:
            validate_member_path(path)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        entry = self.index(trial, attempt).find(path)
        if entry is None:
            raise NotFound("bundle member", path, trial=trial)
        return entry

    def _seek_table(
        self, key: str, *, size: int | None = None, tail: tuple[int, bytes] | None = None
    ) -> SeekTable:
        """The seek table of a bundle (cached). ``size`` and ``tail`` (the object's last bytes and
        their offset), when a verification just read the whole object, save the requests. A table
        that gives a frame more than :data:`~nacra.store.seekable.MAX_FRAME_SIZE` bytes, or more
        compressed bytes than :func:`~nacra.store.seekable.compress_bound` of them, is refused
        (``frame_corrupt``, ``key``) before any frame is fetched, and not cached."""
        with self._lock:
            table = self._tables.lookup(key)
        if table is not None:
            return table
        if size is None:
            size = self.store.size(key)

        def read(off: int, n: int) -> bytes:
            if tail is not None and tail[0] <= off and off + n <= tail[0] + len(tail[1]):
                return tail[1][off - tail[0] : off - tail[0] + n]
            return self.store.get_range(key, off, n)

        try:
            table = load_seek_table(read, size)
        except Conflict as exc:
            exc.details.setdefault("key", key)
            raise
        with self._lock:
            self._tables.put(key, table)
        return table

    # --------------------------------------------------------------------------------- reads
    def read(
        self, trial: str, path: str, offset: int = 0, limit: int = 65536, attempt: int | None = None
    ) -> bytes:
        """Up to ``limit`` bytes of member ``path`` starting at ``offset`` (``b""`` past its end)."""
        if offset < 0 or limit < 0:
            raise InvalidRequest("offset and limit must be non-negative")
        att = self.resolve_attempt(trial, attempt)
        entry = self.entry(trial, path, att)
        if offset >= entry.size or limit == 0:
            return b""
        length = min(limit, entry.size - offset)
        if entry.storage is EntryStorage.CAS:
            data = self._read_cas(cas_key(entry.digest), entry.size, offset, length)
        else:
            assert entry.offset is not None
            key = bundle_key(trial, att)
            table = self._seek_table(key)
            if entry.offset + entry.size > table.decompressed_size:
                raise Conflict(f"index entry {path!r} lies outside the bundle", trial=trial)
            data = self._read_inline(key, table, entry.offset + offset, length)
        if len(data) != length:
            raise Conflict(f"short read of {path!r}", current=len(data), expected=length, trial=trial)
        if offset == 0 and length == entry.size and digest_bytes(data) != entry.digest:
            cas = entry.storage is EntryStorage.CAS
            if cas:
                self._frames.drop(cas_key(entry.digest))  # read-ahead windows of the corrupt copy
                with self._lock:
                    self._verified_cas.pop(entry.digest, None)  # the next commit re-hashes it
            raise Conflict(
                f"bundle member {path!r} does not match its digest",
                reason="cas_mismatch" if cas else "member_mismatch",
                trial=trial,
                path=path,
                digest=entry.digest,
                key=cas_key(entry.digest) if cas else bundle_key(trial, att),
            )
        return data

    def _continues(self, key: str, offset: int) -> _Stream | None:
        """The pass through the CAS blob ``key`` that a read at ``offset`` continues: one of its last
        reads (:data:`_CAS_STREAMS`) ended there, or up to :data:`_CAS_TRIM` bytes after (a reader
        returned fewer bytes than it read: ``rollout_read`` keeps a UTF-8 character cut at the end
        of a chunk for the next one). ``None`` for a first or scattered read."""
        with self._lock:
            streams = self._cas_ends.lookup(key) or ()
            return next((st for st in streams if 0 <= st.end - offset <= _CAS_TRIM), None)

    def _record(self, key: str, stream: _Stream, replaces: _Stream | None) -> None:
        """Record that a read of ``key`` ended at ``stream.end``, in place of the pass it continued."""
        with self._lock:
            kept = (
                st for st in self._cas_ends.lookup(key) or () if st is not replaces and st.end != stream.end
            )
            self._cas_ends.put(key, (stream, *kept)[:_CAS_STREAMS])

    def _read_ahead_slot(self, key: str, stream: _Stream | None) -> bool:
        """Whether a pass may fetch read-ahead windows now: it already holds a slot (the last window
        it fetched is still cached), or one is free. At most half the windows the frame cache holds
        are read ahead at once (:data:`_CAS_IDLE_S`: a slot whose pass stopped reading is free), so
        concurrent passes do not evict each other's windows before they are read."""
        windows = self._frames.max_bytes // (_CAS_WINDOW + _ENTRY_OVERHEAD)
        cap = max(1, windows // 2)
        now = time.monotonic()
        with self._lock:
            for slot, used in list(self._ra_slots.items()):
                if now - used > _CAS_IDLE_S or not self._frames.has(slot):
                    del self._ra_slots[slot]
            if stream is not None and (key, stream.fetched) in self._ra_slots:
                return True
            return len(self._ra_slots) < cap

    def _read_cas(self, key: str, size: int, offset: int, length: int) -> bytes:
        """``length`` bytes of the CAS blob ``key`` (``size`` bytes) at ``offset``. A read of the
        whole blob fetches just that (it is checked against the digest). A partial read is served
        from the aligned :data:`_CAS_WINDOW` windows around it when the frame cache holds them all;
        else one that continues an earlier read of the blob (:meth:`_continues`) fetches the missing
        windows in one range request and keeps them in the frame cache (read-ahead), and any other
        fetches only the bytes asked for. Read-ahead degrades to exact reads when it would thrash:
        a pass whose own read-ahead window was evicted before it read it reads exact ranges for the
        next :data:`_CAS_COOLDOWN` bytes, and only half the windows the cache holds are read ahead
        at once (:meth:`_read_ahead_slot`); the other passes read exact ranges meanwhile."""
        window = _CAS_WINDOW
        if (offset == 0 and length == size) or self._frames.max_bytes < window + _ENTRY_OVERHEAD:
            return self.store.get_range(key, offset, length)
        end = offset + length
        prior = self._continues(key, offset)
        first, last = offset // window, (end - 1) // window
        windows: dict[int, bytes] = {}
        for i in range(first, last + 1):
            cached = self._frames.get((key, i))
            if cached is not None:
                windows[i] = cached
        missing = [i for i in range(first, last + 1) if i not in windows]
        if not missing:
            if prior is not None:
                self._touch(key, prior, done=end >= size)
            self._record(key, _Stream(end, *(prior.fetched, prior.cool_until) if prior else (-1, 0)), prior)
            return self._join_windows(windows, first, last, offset, length)
        if prior is None:  # a first or scattered read: no read-ahead
            self._record(key, _Stream(end), None)
            return self.store.get_range(key, offset, length)
        if missing[0] <= prior.fetched:  # its own read-ahead window was evicted before it was read
            with self._lock:
                self._ra_slots.pop((key, prior.fetched), None)
            self._record(key, _Stream(end, -1, offset + _CAS_COOLDOWN), prior)
            return self.store.get_range(key, offset, length)
        if offset < prior.cool_until or not self._read_ahead_slot(key, prior):
            self._record(key, _Stream(end, prior.fetched, prior.cool_until), prior)
            return self.store.get_range(key, offset, length)
        lo, hi = missing[0], missing[-1]
        start, stop = lo * window, min((hi + 1) * window, size)
        fetched = self.store.get_range(key, start, stop - start)
        if len(fetched) != stop - start:  # a short read: serve what was asked for, cache nothing
            self._record(key, _Stream(end), prior)
            return self.store.get_range(key, offset, length)
        for i in range(lo, hi + 1):
            piece = fetched[(i - lo) * window : (i - lo + 1) * window]
            windows.setdefault(i, piece)
            self._frames.put((key, i), piece)
        with self._lock:
            self._ra_slots.pop((key, prior.fetched), None)
            if end < size:  # a pass that reached the end of the blob frees its slot
                self._ra_slots[(key, hi)] = time.monotonic()
        self._record(key, _Stream(end, hi, 0), prior)
        return self._join_windows(windows, first, last, offset, length)

    def _touch(self, key: str, stream: _Stream, *, done: bool) -> None:
        """A pass read from its cached windows: its slot is in use (or free, once it reached the end)."""
        slot = (key, stream.fetched)
        with self._lock:
            if slot in self._ra_slots:
                if done:
                    del self._ra_slots[slot]
                else:
                    self._ra_slots[slot] = time.monotonic()

    @staticmethod
    def _join_windows(windows: dict[int, bytes], first: int, last: int, offset: int, length: int) -> bytes:
        skip = offset - first * _CAS_WINDOW
        views = []
        for i in range(first, last + 1):
            view = memoryview(windows[i])
            lo = skip if i == first else 0
            hi = min(len(view), skip + length - (i - first) * _CAS_WINDOW)
            views.append(view[lo:hi])
        return b"".join(views)

    def _read_inline(self, key: str, table: SeekTable, offset: int, length: int) -> bytes:
        """Bytes of the uncompressed stream through the frame cache.

        A frame the cache can hold is decompressed whole and cached; one it cannot hold is
        decompressed only up to the requested end, keeping only the requested part. The decompressed
        bytes of the frames a read misses are reserved in :attr:`_inflight` first, so concurrent
        large-frame reads queue instead of stacking (about the frame cache's budget in flight at
        most), and the result is assembled from views, without joining whole frames first."""
        end = min(offset + length, table.decompressed_size)
        if length == 0 or offset >= end:
            return b""
        first, last = table.frames_for(offset, end)
        pieces: dict[int, tuple[int, bytes]] = {}  # frame -> (its uncompressed offset, bytes held)
        for i in range(first, last + 1):
            cached = self._frames.get((key, i))
            if cached is not None:
                pieces[i] = (table.d_offsets[i], cached)
        missing = [i for i in range(first, last + 1) if i not in pieces]
        if not missing:
            return self._join(pieces, first, last, offset, end)
        lo, hi = missing[0], missing[-1]
        room = self._frames.max_bytes - _ENTRY_OVERHEAD  # largest frame the cache keeps

        def held(i: int) -> int:  # decompressed bytes a missed frame occupies during the read
            start, stop = table.d_offsets[i], table.d_offsets[i + 1]
            return stop - start if stop - start <= room else min(end, stop) - max(offset, start)

        with self._inflight.hold(sum(held(i) for i in missing)):
            compressed = self.store.get_range(key, *table.span(lo, hi))
            for frame, chunk, d_size in _frame_chunks(table, lo, compressed):
                if frame in pieces:
                    continue
                base = table.d_offsets[frame]
                if d_size <= room:
                    data = _decompress_frame(chunk, d_size, frame)
                    self._frames.put((key, frame), data)
                    pieces[frame] = (base, data)
                else:  # the cache cannot keep it: decompress only the bytes asked for
                    start, stop = max(offset - base, 0), min(end - base, d_size)
                    pieces[frame] = (base + start, _decompress_range(chunk, d_size, frame, start, stop))
            del compressed
            return self._join(pieces, first, last, offset, end)

    @staticmethod
    def _join(pieces: dict[int, tuple[int, bytes]], first: int, last: int, offset: int, end: int) -> bytes:
        """Bytes ``[offset, end)`` from the pieces of frames ``first..last``, copied once."""
        views = []
        for i in range(first, last + 1):
            start, data = pieces[i]
            view = memoryview(data)
            views.append(view[max(offset - start, 0) : min(end - start, len(view))])
        return b"".join(views)

    def invalidate(self, trial: str | None = None) -> None:
        """Drop cached indexes and seek tables (of one trial, or all)."""
        self._frames.drop(None if trial is None else f"bundles/{trial}/")
        with self._lock:
            if trial is None:
                self._indexes.clear()
                self._tables.clear()
                return
            for key in [k for k in self._indexes if k[0] == trial]:
                del self._indexes[key]
            for key in [k for k in self._tables if k.startswith(f"bundles/{trial}/")]:
                del self._tables[key]

    # -------------------------------------------------------------------------------- verify
    def verify(
        self, ref: BundleRef, *, deep: bool = False, rehash_cas: bool = False, stored: bool = False
    ) -> None:
        """Re-hash every object of ``ref``; raises :class:`Conflict` (or ``NotFound``) on any mismatch.

        ``stored``: ``ref`` was recorded on its trial before (``store verify`` of a bundle in
        ``Trial.history``, a release bundle or a requeued attempt's), so a mismatch is a stored
        object that changed since and a missing one was lost (``reason: missing``), as for the
        committed bundle, which is recognized without it (round 9 review, C07/C35).

        CAS blobs verified before and unchanged since are not re-hashed, except with ``rehash_cas``
        or ``deep`` (which also re-hashes every inline member): corruption that keeps a blob's size
        and modification time (bit rot) is found only then. A CAS blob that is re-hashed loses the
        read-ahead windows cached of it, whether it passes or fails, so after a passing verification
        reads return the stored bytes. On success the verified index is cached, so the next
        :meth:`index` call is free.
        """
        if ref.key != bundle_key(ref.trial, ref.attempt):
            raise Conflict("bundle key does not match the trial and attempt", current=ref.key)
        self.invalidate(ref.trial)
        is_committed = self._is_committed(ref)
        committed = stored or is_committed

        def changed(what: str) -> str:
            """A mismatch of ``what``: at a commit the upload is wrong; in a store verify the stored
            object changed since the commit or release that recorded it (round 9, C35)."""
            if is_committed:
                return f"{what} no longer matches the digest committed for this trial"
            if committed:
                return f"{what} no longer matches the digest recorded for attempt {ref.attempt} of this trial"
            return f"uploaded {what} does not match its digest"

        # bundle bytes: one metadata request, then the reads (the last chunk serves the seek table)
        try:
            bmeta = self._meta(ref.key)
        except NotFound:
            raise self._absent(ref.key, "bundle", committed=committed) from None
        digest, size, tail = self._hash(ref.key, "bundle", meta=bmeta, committed=committed)
        if digest != ref.digest or size != ref.size:
            raise Conflict(
                changed("bundle"),
                key=ref.key,
                current=digest,
                expected=ref.digest,
            )
        # index
        ikey = index_key(ref.trial, ref.attempt)
        raw_index = self._get(ikey, "index", committed=committed)
        if digest_bytes(raw_index) != ref.index_digest:
            raise Conflict(
                changed("index"),
                key=ikey,
                current=digest_bytes(raw_index),
                expected=ref.index_digest,
            )
        index = self._parse_index(raw_index, ref.trial, ref.attempt)
        if len(index.entries) != ref.entries:
            raise Conflict("index entry count differs from the ref", current=len(index.entries))
        if index.cas_digests != sorted(set(ref.cas)):
            raise Conflict("index CAS references differ from the ref", current=index.cas_digests)
        if index.frame_size < MIN_FRAME_SIZE and not committed:
            # a new bundle only: one committed before this bound still verifies and reads
            raise Conflict(
                f"the bundle's frame size ({index.frame_size}) is smaller than the {MIN_FRAME_SIZE} "
                "bytes the control plane accepts per zstd frame",
                reason="bundle_invalid",
                key=ikey,
                current=index.frame_size,
                expected=MIN_FRAME_SIZE,
                fix=f"set store.frame_size in the worker's config.yaml to at least {MIN_FRAME_SIZE} "
                "and run the trial again",
            )
        # result and trajectory
        result_entry = index.find("result.json")
        if result_entry is None:
            raise Conflict("bundle index has no result.json", trial=ref.trial)
        rkey = result_key(ref.trial, ref.attempt)
        raw_result = self._get(rkey, "result", committed=committed)
        if digest_bytes(raw_result) != result_entry.digest:
            what = "result.json" if committed else "uploaded result.json"
            raise Conflict(f"{what} differs from the bundle member result.json", key=rkey)
        tkey = trajectory_key(ref.trial, ref.attempt)
        try:
            tmeta: _Meta | None = self._meta_beside(tkey, bmeta)
        except NotFound:
            tmeta = None  # optional: a trajectory is uploaded only when the adapter reported one
        if tmeta is not None:
            tdigest, _, _ = self._hash(tkey, "trajectory", meta=tmeta, committed=committed)
            if tdigest not in {e.digest for e in index.entries}:
                what = "trajectory.json" if committed else "uploaded trajectory.json"
                raise Conflict(
                    f"{what} differs from the bundle member it copies (no member has its digest)", key=tkey
                )
        # CAS blobs
        cas_sizes = {e.digest: e.size for e in index.entries if e.storage is EntryStorage.CAS}
        for cdigest, csize in sorted(cas_sizes.items()):
            self._verify_cas(cdigest, csize, fresh=deep or rehash_cas, committed=committed)
        # seek table (no frame larger than the index's frame size, which is bounded) and inline offsets
        table = self._seek_table(ref.key, size=size, tail=tail)
        limit = min(index.frame_size, MAX_FRAME_SIZE)
        largest = max((b - a for a, b in itertools.pairwise(table.d_offsets)), default=0)
        if largest > limit:
            raise Conflict(
                f"a zstd frame of the bundle holds {largest} bytes, more than its frame size "
                f"({index.frame_size}) or the {MAX_FRAME_SIZE} a frame may hold",
                reason="frame_corrupt",
                key=ref.key,
                current=largest,
                expected=limit,
            )
        # the layout the builder writes: every frame but the last holds exactly frame_size bytes, so
        # a read of n bytes spans at most n // frame_size + 2 frames (no run of small frames)
        short = next(
            (i for i in range(table.frames - 1) if table.d_offsets[i + 1] - table.d_offsets[i] != limit), None
        )
        if short is not None:
            held = table.d_offsets[short + 1] - table.d_offsets[short]
            raise Conflict(
                f"zstd frame {short} of the bundle holds {held} bytes; every frame but the last holds "
                f"the bundle's frame size ({index.frame_size})",
                reason="frame_corrupt",
                key=ref.key,
                frame=short,
                current=held,
                expected=limit,
            )
        inline = sorted(
            (e for e in index.entries if e.storage is EntryStorage.INLINE), key=lambda e: e.offset or 0
        )
        prev_end = 0
        for e in inline:
            assert e.offset is not None
            if e.offset < prev_end or e.offset + e.size > table.decompressed_size:
                raise Conflict(f"index entry {e.path!r} has an impossible offset", trial=ref.trial)
            prev_end = e.offset + e.size
        if deep:
            self._verify_members(ref.key, table, inline)
        with self._lock:
            self._indexes.put((ref.trial, ref.attempt), (index, ref.index_digest))

    def _is_committed(self, ref: BundleRef) -> bool:
        """Whether ``ref`` is its trial's committed bundle (a store verify), not a commit's check."""
        if self._committed_ref is None:
            return False
        committed = self._committed_ref(ref.trial)
        return committed is not None and committed.attempt == ref.attempt and committed.digest == ref.digest

    @staticmethod
    def _absent(key: str, what: str, *, committed: bool) -> Conflict:
        """A missing object: not uploaded (at commit), or lost (``reason: missing``) when the trial
        was committed (or released) with it, verified then."""
        if committed:
            return Conflict(
                f"{what} object {key!r} was committed but is missing from the store",
                reason="missing",
                key=key,
            )
        return Conflict(f"{what} object {key!r} was not uploaded", key=key)

    def _get(self, key: str, what: str, *, committed: bool = False) -> bytes:
        try:
            return self.store.get(key)
        except NotFound:
            raise self._absent(key, what, committed=committed) from None

    def _hash(
        self, key: str, what: str, *, meta: _Meta | None = None, committed: bool = False
    ) -> tuple[str, int, tuple[int, bytes]]:
        """``(digest, size, (offset, last chunk))`` of a stored object, from one metadata request
        (none when ``meta`` is given) and its reads."""
        try:
            return self._hash_meta(key, meta if meta is not None else self._meta(key))
        except NotFound:
            raise self._absent(key, what, committed=committed) from None

    def _meta(self, key: str) -> _Meta:
        """Size and change stamp from one metadata request when the store can (``stat``); raises
        ``NotFound`` for a missing object."""
        stat = getattr(self.store, "stat", None)
        if callable(stat):
            found = stat(key)
            return _Meta(
                int(found.size), None if found.fingerprint is None else str(found.fingerprint), found
            )
        return _Meta(self.store.size(key), self._fingerprint(key))

    def _meta_beside(self, key: str, beside: _Meta) -> _Meta:
        """:meth:`_meta` of ``key`` asked only of the tier that holds the object ``beside`` describes
        (an attempt's objects are uploaded together, to one tier), so an object that may be absent
        (the optional trajectory) never makes a verification wait on a stalled tier that holds
        neither. Stores without tiers are asked as usual."""
        tier = getattr(beside.stat, "tier", None)
        stat = getattr(tier, "stat", None)
        if tier is None or tier is self.store or not callable(stat):
            return self._meta(key)
        found = stat(key)
        return _Meta(int(found.size), None if found.fingerprint is None else str(found.fingerprint), found)

    def _hash_meta(self, key: str, meta: _Meta) -> tuple[str, int, tuple[int, bytes]]:
        hasher = new_hasher()
        tail: tuple[int, bytes] = (0, b"")
        offset = 0
        iter_chunks = getattr(self.store, "iter_chunks", None)
        if meta.stat is not None and callable(iter_chunks):
            chunks: Iterator[bytes] = iter_chunks(key, _HASH_CHUNK, stat=meta.stat)
        else:
            chunks = _iter_object(self.store, key, meta.size)
        for chunk in chunks:
            hasher.update(chunk)
            tail = (offset, chunk)
            offset += len(chunk)
        return hasher.digest(), hasher.size, tail

    def _fingerprint(self, key: str) -> str | None:
        """The store's change stamp of ``key``; ``None`` (always re-hash) when it has none.
        Raises ``NotFound`` for a missing object."""
        fingerprint = getattr(self.store, "fingerprint", None)
        if callable(fingerprint):
            stamp = fingerprint(key)
            return None if stamp is None else str(stamp)
        self.store.size(key)
        return None

    def _cas_lock(self, digest: str) -> threading.Lock:
        return self._cas_locks[hash(digest) % _CAS_LOCKS]

    def _verify_cas(self, digest: str, size: int, *, fresh: bool = False, committed: bool = False) -> None:
        """Re-hash a CAS blob unless it was verified before and is unchanged (``fresh``: always).
        One verification of a blob at a time: two commits that share a corrupt blob never race to
        quarantine it (the second finds it missing, or finds the good copy uploaded since)."""
        with self._cas_lock(digest):
            self._verify_cas_locked(digest, size, fresh=fresh, committed=committed)

    def _verify_cas_locked(self, digest: str, size: int, *, fresh: bool, committed: bool) -> None:
        key = cas_key(digest)
        try:
            meta = self._meta(key)  # one metadata request: the change stamp and the size to hash
        except NotFound:
            raise self._cas_missing(key, digest, committed=committed) from None
        stamp = meta.fingerprint
        with self._lock:
            if not fresh and stamp is not None and self._verified_cas.lookup(digest) == stamp:
                return
        try:
            actual, actual_size, _ = self._hash_meta(key, meta)
        except NotFound:
            raise self._cas_missing(key, digest, committed=committed) from None
        # re-hashed, pass or fail: read-ahead windows cached before (perhaps of a corrupt copy since
        # repaired) are dropped, so once a verification passes, reads return what the store holds
        self._frames.discard((key, i) for i in range(max(1, -(-size // _CAS_WINDOW))))
        if actual != digest or actual_size != size:
            with self._lock:
                self._verified_cas.pop(digest, None)
            still = self._still_hashed(key, stamp, actual)
            if still is None:
                raise self._cas_missing(key, digest, committed=committed)
            if not still:  # uploaded again while it was hashed: never quarantine the new copy
                raise Conflict(
                    f"CAS object {key!r} changed while it was verified (uploaded again?); commit again",
                    reason="cas_changed",
                    digest=digest,
                    key=key,
                )
            quarantined = self.quarantine(key)
            raise Conflict(
                "CAS blob does not match its digest (moved to quarantine; upload it again)",
                reason="cas_mismatch",
                digest=digest,
                key=key,
                quarantined=quarantined,
                current=actual,
                expected=digest,
            )
        if stamp is not None:
            with self._lock:
                self._verified_cas.put(digest, stamp)

    def missing_cas(self, digest: str) -> Conflict:
        """The ``cas_missing`` error a verification of a committed trial gives its CAS blob ``digest``
        when the store lacks it: since when the blob is in quarantine (``quarantined``: its latest
        copy), when an earlier verification moved it there, else that it was committed but is
        missing from the store (a read that finds the blob gone words its error the same way)."""
        return self._cas_missing(cas_key(digest), digest, committed=True)

    def _cas_missing(self, key: str, digest: str, *, committed: bool = False) -> Conflict:
        """``cas_missing``: never uploaded (or, for a committed trial, lost from the store), or moved
        to quarantine by an earlier verification (then the message says since when, and
        ``quarantined`` names the latest copy)."""
        copies: list[str] = []
        with contextlib.suppress(Exception):  # only the wording depends on it
            copies = sorted(self.store.list(f"{QUARANTINE_PREFIX}{key}."))
        stamps = []
        for copy in copies:
            with contextlib.suppress(ValueError):
                stamps.append((ulid_time(copy.rsplit(".", 1)[-1]), copy))
        if stamps:
            since, latest = max(stamps)
            return Conflict(
                f"CAS object {key!r} is in quarantine since {format_ts(since)} (it failed verification; "
                "a worker that produces it uploads it again)",
                reason="cas_missing",
                digest=digest,
                key=key,
                quarantined=latest,
            )
        how = "was committed but is missing from the store" if committed else "was not uploaded"
        return Conflict(f"CAS object {key!r} {how}", reason="cas_missing", digest=digest, key=key)

    def _still_hashed(self, key: str, stamp: str | None, actual: str) -> bool | None:
        """Whether ``key`` is still the object that hashed to ``actual`` (compare before moving it):
        by fingerprint when the store has one, else by hashing it again. ``None``: it is gone."""
        try:
            now = self._fingerprint(key)
            if stamp is not None and now is not None:
                return now == stamp
            again, _ = hash_object(self.store, key)
        except NotFound:
            return None
        return again == actual

    def quarantine(self, key: str) -> str:
        """Move a corrupt object to ``quarantine/<key>.<ULID>`` (kept for inspection, under a new
        name each time so an earlier quarantined copy is never overwritten); returns that key."""
        target = f"{QUARANTINE_PREFIX}{key}.{new_ulid()}"
        move = getattr(self.store, "move", None)
        if callable(move):
            move(key, target)
        else:
            self.store.put(target, self.store.get(key))
            self.store.delete(key)
        self._frames.drop(key)  # its cached frames (a bundle) or read-ahead windows (a CAS blob)
        return target

    def _verify_members(self, key: str, table: SeekTable, inline: list[BundleEntry]) -> None:
        """Decompress the whole bundle once and re-hash every inline member (sorted by offset); a
        member that does not match its digest, or is cut short, is ``reason="member_mismatch"``."""
        pending = deque(inline)
        hasher = new_hasher()

        def read(off: int, n: int) -> bytes:
            return self.store.get_range(key, off, n)

        for base, data in iter_uncompressed(read, table):
            piece_end = base + len(data)
            while pending:
                entry = pending[0]
                assert entry.offset is not None
                start, end = entry.offset, entry.offset + entry.size
                if start > piece_end:
                    break
                lo, hi = max(start, base), min(end, piece_end)
                if hi > lo:
                    hasher.update(data[lo - base : hi - base])
                if end > piece_end:
                    break  # continues in the next frame
                if hasher.digest() != entry.digest:
                    raise Conflict(
                        f"bundle member {entry.path!r} does not match its digest",
                        reason="member_mismatch",
                        path=entry.path,
                        key=key,
                    )
                hasher = new_hasher()
                pending.popleft()
        if pending:
            raise Conflict(
                f"bundle member {pending[0].path!r} is truncated",
                reason="member_mismatch",
                path=pending[0].path,
                key=key,
            )


_UTF8_CONTINUATION = bytes(range(0x80, 0xC0))


def _utf8_text(data: bytes) -> str | None:
    """``data`` as UTF-8 text, dropping a multi-byte character the end cuts (unless that is all of
    it); ``None`` when it is not UTF-8."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.start >= len(data) - 3 and exc.reason == "unexpected end of data" and exc.start > 0:
            return data[: exc.start].decode("utf-8", errors="strict")
    return None


def chunk_text(data: bytes) -> tuple[bytes, Literal["utf-8", "base64"], str]:
    """``(bytes kept, encoding, data)`` of a ``rollout_read`` chunk read as ``data``: UTF-8 text
    without a character the end cuts (unless that character is all there is), else base64. A chunk
    that starts inside a character (1-3 UTF-8 continuation bytes, then text) keeps just those bytes,
    as base64, so the next chunk starts on the character boundary and is text again."""
    text = _utf8_text(data)
    if text is not None:
        return text.encode("utf-8"), "utf-8", text
    lead = len(data) - len(data[:3].lstrip(_UTF8_CONTINUATION)) - len(data[3:])
    if 0 < lead < len(data) and _starts_text(data[lead:]):
        data = data[:lead]  # the tail of a character: resync on the next one
    return data, "base64", base64.b64encode(data).decode("ascii")


def _starts_text(data: bytes) -> bool:
    """Whether ``data`` (not empty) reads as UTF-8 text, or is the start of a character the end cuts
    (a chunk limit at or below the character's length, r10 C18): then a chunk that began inside a
    character resyncs on the next one even when no whole character follows in the same chunk."""
    if _utf8_text(data):
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.start == 0 and exc.reason == "unexpected end of data"
    return False


def rollout_chunk(
    reader: StoreBundleReader,
    trial: str,
    path: str,
    offset: int = 0,
    limit: int = 65536,
    *,
    max_bytes: int = 64 * 1024,
    attempt: int | None = None,
) -> RolloutChunk:
    """A ``rollout_read`` result: at most ``min(limit, max_bytes)`` bytes, wrapped as untrusted.

    Text is returned as UTF-8 (a multi-byte character cut by the limit is left for the next chunk,
    unless the limit is smaller than that character: those bytes are returned as base64, so a chunk
    always advances unless it is at the end); anything else is base64. An offset inside a character
    (text after 1-3 UTF-8 continuation bytes) returns just those bytes as base64, so the next chunk
    starts on the character boundary and is text again. ``eof`` is true when the chunk reaches the
    end of the member; the next offset is ``offset`` plus the number of *bytes* returned.
    """
    att = reader.resolve_attempt(trial, attempt)
    entry = reader.entry(trial, path, att)
    limit = max(0, min(limit, max_bytes))
    data, encoding, text = chunk_text(reader.read(trial, path, offset, limit, att))
    eof = offset + len(data) >= entry.size
    return RolloutChunk(
        trial=trial, path=path, offset=offset, size=entry.size, encoding=encoding, data=text, eof=eof
    )
