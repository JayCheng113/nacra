"""Round 8 C10: CAS read-ahead degrades to exact reads instead of thrashing the frame cache."""

from __future__ import annotations

from nacra.store.reader import _CAS_WINDOW, StoreBundleReader

CHUNK = 64 << 10


class _Store:
    """Range reads of zero-filled blobs, counting requests and bytes."""

    def __init__(self) -> None:
        self.gets = 0
        self.bytes = 0

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        self.gets += 1
        self.bytes += length
        return bytes(length)


def _round_robin(reader: StoreBundleReader, streams: int, size: int, rounds: int) -> int:
    offsets = {f"cas/blake3/{i:064x}": 0 for i in range(streams)}
    asked = 0
    for _ in range(rounds):
        for key in offsets:
            if offsets[key] >= size:
                continue
            assert reader._read_cas(key, size, offsets[key], CHUNK) == bytes(CHUNK)
            offsets[key] += CHUNK
            asked += CHUNK
    return asked


def test_round_robin_streams_that_outgrow_the_cache_do_not_thrash() -> None:
    """R8-ST-2: four 64 KiB streams in turn over four blobs, with a frame cache of two windows,
    fetched a whole 4 MiB window per chunk (31-50x). Now one stream reads ahead and the others read
    exact ranges, so the bytes fetched stay close to the bytes asked for."""
    for rounds in (32, 4 * _CAS_WINDOW // CHUNK):
        store = _Store()
        reader = StoreBundleReader(store, frame_cache_bytes=2 * _CAS_WINDOW)  # type: ignore[arg-type]
        asked = _round_robin(reader, 4, 4 * _CAS_WINDOW, rounds)
        assert store.bytes / asked < 2.5, (rounds, store.bytes / asked)
        assert reader._frames._bytes <= reader._frames.max_bytes


def test_a_single_stream_still_costs_one_request_per_window() -> None:
    store = _Store()
    reader = StoreBundleReader(store, frame_cache_bytes=2 * _CAS_WINDOW)  # type: ignore[arg-type]
    size = 4 * _CAS_WINDOW
    asked = _round_robin(reader, 1, size, size // CHUNK)
    assert asked == size
    assert store.gets == 1 + 4  # the first chunk (no read-ahead), then one request per window
    assert store.bytes < size + CHUNK + 1


def test_streams_that_fit_the_cache_all_read_ahead() -> None:
    """With the default 64 MiB cache, four concurrent streams each read ahead (one request per window)."""
    store = _Store()
    reader = StoreBundleReader(store)  # type: ignore[arg-type]
    size = 4 * _CAS_WINDOW
    _round_robin(reader, 4, size, size // CHUNK)
    assert store.gets == 4 * (1 + 4)


def test_a_stream_whose_window_is_evicted_unread_reads_exact_ranges() -> None:
    """A pass whose read-ahead window was evicted before it read it (other reads filled the cache)
    reads exact ranges for a while instead of fetching the same window again."""
    store = _Store()
    reader = StoreBundleReader(store, frame_cache_bytes=4 * _CAS_WINDOW)  # type: ignore[arg-type]
    key, size = "cas/blake3/" + "a" * 64, 8 * _CAS_WINDOW
    reader._read_cas(key, size, 0, CHUNK)
    reader._read_cas(key, size, CHUNK, CHUNK)  # reads ahead: window 0
    assert store.bytes == CHUNK + _CAS_WINDOW
    reader._frames.drop()  # evicted before the pass read it
    before = store.bytes
    for off in range(2 * CHUNK, 6 * CHUNK, CHUNK):
        reader._read_cas(key, size, off, CHUNK)
    assert store.bytes - before == 4 * CHUNK  # exact ranges, no window fetched again
