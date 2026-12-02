from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
import pyzstd

from nacra.core.errors import Conflict
from nacra.store.seekable import (
    FOOTER_SIZE,
    MAX_FRAME_SIZE,
    SEEKABLE_MAGIC,
    SKIPPABLE_MAGIC,
    SeekTable,
    compress_bound,
    iter_uncompressed,
    load_seek_table,
    read_uncompressed,
)


def _write(path: Path, data: bytes, frame: int) -> bytes:
    option = {pyzstd.CParameter.compressionLevel: 3, pyzstd.CParameter.checksumFlag: 1}
    with pyzstd.SeekableZstdFile(path, "w", level_or_option=option, max_frame_content_size=frame) as f:
        f.write(data[: len(data) // 3])
        f.write(data[len(data) // 3 :])
    return path.read_bytes()


@pytest.fixture
def sample(tmp_path: Path) -> tuple[bytes, bytes]:
    data = os.urandom(40_000) + b"abc" * 30_000
    return data, _write(tmp_path / "s.zst", data, 10_000)


def _reader(blob: bytes, calls: list[tuple[int, int]] | None = None):
    def read(offset: int, length: int) -> bytes:
        if calls is not None:
            calls.append((offset, length))
        return blob[offset : offset + length]

    return read


def test_seek_table_matches_pyzstd(sample: tuple[bytes, bytes], tmp_path: Path) -> None:
    data, blob = sample
    table = load_seek_table(_reader(blob), len(blob))
    with pyzstd.SeekableZstdFile(tmp_path / "s.zst", "r") as f:
        frames, csize, dsize = f.seek_table_info
    assert (table.frames, table.compressed_size, table.decompressed_size) == (frames, csize, dsize)
    assert table.decompressed_size == len(data)
    assert all(b - a <= 10_000 for a, b in zip(table.d_offsets, table.d_offsets[1:], strict=False))
    assert table.object_size == len(blob)


@pytest.mark.parametrize(
    ("offset", "length"),
    [(0, 10), (9_995, 10), (12_345, 25_000), (129_000, 5_000), (0, 10**9), (129_999, 1)],
)
def test_range_reads(sample: tuple[bytes, bytes], offset: int, length: int) -> None:
    data, blob = sample
    table = load_seek_table(_reader(blob), len(blob))
    assert read_uncompressed(_reader(blob), table, offset, length) == data[offset : offset + length]


def test_range_read_fetches_only_overlapping_frames(sample: tuple[bytes, bytes]) -> None:
    data, blob = sample
    table = load_seek_table(_reader(blob), len(blob))
    calls: list[tuple[int, int]] = []
    out = read_uncompressed(_reader(blob, calls), table, 25_000, 100)
    assert out == data[25_000:25_100]
    assert len(calls) == 1
    start, length = calls[0]
    assert start == table.c_offsets[2] and length == table.c_offsets[3] - table.c_offsets[2]


def test_reads_past_end_and_empty(sample: tuple[bytes, bytes]) -> None:
    _, blob = sample
    table = load_seek_table(_reader(blob), len(blob))
    assert read_uncompressed(_reader(blob), table, table.decompressed_size, 10) == b""
    assert read_uncompressed(_reader(blob), table, 5, 0) == b""
    with pytest.raises(ValueError):
        read_uncompressed(_reader(blob), table, -1, 1)


def test_iter_uncompressed_reassembles(sample: tuple[bytes, bytes]) -> None:
    data, blob = sample
    table = load_seek_table(_reader(blob), len(blob))
    pieces = list(iter_uncompressed(_reader(blob), table, batch_bytes=4096))
    assert b"".join(p for _, p in pieces) == data
    assert [o for o, _ in pieces] == list(table.d_offsets[:-1])


def test_rejects_non_seekable_and_corrupt(sample: tuple[bytes, bytes]) -> None:
    _, blob = sample
    plain = pyzstd.compress(b"hello world" * 100)
    with pytest.raises(Conflict):
        load_seek_table(_reader(plain), len(plain))
    with pytest.raises(Conflict):
        load_seek_table(_reader(b"tiny"), 4)
    # extra bytes before the frames: the table no longer accounts for the object
    padded = b"\x00" * 7 + blob
    with pytest.raises(Conflict):
        load_seek_table(_reader(padded), len(padded))
    # flip a byte inside the first frame (frames carry a content checksum)
    table = load_seek_table(_reader(blob), len(blob))
    broken = bytearray(blob)
    broken[table.c_offsets[0] + 20] ^= 0xFF
    with pytest.raises(Conflict):
        read_uncompressed(_reader(bytes(broken)), table, 0, 100)


def test_footer_validation() -> None:
    with pytest.raises(Conflict):
        SeekTable.table_size_from_footer(b"\x00" * 8)
    bad_reserved = struct.pack("<IBI", 1, 0b0000_0100, 0x8F92EAB1)
    with pytest.raises(Conflict):
        SeekTable.table_size_from_footer(bad_reserved)
    ok = struct.pack("<IBI", 2, 0x80, 0x8F92EAB1)
    assert SeekTable.table_size_from_footer(ok) == 8 + 2 * 12 + FOOTER_SIZE


def _hand_built(frames: list[tuple[bytes, int]]) -> bytes:
    """A seekable object whose seek table claims the given decompressed size for each frame."""
    entries = b"".join(struct.pack("<II", len(c), d) for c, d in frames)
    size = 8 + len(entries) + FOOTER_SIZE
    table = struct.pack("<II", SKIPPABLE_MAGIC, size - 8) + entries
    table += struct.pack("<IBI", len(frames), 0, SEEKABLE_MAGIC)
    return b"".join(c for c, _ in frames) + table


def test_a_frame_that_decompresses_past_its_seek_table_size_is_refused() -> None:
    """A zstd bomb: 256 MiB of zeros in a frame whose seek table says 16 KiB (enough for its 8 KiB
    of compressed bytes to pass the compress bound) is refused after about 16 KiB of output, never
    decompressed whole (round 4: R4-6)."""
    import tracemalloc

    bomb = pyzstd.compress(bytes(256 << 20))
    honest = pyzstd.compress(b"x" * 1024)
    assert len(bomb) <= compress_bound(16 << 10)
    blob = _hand_built([(honest, 1024), (bomb, 16 << 10)])
    table = load_seek_table(_reader(blob), len(blob))
    assert read_uncompressed(_reader(blob), table, 0, 1024) == b"x" * 1024
    tracemalloc.start()
    try:
        with pytest.raises(Conflict) as caught:
            read_uncompressed(_reader(blob), table, 1024, 10)
        with pytest.raises(Conflict):
            list(iter_uncompressed(_reader(blob), table))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert caught.value.details["reason"] == "frame_corrupt"
    assert peak < 16 << 20, peak
    # a frame that decompresses to less than it claims, or that holds a second frame, is refused too
    for frames in ([(honest, 2048)], [(honest + honest, 1024)]):
        blob = _hand_built(frames)
        with pytest.raises(Conflict, match="does not match the seek table"):
            read_uncompressed(_reader(blob), load_seek_table(_reader(blob), len(blob)), 0, 10)
    # a frame may not even claim more than MAX_FRAME_SIZE
    blob = _hand_built([(honest, MAX_FRAME_SIZE + 1)])
    with pytest.raises(Conflict, match="more than the"):
        read_uncompressed(_reader(blob), load_seek_table(_reader(blob), len(blob)), 0, 10)


# ------------------------------------------------ round 7: the compressed size of a frame is bounded


def test_the_compress_bound_covers_what_the_builder_writes(tmp_path: Path) -> None:
    """Frames of incompressible data, at the frame sizes a worker may configure, stay within the
    bound (zstd stores such input in raw blocks), so no honest bundle is refused by it."""
    for frame in (1, 4096, (128 << 10) - 1, 128 << 10, 1 << 20, MAX_FRAME_SIZE):
        data = os.urandom(min(2 * frame + 7, 40 << 20))
        blob = _write(tmp_path / f"r{frame}.zst", data, frame)
        table = load_seek_table(_reader(blob), len(blob))
        for i in range(table.frames):
            c_size = table.c_offsets[i + 1] - table.c_offsets[i]
            assert c_size <= compress_bound(table.d_offsets[i + 1] - table.d_offsets[i]), (frame, i)
        assert read_uncompressed(_reader(blob), table, 0, len(data)) == data


def test_a_frame_larger_than_its_compress_bound_is_refused() -> None:
    """R7-RT-1: a seek table may not give a frame more compressed bytes than its decompressed size
    can compress to. A frame padded with 8 MiB of junk is refused from the seek table (frame_corrupt,
    naming the frame), so a read fetches only the footer and the table, never the junk."""
    honest = pyzstd.compress(b"x" * 1024)
    padded = honest + os.urandom(8 << 20)
    blob = _hand_built([(honest, 1024), (padded, 1024)])
    calls: list[tuple[int, int]] = []
    with pytest.raises(Conflict) as err:
        load_seek_table(_reader(blob, calls), len(blob))
    assert err.value.details["reason"] == "frame_corrupt" and err.value.details["frame"] == 1
    assert "more than the" in err.value.message and "can compress to" in err.value.message
    assert max(length for _, length in calls) < 64  # the footer and the 33-byte table
    # exactly at the bound is accepted (so a frame of incompressible data is never refused)
    at_bound = honest + bytes(compress_bound(1024) - len(honest))
    blob = _hand_built([(at_bound, 1024)])
    table = load_seek_table(_reader(blob), len(blob))
    assert table.c_offsets[1] == compress_bound(1024)
    # a span longer than its frames' bounds is refused, however the table was made
    forged = SeekTable((0, 10 << 20), (0, 1024), checksums=False, table_size=17)
    with pytest.raises(Conflict) as span:
        read_uncompressed(_reader(bytes(11 << 20)), forged, 0, 10)
    assert span.value.details["reason"] == "frame_corrupt"


def test_an_empty_frame_is_refused_from_the_seek_table() -> None:
    """R7 review: a frame that decompresses to no bytes passes the compress bound (compress_bound(0)
    is about 1 KiB) and the decompression check, so 120,000 of them between two real frames made a
    20-byte read across the boundary fetch about 130 MB and run a decompressor per frame. The bundle
    builder never writes an empty frame, so the seek table refuses one (frame_corrupt, naming the
    frame) before any frame is fetched."""
    honest = pyzstd.compress(b"x" * 1024)
    empty = pyzstd.compress(b"")
    assert pyzstd.decompress(empty) == b"" and len(empty) <= compress_bound(0)
    blob = _hand_built([(honest, 1024), *[(empty, 0)] * 1000, (honest, 1024)])
    calls: list[tuple[int, int]] = []
    with pytest.raises(Conflict) as err:
        load_seek_table(_reader(blob, calls), len(blob))
    assert err.value.details["reason"] == "frame_corrupt" and err.value.details["frame"] == 1
    assert "no bytes" in err.value.message
    assert sum(length for _, length in calls) < 16 << 10  # the footer and the table, no frames


# ------------------------------------------- round 8 C09: a small read holds a range, not frames


def _two_large_frames() -> tuple[bytes, SeekTable, bytes]:
    frame = MAX_FRAME_SIZE
    plain = (b"0123456789abcdef" * (frame // 16)) + (b"fedcba9876543210" * (frame // 16))
    parts = [pyzstd.compress(plain[:frame], 3), pyzstd.compress(plain[frame:], 3)]
    table = SeekTable(
        c_offsets=(0, len(parts[0]), len(parts[0]) + len(parts[1])),
        d_offsets=(0, frame, 2 * frame),
        checksums=False,
        table_size=0,
    )
    return b"".join(parts), table, plain


def test_a_small_read_across_large_frames_holds_about_the_bytes_asked_for() -> None:
    """R8-RT-5: a 10-byte read across the boundary of two 16 MiB frames decompressed and joined both
    frames (32 MiB, plus a copy). Each frame is now streamed and only the requested part kept, so
    the peak stays a few MiB (the decompression step), and the bytes are right."""
    import tracemalloc

    data, table, plain = _two_large_frames()
    offset = MAX_FRAME_SIZE - 5
    tracemalloc.start()
    try:
        out = read_uncompressed(_reader(data), table, offset, 10)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out == plain[offset : offset + 10]
    assert peak < 4 << 20, peak


def test_a_partial_read_still_checks_the_whole_frame() -> None:
    """Streaming a frame for a partial read keeps the frame's checks: a frame that decompresses to
    more than the seek table says is refused (frame_corrupt) when only its first bytes are asked for."""
    honest = pyzstd.compress(b"x" * (64 << 10))
    blob = _hand_built([(honest, 32 << 10)])
    table = load_seek_table(_reader(blob), len(blob))
    with pytest.raises(Conflict) as caught:
        read_uncompressed(_reader(blob), table, 10, 10)
    assert caught.value.details["reason"] == "frame_corrupt"


def test_concurrent_large_frame_reads_queue_within_the_byte_budget() -> None:
    """R8-RT-5: 16 threads reading across large frames of different bundles reserve the decompressed
    bytes first, so the bytes in flight never exceed the reader's budget (the frame cache's size),
    and every read returns the right bytes."""
    import threading

    from nacra.store.reader import StoreBundleReader

    data, table, plain = _two_large_frames()

    class Store:
        def get_range(self, key: str, offset: int, length: int) -> bytes:
            return data[offset : offset + length]

    reader = StoreBundleReader(Store(), frame_cache_bytes=64 << 20)  # type: ignore[arg-type]
    offset = MAX_FRAME_SIZE - 5
    results: list[bytes] = []
    errors: list[BaseException] = []

    def read(i: int) -> None:
        try:
            results.append(reader._read_inline(f"bundles/b{i}/a1/bundle.tar.zst", table, offset, 10))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=read, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert results == [plain[offset : offset + 10]] * 16
    assert reader._inflight.used == 0
    assert 2 * MAX_FRAME_SIZE <= reader._inflight.peak <= reader._inflight.limit == 64 << 20
    # a cache too small for a frame: reads keep only their bytes (no whole frame is held or cached)
    small = StoreBundleReader(Store(), frame_cache_bytes=1 << 20)  # type: ignore[arg-type]
    assert small._read_inline("bundles/x/a1/bundle.tar.zst", table, offset, 10) == plain[offset : offset + 10]
    assert small._inflight.peak == 10 and small._frames._bytes == 0
