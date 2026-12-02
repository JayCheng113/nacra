"""Zstandard *seekable format*: seek-table parsing and frame-level range reads.

A seekable zstd file is a sequence of independent zstd frames followed by a skippable frame that
holds the seek table (the format ``pyzstd.SeekableZstdFile`` writes)::

    frame 0 | frame 1 | ... | frame n-1 | seek table

    seek table = Skippable_Magic (u32 LE, 0x184D2A5E) | Frame_Size (u32 LE)
                 | n x (Compressed_Size u32 LE, Decompressed_Size u32 LE[, Checksum u32 LE])
                 | Number_Of_Frames (u32 LE) | Descriptor (u8; bit 7 = checksums) | 0x8F92EAB1 (u32 LE)

Because frames are independent, reading ``length`` bytes at an uncompressed ``offset`` only needs
the frames that overlap that range: one range read of their compressed bytes, then one
decompression per frame. Nothing here touches the whole object, so it works the same on a local
file and on an object store.

A frame is decompressed with its output bounded by the seek table: one that would decompress to
more than its ``Decompressed_Size`` (a zstd bomb from a worker that built the bundle by hand), or to
less, is refused as ``frame_corrupt`` without producing the rest. The seek table itself is bounded
when it is parsed: no frame may be empty (the bundle builder never writes one), nor claim more than
:data:`MAX_FRAME_SIZE` uncompressed bytes, nor more compressed bytes than :func:`compress_bound` of
its uncompressed size (the most zstd ever writes for that much input), so a frame whose
``Compressed_Size`` is padded with junk (any size a hand-built bundle chooses) is refused as
``frame_corrupt`` from the small seek table, before any range read fetches it, and a read of
``length`` bytes spans at most ``length + 1`` frames. A commit's verification also checks the
layout the builder writes (every frame but the last holds exactly the index's ``frame_size``), so a
read spans at most ``length // frame_size + 2`` frames of a committed bundle.
"""

from __future__ import annotations

import bisect
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pyzstd

from nacra.core.errors import Conflict

__all__ = [
    "FOOTER_SIZE",
    "MAX_FRAME_SIZE",
    "MIN_FRAME_SIZE",
    "SEEKABLE_MAGIC",
    "SKIPPABLE_MAGIC",
    "RangeRead",
    "SeekTable",
    "compress_bound",
    "iter_uncompressed",
    "load_seek_table",
    "read_uncompressed",
]

SKIPPABLE_MAGIC = 0x184D2A5E
SEEKABLE_MAGIC = 0x8F92EAB1
FOOTER_SIZE = 9
_HEADER_SIZE = 8

MAX_FRAME_SIZE = 16 << 20
"""The most uncompressed bytes one frame may hold (a resource bound, not a policy): the bundle
builder refuses a larger ``frame_size`` (the default is 1 MiB), a seek table with a larger frame is
refused when it is parsed (so by every commit, verify and read), and a read never decompresses more
than this per frame."""

MIN_FRAME_SIZE = 64 << 10
"""The fewest uncompressed bytes a frame other than a bundle's last may hold (a resource bound, not
a policy): ``store.frame_size`` below it fails when the config loads, the bundle builder refuses
it, and a commit refuses a bundle whose index states a smaller ``frame_size`` (``bundle_invalid``).
Each frame costs a seek-table entry, a zstd frame header, a backend range per read and a frame-cache
entry, so tiny frames amplify reads and cache overhead; at 64 KiB that overhead is below 0.1 %.
Bundles committed before this bound keep reading (the frame cache charges a per-entry overhead, so
its byte budget holds for any frame size)."""

_BLOCK_MAX = 128 << 10  # zstd's largest block (ZSTD_BLOCKSIZE_MAX)
_FRAME_SLACK = 1 << 10
"""Bytes a frame may take beyond ``ZSTD_COMPRESSBOUND`` of its uncompressed size: a margin for the
frame header, block headers and content checksum, which that bound already covers for what the
bundle builder writes (one pass per frame, no block flushes); a resource bound, not a policy."""


def compress_bound(d_size: int) -> int:
    """The most compressed bytes a frame of ``d_size`` uncompressed bytes may take: zstd's
    ``ZSTD_COMPRESSBOUND(d_size)`` (incompressible input stored in raw blocks, with the frame's
    headers and checksum) plus :data:`_FRAME_SLACK`. A seek table that gives a frame more is refused
    (``frame_corrupt``), so a read never fetches more than this per frame."""
    small = (_BLOCK_MAX - d_size) >> 11 if d_size < _BLOCK_MAX else 0
    return d_size + (d_size >> 8) + small + _FRAME_SLACK


RangeRead = Callable[[int, int], bytes]
"""``read(offset, length) -> bytes`` over the compressed object."""


@dataclass(frozen=True, slots=True)
class SeekTable:
    """Frame boundaries of a seekable zstd object.

    ``c_offsets[i]`` / ``d_offsets[i]`` are the compressed / decompressed start offsets of frame
    ``i``; both tuples have one extra element holding the totals.
    """

    c_offsets: tuple[int, ...]
    d_offsets: tuple[int, ...]
    checksums: bool
    table_size: int

    @property
    def frames(self) -> int:
        return len(self.c_offsets) - 1

    @property
    def compressed_size(self) -> int:
        """Size of the frames, without the seek table."""
        return self.c_offsets[-1]

    @property
    def decompressed_size(self) -> int:
        return self.d_offsets[-1]

    @property
    def object_size(self) -> int:
        return self.compressed_size + self.table_size

    def span(self, first: int, last: int) -> tuple[int, int]:
        """``(offset, length)`` of the compressed bytes of frames ``first..last``: the one range read
        that fetches them. Refuses (``frame_corrupt``) a span longer than the frames'
        :func:`compress_bound` (which :meth:`parse` already checks per frame), so no read fetches
        more than its frames can hold, however the table was made."""
        start = self.c_offsets[first]
        length = self.c_offsets[last + 1] - start
        bound = sum(compress_bound(self.d_offsets[i + 1] - self.d_offsets[i]) for i in range(first, last + 1))
        if length > bound:
            raise Conflict(
                f"zstd frames {first}-{last} take {length} compressed bytes, more than the {bound} "
                "their seek-table sizes can compress to",
                reason="frame_corrupt",
                frame=first,
                current=length,
                expected=bound,
            )
        return start, length

    @staticmethod
    def table_size_from_footer(footer: bytes) -> int:
        """Total size of the seek-table frame, from the 9-byte footer."""
        if len(footer) != FOOTER_SIZE:
            raise Conflict("seekable zstd footer must be 9 bytes")
        frames, descriptor, magic = struct.unpack("<IBI", footer)
        if magic != SEEKABLE_MAGIC:
            raise Conflict("not a seekable zstd object (bad seek-table magic)")
        if descriptor & 0b0111_1100:
            raise Conflict("seekable zstd descriptor has reserved bits set")
        entry = 12 if descriptor & 0x80 else 8
        return _HEADER_SIZE + frames * entry + FOOTER_SIZE

    @classmethod
    def parse(cls, table: bytes) -> SeekTable:
        """Parse the complete seek-table frame (header, entries and footer). A frame that claims no
        uncompressed bytes, or more than :data:`MAX_FRAME_SIZE` of them, or more compressed bytes than
        :func:`compress_bound` of them, is refused (``Conflict``, ``reason="frame_corrupt"``,
        ``frame``), so every read and verification of a bundle refuses it from its seek table."""
        size = cls.table_size_from_footer(table[-FOOTER_SIZE:])
        if len(table) != size:
            raise Conflict("seek table size does not match its footer")
        magic, frame_size = struct.unpack_from("<II", table, 0)
        if magic != SKIPPABLE_MAGIC or frame_size != size - _HEADER_SIZE:
            raise Conflict("malformed seek-table frame header")
        frames, descriptor, _ = struct.unpack("<IBI", table[-FOOTER_SIZE:])
        checksums = bool(descriptor & 0x80)
        entry = 12 if checksums else 8
        c_offsets = [0]
        d_offsets = [0]
        for i in range(frames):
            c_size, d_size = struct.unpack_from("<II", table, _HEADER_SIZE + i * entry)
            if c_size == 0:
                raise Conflict(f"seek table frame {i} has zero compressed size")
            if d_size == 0:
                # the bundle builder never writes an empty frame; each one would cost a read up to
                # compress_bound(0) fetched bytes and a decompression for no output
                raise Conflict(
                    f"zstd frame {i} holds no bytes in the seek table (a bundle has no empty frames)",
                    reason="frame_corrupt",
                    frame=i,
                    current=0,
                )
            # reason frame_corrupt: the bundle is damaged or hand-built (a read records store.corrupt)
            if d_size > MAX_FRAME_SIZE:
                raise Conflict(
                    f"zstd frame {i} claims {d_size} bytes, more than the {MAX_FRAME_SIZE} a frame may hold",
                    reason="frame_corrupt",
                    frame=i,
                    current=d_size,
                    expected=MAX_FRAME_SIZE,
                )
            bound = compress_bound(d_size)
            if c_size > bound:
                raise Conflict(
                    f"zstd frame {i} takes {c_size} compressed bytes in the seek table, more than the "
                    f"{bound} that its {d_size} bytes can compress to",
                    reason="frame_corrupt",
                    frame=i,
                    current=c_size,
                    expected=bound,
                )
            c_offsets.append(c_offsets[-1] + c_size)
            d_offsets.append(d_offsets[-1] + d_size)
        return cls(tuple(c_offsets), tuple(d_offsets), checksums, size)

    def frames_for(self, offset: int, end: int) -> tuple[int, int]:
        """Indices ``[first, last]`` of the frames that cover uncompressed bytes ``[offset, end)``."""
        first = bisect.bisect_right(self.d_offsets, offset) - 1
        last = bisect.bisect_right(self.d_offsets, end - 1) - 1
        return max(first, 0), min(last, self.frames - 1)


def load_seek_table(read: RangeRead, object_size: int) -> SeekTable:
    """Read and validate the seek table at the end of an object of ``object_size`` bytes."""
    if object_size < _HEADER_SIZE + FOOTER_SIZE:
        raise Conflict("object too small to be a seekable zstd bundle", size=object_size)
    footer = read(object_size - FOOTER_SIZE, FOOTER_SIZE)
    size = SeekTable.table_size_from_footer(footer)
    if size > object_size:
        raise Conflict("seek table larger than the object", size=object_size)
    table = SeekTable.parse(read(object_size - size, size))
    if table.object_size != object_size:
        raise Conflict(
            "seek table does not account for the whole object",
            current=object_size,
            expected=table.object_size,
        )
    return table


def _decompress_frame(chunk: bytes, d_size: int, frame: int) -> bytes:
    """One frame's bytes, decompressing at most ``d_size + 1`` of them (so a frame that expands past
    its seek-table size is refused after that much output, not after all of it)."""
    # reason frame_corrupt: the stored bundle is damaged (the control plane records store.corrupt)
    if d_size > MAX_FRAME_SIZE:
        raise Conflict(
            f"zstd frame {frame} claims {d_size} bytes, more than the {MAX_FRAME_SIZE} a frame may hold",
            reason="frame_corrupt",
            frame=frame,
        )
    decompressor = pyzstd.ZstdDecompressor()
    try:
        data = decompressor.decompress(chunk, max_length=d_size + 1)
    except pyzstd.ZstdError as exc:
        raise Conflict(f"corrupt zstd frame {frame}: {exc}", reason="frame_corrupt", frame=frame) from exc
    if len(data) != d_size or not decompressor.eof or decompressor.unused_data:
        raise Conflict("zstd frame size does not match the seek table", reason="frame_corrupt", frame=frame)
    return data


def _frame_chunks(table: SeekTable, first: int, compressed: bytes) -> Iterator[tuple[int, bytes, int]]:
    """``(frame, compressed bytes, decompressed size)`` of each frame in ``compressed``, the bytes of
    frames ``first..`` that one range read fetched."""
    base = table.c_offsets[first]
    pos = 0
    frame = first
    while pos < len(compressed):
        c_size = table.c_offsets[frame + 1] - table.c_offsets[frame]
        d_size = table.d_offsets[frame + 1] - table.d_offsets[frame]
        chunk = compressed[pos : pos + c_size]
        if len(chunk) != c_size:
            raise Conflict(
                "short read of a zstd frame", reason="frame_corrupt", frame=frame, offset=base + pos
            )
        yield frame, chunk, d_size
        pos += c_size
        frame += 1


def _decompress_frames(table: SeekTable, first: int, compressed: bytes) -> Iterator[bytes]:
    for frame, chunk, d_size in _frame_chunks(table, first, compressed):
        yield _decompress_frame(chunk, d_size, frame)


_STEP = 1 << 20
"""Bytes :func:`_decompress_range` decompresses at a time (so it holds this much beyond the range it
keeps, not the whole frame); an implementation constant."""


def _decompress_range(chunk: bytes, d_size: int, frame: int, start: int, stop: int) -> bytes:
    """Bytes ``[start, stop)`` of one frame of ``d_size`` decompressed bytes, holding at most
    :data:`_STEP` bytes besides them. The whole frame is still decompressed (streamed and dropped
    outside the range), so it is checked exactly like :func:`_decompress_frame`: its size against
    the seek table (a zstd bomb is refused after ``d_size + 1`` bytes), its zstd checksum, and no
    trailing data."""
    if start == 0 and stop == d_size:
        return _decompress_frame(chunk, d_size, frame)
    if d_size > MAX_FRAME_SIZE:
        raise Conflict(
            f"zstd frame {frame} claims {d_size} bytes, more than the {MAX_FRAME_SIZE} a frame may hold",
            reason="frame_corrupt",
            frame=frame,
        )
    decompressor = pyzstd.ZstdDecompressor()
    data: bytes = chunk
    pos = 0
    kept: list[bytes] = []
    try:
        while pos <= d_size and not decompressor.eof:
            piece = decompressor.decompress(data, max_length=min(_STEP, d_size + 1 - pos))
            data = b""
            if not piece:
                break
            lo, hi = max(start - pos, 0), min(stop - pos, len(piece))
            if lo < hi:
                kept.append(piece[lo:hi] if (lo, hi) != (0, len(piece)) else piece)
            pos += len(piece)
    except pyzstd.ZstdError as exc:
        raise Conflict(f"corrupt zstd frame {frame}: {exc}", reason="frame_corrupt", frame=frame) from exc
    if pos != d_size or not decompressor.eof or decompressor.unused_data:
        raise Conflict("zstd frame size does not match the seek table", reason="frame_corrupt", frame=frame)
    return b"".join(kept)


def read_uncompressed(read: RangeRead, table: SeekTable, offset: int, length: int) -> bytes:
    """Bytes ``[offset, offset + length)`` of the uncompressed stream (clamped at its end).

    Memory is bounded by the bytes returned (plus the compressed span and :data:`_STEP`), not by
    the frames: each frame is decompressed in steps and only the requested part of it is kept (the
    whole frame is still decompressed, so its size and checksum are checked)."""
    if offset < 0 or length < 0:
        raise ValueError("offset and length must be non-negative")
    end = min(offset + length, table.decompressed_size)
    if length == 0 or offset >= end:
        return b""
    first, last = table.frames_for(offset, end)
    compressed = read(*table.span(first, last))
    parts = []
    for frame, chunk, d_size in _frame_chunks(table, first, compressed):
        base = table.d_offsets[frame]
        lo, hi = max(offset - base, 0), min(end - base, d_size)
        parts.append(_decompress_range(chunk, d_size, frame, lo, hi))
    return b"".join(parts)


def iter_uncompressed(
    read: RangeRead, table: SeekTable, *, batch_bytes: int = 8 << 20
) -> Iterator[tuple[int, bytes]]:
    """Stream the whole uncompressed content as ``(offset, data)`` pieces, one frame at a time,
    fetching about ``batch_bytes`` of compressed data per range read."""
    frame = 0
    while frame < table.frames:
        last = frame
        while last + 1 < table.frames and table.c_offsets[last + 2] - table.c_offsets[frame] <= batch_bytes:
            last += 1
        compressed = read(*table.span(frame, last))
        for i, data in enumerate(_decompress_frames(table, frame, compressed)):
            yield table.d_offsets[frame + i], data
        frame = last + 1
