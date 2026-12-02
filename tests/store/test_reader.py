from __future__ import annotations

import base64
import io
import os
import tarfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pyzstd

from nacra.core.bundle import (
    BundleIndex,
    EntryStorage,
    UploadKind,
    bundle_key,
    cas_key,
    index_key,
    result_key,
    trajectory_key,
)
from nacra.core.errors import Conflict, InvalidRequest, NotFound
from nacra.core.ids import canonical_json, digest_bytes
from nacra.core.interfaces import BundleReader
from nacra.store.blobstore import OpenDalBlobStore
from nacra.store.builder import LocalBundle, SeekableBundleBuilder
from nacra.store.reader import StoreBundleReader, chunk_text, rollout_chunk
from nacra.store.upload import object_key

MakeTrialDir = Callable[..., Path]
pytestmark = pytest.mark.usefixtures("small_frames")  # small fixture bundles with many frames
TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
T0 = datetime(2026, 1, 2, tzinfo=UTC)


def _upload(store: OpenDalBlobStore, built: LocalBundle) -> None:
    for obj in built.upload_objects():
        store.put_file(
            object_key(built.index.trial, built.index.attempt, obj), built.local_path(obj.kind, obj.digest)
        )


@pytest.fixture
def uploaded(
    make_trial_dir: MakeTrialDir, tmp_path: Path, any_store: OpenDalBlobStore
) -> tuple[OpenDalBlobStore, LocalBundle, Path]:
    traj = b'{"steps": ["caf\xc3\xa9 \xe2\x9c\x93"]}' * 50
    src = make_trial_dir(
        big=20_000, files={"output/trajectory.json": traj, "output/bin.dat": bytes(range(256))}
    )
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, src, tmp_path / "out", created_at=T0, cas_threshold=8192, frame_size=1024
    )
    _upload(any_store, built)
    return any_store, built, src


def test_implements_protocol(fs_store: OpenDalBlobStore) -> None:
    assert isinstance(StoreBundleReader(fs_store), BundleReader)


def test_index_and_reads_match_source(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, src = uploaded
    reader = StoreBundleReader(store)
    index = reader.index(TRIAL)
    assert index == built.index
    for entry in index.entries:
        data = (src / entry.path).read_bytes()
        assert reader.read(TRIAL, entry.path, 0, 10**9) == data
        assert reader.read(TRIAL, entry.path, 3, 1500) == data[3:1503]
    big = index.find("output/big.bin")
    assert big is not None and big.storage is EntryStorage.CAS
    assert (
        reader.read(TRIAL, "output/big.bin", 12_345, 100)
        == (src / "output/big.bin").read_bytes()[12_345:12_445]
    )
    assert reader.read(TRIAL, "output/answer.txt", 100, 10) == b""
    assert [e.path for e in reader.entries(TRIAL, "output/nested/")] == ["output/nested/deeper/notes.md"]


def test_errors(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, _, _ = uploaded
    reader = StoreBundleReader(store)
    with pytest.raises(NotFound):
        reader.read(TRIAL, "output/missing.txt")
    with pytest.raises(InvalidRequest):
        reader.read(TRIAL, "../etc/passwd")
    with pytest.raises(InvalidRequest):
        reader.read(TRIAL, "output/answer.txt", -1)
    with pytest.raises(NotFound):
        reader.index("tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D")
    with pytest.raises(InvalidRequest):
        reader.index("bad/id")


def test_attempt_resolution(make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore) -> None:
    builder = SeekableBundleBuilder(level=1)
    first = builder.build(TRIAL, make_trial_dir("one"), tmp_path / "o1", created_at=T0, attempt=1)
    src2 = make_trial_dir("two", files={"output/answer.txt": b"second attempt\n"})
    second = builder.build(TRIAL, src2, tmp_path / "o2", created_at=T0, attempt=2)
    _upload(fs_store, first)
    _upload(fs_store, second)
    reader = StoreBundleReader(fs_store)
    assert reader.attempts(TRIAL) == [1, 2]
    assert reader.read(TRIAL, "output/answer.txt") == b"second attempt\n"
    assert reader.read(TRIAL, "output/answer.txt", attempt=1) == b"42\n"
    pinned = StoreBundleReader(fs_store, committed_attempt=lambda trial: 1)
    assert pinned.index(TRIAL).attempt == 1
    # earlier attempts keep their own keys
    assert fs_store.exists(bundle_key(TRIAL, 1)) and fs_store.exists(bundle_key(TRIAL, 2))


def test_verify_accepts_a_good_upload(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, _ = uploaded
    reader = StoreBundleReader(store)
    reader.verify(built.ref())
    reader.verify(built.ref(), deep=True)
    assert reader.index(TRIAL) == built.index


def test_verify_detects_tampering(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, _ = uploaded
    reader = StoreBundleReader(store)
    ref = built.ref()
    good_bundle = store.get(ref.key)

    store.put(ref.key, good_bundle[:-1] + bytes([good_bundle[-1] ^ 1]))
    with pytest.raises(Conflict, match="bundle"):
        reader.verify(ref)
    store.put(ref.key, good_bundle)

    with pytest.raises(Conflict, match="index"):
        reader.verify(ref.model_copy(update={"index_digest": digest_bytes(b"other")}))
    with pytest.raises(Conflict):
        reader.verify(ref.model_copy(update={"entries": ref.entries + 1}))
    with pytest.raises(Conflict):
        reader.verify(ref.model_copy(update={"key": bundle_key(TRIAL, 2)}))

    rkey = result_key(TRIAL, 1)
    good_result = store.get(rkey)
    store.put(rkey, b'{"status": "completed", "reward": 0.0}')
    with pytest.raises(Conflict, match="result"):
        reader.verify(ref)
    store.put(rkey, good_result)

    store.delete(rkey)
    with pytest.raises(Conflict, match="not uploaded"):
        reader.verify(ref)
    store.put(rkey, good_result)

    (cas_digest,) = ref.cas
    ckey = cas_key(cas_digest)
    good_cas = store.get(ckey)
    store.put(ckey, b"garbage" + good_cas[7:])
    with pytest.raises(Conflict, match="CAS"):
        reader.verify(ref)
    assert not store.exists(ckey)  # corrupted blob is removed so it can be uploaded again
    store.put(ckey, good_cas)
    reader.verify(ref)


def test_verify_messages_of_a_committed_bundle(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    """R9-ST-6: a store verify of a committed trial said "uploaded ... does not match" and called a
    changed trajectory object "not a member of the bundle". A committed bundle's objects now "no
    longer match the digest committed", and the trajectory "differs from the bundle member"; a
    commit's check still speaks of the upload."""
    store, built, _ = uploaded
    ref = built.ref()
    committed = StoreBundleReader(store, committed_ref=lambda t: ref if t == TRIAL else None)
    at_commit = StoreBundleReader(store)
    tkey = trajectory_key(TRIAL, 1)
    good = store.get(tkey)
    store.put(tkey, good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(Conflict) as err:
        committed.verify(ref)
    message = str(err.value)
    assert "trajectory.json differs from the bundle member" in message and "uploaded" not in message
    with pytest.raises(Conflict, match=r"uploaded trajectory\.json differs from the bundle member"):
        at_commit.verify(ref)
    store.put(tkey, good)
    bundle = store.get(ref.key)
    store.put(ref.key, bundle[:-1] + bytes([bundle[-1] ^ 1]))
    with pytest.raises(Conflict, match="bundle no longer matches the digest committed for this trial"):
        committed.verify(ref)
    with pytest.raises(Conflict, match="uploaded bundle does not match its digest"):
        at_commit.verify(ref)
    store.put(ref.key, bundle)
    rkey = result_key(TRIAL, 1)
    result = store.get(rkey)
    store.put(rkey, b"{}")
    with pytest.raises(Conflict) as err:
        committed.verify(ref)
    assert "result.json differs from the bundle member result.json" in str(err.value)
    assert "uploaded" not in str(err.value)
    store.put(rkey, result)
    committed.verify(ref)


def test_deep_verify_catches_a_lying_index(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, _ = uploaded
    entries = [
        e.model_copy(update={"digest": digest_bytes(b"not the content")})
        if e.path == "output/answer.txt"
        else e
        for e in built.index.entries
    ]
    forged = built.index.model_copy(update={"entries": entries})
    raw = canonical_json(forged)
    store.put(index_key(TRIAL, 1), raw)
    ref = built.ref().model_copy(update={"index_digest": digest_bytes(raw)})
    reader = StoreBundleReader(store)
    reader.verify(ref)  # shallow: objects match the digests the worker reported
    with pytest.raises(Conflict, match=r"answer\.txt"):
        reader.verify(ref, deep=True)


def test_a_frame_larger_than_the_index_frame_size_is_refused_at_commit(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path], make_trial_dir: MakeTrialDir, tmp_path: Path
) -> None:
    """The seek table's frames are bounded by the index's frame size (itself bounded by
    MAX_FRAME_SIZE), so no committed bundle can make a read decompress more (round 4: R4-6)."""
    from nacra.store.seekable import MAX_FRAME_SIZE

    store, built, _ = uploaded  # built with frame_size=1024
    forged = built.index.model_copy(update={"frame_size": 512})
    raw = canonical_json(forged)
    store.put(index_key(TRIAL, 1), raw)
    ref = built.ref().model_copy(update={"index_digest": digest_bytes(raw)})
    with pytest.raises(Conflict, match="frame size") as caught:
        StoreBundleReader(store).verify(ref)
    assert caught.value.details["reason"] == "frame_corrupt"
    with pytest.raises(InvalidRequest, match="frame_size"):
        SeekableBundleBuilder().build(
            TRIAL, make_trial_dir("big"), tmp_path / "o2", created_at=T0, frame_size=MAX_FRAME_SIZE + 1
        )


def test_verify_of_a_warm_tier_bundle_never_waits_on_a_stalled_hot_tier(
    make_trial_dir: MakeTrialDir, tmp_path: Path
) -> None:
    """The optional trajectory is looked for on the tier that holds the bundle, so a warm-only
    trial verifies while the hot tier is skipped (round 4: R4-ST-6)."""
    from nacra.core.errors import Unavailable
    from nacra.store.blobstore import TieredBlobStore

    class Stalled:
        name, role, timeout_s = "hot", "hot", 15.0

        def __init__(self) -> None:
            self.calls = 0

        def _fail(self, *args: object, **kwargs: object) -> object:
            self.calls += 1
            clock[0] += 15.0
            raise Unavailable("blobs", "blob store 'hot': timed out", store="hot")

        get = get_range = exists = size = stat = move = iter_chunks = _fail

    clock = [100.0]
    warm = OpenDalBlobStore("old", "fs", {"root": str(tmp_path / "old")}, role="warm")
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, make_trial_dir(big=20_000), tmp_path / "out", created_at=T0, cas_threshold=8192
    )
    _upload(warm, built)
    hot = Stalled()
    tiered = TieredBlobStore(hot, [warm])  # type: ignore[arg-type]
    tiered.monotonic = lambda: clock[0]  # type: ignore[method-assign]
    with pytest.raises(Unavailable):
        tiered.get("probe/x")  # the stall that makes the hot tier skipped
    calls = hot.calls
    StoreBundleReader(tiered).verify(built.ref(), rehash_cas=True)
    assert hot.calls == calls


def test_an_uncached_index_read_asks_the_store(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, _ = uploaded
    reader = StoreBundleReader(store)
    assert reader.caches_indexes and reader.index(TRIAL, 1) == built.index
    store.delete(index_key(TRIAL, 1))
    assert reader.index(TRIAL, 1) == built.index  # served from the cache
    with pytest.raises(NotFound):
        reader.index(TRIAL, 1, cached=False)


def test_reads_fetch_only_the_needed_frames(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, built, _ = uploaded
    calls: list[tuple[str, int, int]] = []

    class Spy:
        name = "spy"

        def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
            return getattr(store, item)

        def get_range(self, key: str, offset: int, length: int) -> bytes:
            calls.append((key, offset, length))
            return store.get_range(key, offset, length)

    reader = StoreBundleReader(Spy())  # type: ignore[arg-type]
    reader.index(TRIAL)
    reader.read(TRIAL, "output/answer.txt")
    calls.clear()
    reader.read(TRIAL, "output/nested/deeper/notes.md", 2000, 100)
    assert len(calls) == 1 and calls[0][2] < built.bundle_size // 2


def test_rollout_chunk_text_binary_and_boundaries(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path],
) -> None:
    store, _, src = uploaded
    reader = StoreBundleReader(store)
    chunk = rollout_chunk(reader, TRIAL, "output/answer.txt")
    assert chunk.untrusted is True and chunk.encoding == "utf-8" and chunk.data == "42\n" and chunk.eof
    binary = rollout_chunk(reader, TRIAL, "output/bin.dat")
    assert binary.encoding == "base64" and base64.b64decode(binary.data) == bytes(range(256))
    traj = (src / "output/trajectory.json").read_bytes()
    cut = traj.index("✓".encode()) + 1  # inside a 3-byte character
    first = rollout_chunk(reader, TRIAL, "output/trajectory.json", 0, cut)
    assert first.encoding == "utf-8" and first.data.encode() == traj[: cut - 1] and not first.eof
    nxt = rollout_chunk(reader, TRIAL, "output/trajectory.json", len(first.data.encode()), 10**6)
    assert (first.data + nxt.data).encode() == traj[: len(first.data.encode()) + len(nxt.data.encode())]
    capped = rollout_chunk(reader, TRIAL, "output/trajectory.json", 0, 10**6, max_bytes=100)
    assert len(capped.data.encode()) <= 100 and capped.size == len(traj)


def test_rollout_chunk_smaller_than_a_character_still_advances(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path],
) -> None:
    """R8-ST-4: a limit of 1 or 2 bytes at a 3-byte character gave an empty utf-8 chunk with
    next_offset == offset and eof false, so a page-by-page client never advanced. Those bytes now
    come back as base64, and paging with limit 1 or 2 always advances."""
    store, _, src = uploaded
    reader = StoreBundleReader(store)
    traj = (src / "output/trajectory.json").read_bytes()
    at = traj.index("✓".encode())
    for limit in (1, 2):
        chunk = rollout_chunk(reader, TRIAL, "output/trajectory.json", at, limit)
        assert chunk.encoding == "base64" and not chunk.eof
        assert base64.b64decode(chunk.data) == traj[at : at + limit]
    for limit in (1, 2):  # page across the two multi-byte characters
        start = traj.index(b"caf")
        offset, got = start, b""
        while offset < at + 4:
            chunk = rollout_chunk(reader, TRIAL, "output/trajectory.json", offset, limit)
            raw = chunk.data.encode() if chunk.encoding == "utf-8" else base64.b64decode(chunk.data)
            assert raw and not chunk.eof
            got += raw
            offset += len(raw)
        assert got == traj[start:offset]


def test_rollout_chunk_inside_a_character_resyncs(
    make_trial_dir: MakeTrialDir, tmp_path: Path, any_store: OpenDalBlobStore
) -> None:
    """R9-ST-4: a read starting inside a character returned the whole limit as base64, so with a
    limit that is a multiple of the character length every later chunk stayed misaligned. Now the
    first chunk is just the tail of that character and the next one is text again."""
    cjk = "\u6f22\u5b57" * 20_000  # 3-byte characters
    binary = b"\x80\x81" + bytes(range(256)) * 4
    src = make_trial_dir(files={"output/cjk.txt": cjk.encode(), "output/b.dat": binary})
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, src, tmp_path / "out", created_at=T0, cas_threshold=8192, frame_size=1024
    )
    _upload(any_store, built)
    reader = StoreBundleReader(any_store)
    for offset, tail in ((1, 2), (2, 1)):
        first = rollout_chunk(reader, TRIAL, "output/cjk.txt", offset, 30_000)
        assert first.encoding == "base64" and base64.b64decode(first.data) == cjk.encode()[offset:3]
        assert not first.eof and len(base64.b64decode(first.data)) == tail
        nxt = rollout_chunk(reader, TRIAL, "output/cjk.txt", offset + tail, 30_000)
        assert nxt.encoding == "utf-8" and nxt.data == cjk[1 : 1 + 10_000]
    # binary data that merely starts with continuation bytes is still one base64 chunk
    whole = rollout_chunk(reader, TRIAL, "output/b.dat", 0, 4096)
    assert whole.encoding == "base64" and base64.b64decode(whole.data) == binary and whole.eof


def test_rollout_chunk_inside_a_character_resyncs_with_a_small_limit(
    make_trial_dir: MakeTrialDir, tmp_path: Path, any_store: OpenDalBlobStore
) -> None:
    """r10 C18 (R9-ST-4 residual): a chunk starting inside a character resynced only when a whole
    character followed in the same chunk, so with a limit at or below the character length every
    chunk stayed misaligned base64. The tail of the cut character now comes back alone whenever the
    rest starts a character, and paging reaches UTF-8 text by the second chunk."""
    assert chunk_text("\u65e5\u672c".encode()[1:5]) == (b"\x97\xa5", "base64", "l6U=")
    assert chunk_text("\u65e5\u672c".encode()[1:4])[0] == b"\x97\xa5"
    assert chunk_text(b"\x80\xff\x00")[0] == b"\x80\xff\x00"  # binary: one chunk, as before
    cjk = "\u65e5\u672c" * 100
    src = make_trial_dir(files={"output/cjk.txt": cjk.encode()})
    built = SeekableBundleBuilder(level=3).build(TRIAL, src, tmp_path / "out", created_at=T0)
    _upload(any_store, built)
    reader = StoreBundleReader(any_store)
    for limit in (3, 4):
        first = rollout_chunk(reader, TRIAL, "output/cjk.txt", 1, limit)
        assert first.encoding == "base64" and base64.b64decode(first.data) == cjk.encode()[1:3]
        second = rollout_chunk(reader, TRIAL, "output/cjk.txt", 3, limit)
        assert second.encoding == "utf-8" and second.data == "\u672c"


def test_bundle_is_a_plain_tar_zst(uploaded: tuple[OpenDalBlobStore, LocalBundle, Path]) -> None:
    store, _, _ = uploaded
    raw = pyzstd.decompress(store.get(bundle_key(TRIAL, 1)))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
        names = tar.getnames()
    index = BundleIndex.model_validate_json(store.get(index_key(TRIAL, 1)))
    assert names == [e.path for e in index.entries if e.storage is EntryStorage.INLINE]


def test_a_cached_cas_verification_does_not_hide_later_corruption(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    import time

    other = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D"
    builder = SeekableBundleBuilder(level=3)
    built_a = builder.build(
        TRIAL, make_trial_dir("a", big=20_000), tmp_path / "out-a", created_at=T0, cas_threshold=8192
    )
    built_b = builder.build(
        other, make_trial_dir("b", big=20_000), tmp_path / "out-b", created_at=T0, cas_threshold=8192
    )
    (shared,) = built_a.ref().cas
    assert built_b.ref().cas == [shared]
    _upload(fs_store, built_a)
    _upload(fs_store, built_b)
    reader = StoreBundleReader(fs_store)
    reader.verify(built_a.ref())

    time.sleep(0.01)
    path = tmp_path / "store" / cas_key(shared)
    with open(path, "r+b") as f:  # flip one byte; the size stays the same
        f.seek(1000)
        byte = f.read(1)
        f.seek(1000)
        f.write(bytes([byte[0] ^ 0xFF]))
    with pytest.raises(Conflict) as err:
        reader.verify(built_b.ref())
    assert err.value.details["reason"] == "cas_mismatch" and err.value.details["digest"] == shared
    quarantined = err.value.details["quarantined"]
    assert quarantined.startswith("quarantine/" + cas_key(shared) + ".")  # a name of its own
    assert not fs_store.exists(cas_key(shared)) and fs_store.exists(quarantined)  # moved, not deleted
    with pytest.raises(Conflict) as missing:
        reader.verify(built_b.ref())
    assert missing.value.details["reason"] == "cas_missing"
    # the worker uploads the blob again and the commit verifies
    fs_store.put_file(cas_key(shared), built_b.local_path(UploadKind.CAS, shared))
    reader.verify(built_b.ref())


def test_unchanged_cas_blobs_are_not_rehashed(make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store) -> None:
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, make_trial_dir(big=20_000), tmp_path / "out", created_at=T0, cas_threshold=8192
    )
    _upload(fs_store, built)
    (digest,) = built.ref().cas
    reads: list[str] = []

    class Counting:
        name = "counting"

        def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
            return getattr(fs_store, item)

        def iter_chunks(self, key: str, chunk_size: int, **kw):  # type: ignore[no-untyped-def]
            reads.append(key)
            return fs_store.iter_chunks(key, chunk_size, **kw)

    reader = StoreBundleReader(Counting())  # type: ignore[arg-type]
    reader.verify(built.ref())
    reader.verify(built.ref())
    assert reads.count(cas_key(digest)) == 1


def test_a_tampered_index_is_refused_against_the_committed_digest(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path],
) -> None:
    store, built, _ = uploaded
    ref = built.ref()
    reader = StoreBundleReader(store, committed_ref=lambda t: ref if t == TRIAL else None)
    assert reader.read(TRIAL, "output/answer.txt") == b"42\n"
    entries = built.index.entries
    answer = next(e for e in entries if e.path == "output/answer.txt")
    trial_json = next(e for e in entries if e.path == "trial.json")
    forged = built.index.model_copy(
        update={
            "entries": [
                e.model_copy(update={"offset": trial_json.offset}) if e.path == answer.path else e
                for e in entries
            ]
        }
    )
    store.put(index_key(TRIAL, 1), canonical_json(forged))
    fresh = StoreBundleReader(store, committed_ref=lambda t: ref if t == TRIAL else None)
    with pytest.raises(Conflict) as err:
        fresh.read(TRIAL, "output/answer.txt")
    assert err.value.details["reason"] == "index_mismatch"
    with pytest.raises(Conflict):
        fresh.index(TRIAL)
    # a reader with no committed ref cannot tell, but a whole-member read still checks the digest
    with pytest.raises(Conflict) as member:
        StoreBundleReader(store).read(TRIAL, "output/answer.txt")
    assert member.value.details["reason"] == "member_mismatch"


def test_whole_member_reads_check_the_cas_digest(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path],
) -> None:
    store, built, _ = uploaded
    big = built.index.find("output/big.bin")
    assert big is not None and big.storage is EntryStorage.CAS
    key = cas_key(big.digest)
    good = store.get(key)
    store.put(key, good[:1000] + bytes([good[1000] ^ 0xFF]) + good[1001:])
    reader = StoreBundleReader(store)
    assert reader.read(TRIAL, "output/big.bin", 960, 64) != good[960:1024]  # partial reads are not checked
    with pytest.raises(Conflict) as err:
        reader.read(TRIAL, "output/big.bin", 0, big.size)
    assert err.value.details["reason"] == "cas_mismatch" and err.value.details["digest"] == big.digest


def test_reads_in_one_frame_fetch_it_once(make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store) -> None:
    files = {f"output/small/{i:03d}.txt": f"member {i}\n".encode() for i in range(200)}
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, make_trial_dir(files=files), tmp_path / "out", created_at=T0, frame_size=1 << 20
    )
    _upload(fs_store, built)
    fetched: list[int] = []

    class Counting:
        name = "counting"

        def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
            return getattr(fs_store, item)

        def get_range(self, key: str, offset: int, length: int) -> bytes:
            if key == bundle_key(TRIAL, 1):
                fetched.append(length)
            return fs_store.get_range(key, offset, length)

    reader = StoreBundleReader(Counting())  # type: ignore[arg-type]
    reader.index(TRIAL)
    reader.read(TRIAL, "output/small/000.txt")
    fetched.clear()
    for i in range(200):
        assert reader.read(TRIAL, f"output/small/{i:03d}.txt") == files[f"output/small/{i:03d}.txt"]
    assert fetched == []  # every member came from the cached frame


def test_deep_verify_rehashes_cas_blobs_even_when_unchanged(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store
) -> None:
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, make_trial_dir(big=20_000), tmp_path / "out", created_at=T0, cas_threshold=8192
    )
    _upload(fs_store, built)
    (digest,) = built.ref().cas
    reader = StoreBundleReader(fs_store)
    reader.verify(built.ref())
    stamp = fs_store.fingerprint(cas_key(digest))
    path = tmp_path / "store" / cas_key(digest)
    st = path.stat()
    data = bytearray(path.read_bytes())
    data[10] ^= 0xFF
    path.write_bytes(bytes(data))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # bit rot that keeps size and mtime
    assert fs_store.fingerprint(cas_key(digest)) == stamp
    reader.verify(built.ref())  # the cheap check trusts the unchanged stamp
    with pytest.raises(Conflict) as err:
        reader.verify(built.ref(), deep=True)
    assert err.value.details["reason"] == "cas_mismatch"


# ------------------------------------------------------------------ quarantine races (review round 2)


def _corrupt(path: Path) -> None:
    import time

    time.sleep(0.01)  # a new modification time: the store reports a new fingerprint
    with open(path, "r+b") as f:  # flip one byte; the size stays the same
        f.seek(1000)
        byte = f.read(1)
        f.seek(1000)
        f.write(bytes([byte[0] ^ 0xFF]))


def _shared_pair(make_trial_dir: MakeTrialDir, tmp_path: Path) -> tuple[LocalBundle, LocalBundle, str]:
    other = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D"
    builder = SeekableBundleBuilder(level=3)
    built_a = builder.build(
        TRIAL, make_trial_dir("a", big=20_000), tmp_path / "out-a", created_at=T0, cas_threshold=8192
    )
    built_b = builder.build(
        other, make_trial_dir("b", big=20_000), tmp_path / "out-b", created_at=T0, cas_threshold=8192
    )
    (shared,) = built_a.ref().cas
    assert built_b.ref().cas == [shared]
    return built_a, built_b, shared


def test_every_quarantine_keeps_its_own_copy(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    built_a, built_b, shared = _shared_pair(make_trial_dir, tmp_path)
    _upload(fs_store, built_a)
    _upload(fs_store, built_b)
    reader = StoreBundleReader(fs_store)
    moved = []
    for _ in range(2):
        _corrupt(tmp_path / "store" / cas_key(shared))
        with pytest.raises(Conflict) as err:
            reader.verify(built_a.ref())
        moved.append(err.value.details["quarantined"])
        fs_store.put_file(cas_key(shared), built_a.local_path(UploadKind.CAS, shared))  # uploaded again
    assert moved[0] != moved[1] and all(m.startswith("quarantine/" + cas_key(shared) + ".") for m in moved)
    assert all(fs_store.exists(m) for m in moved)  # the second move did not overwrite the first copy
    reader.verify(built_b.ref())


def test_a_blob_uploaded_again_while_it_was_hashed_is_not_quarantined(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    """Commit B hashes the corrupt bytes while commit A's worker uploads the good blob again: B must
    not move A's good copy away."""
    import time

    built_a, built_b, shared = _shared_pair(make_trial_dir, tmp_path)
    _upload(fs_store, built_a)
    _upload(fs_store, built_b)
    _corrupt(tmp_path / "store" / cas_key(shared))
    good = built_a.local_path(UploadKind.CAS, shared)

    class ReuploadDuringHash:
        name = "reupload"
        done = False

        def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
            return getattr(fs_store, item)

        def iter_chunks(self, key: str, chunk_size: int, **kw):  # type: ignore[no-untyped-def]
            chunks = list(fs_store.iter_chunks(key, chunk_size, **kw))  # the old (corrupt) bytes
            if key == cas_key(shared) and not ReuploadDuringHash.done:
                ReuploadDuringHash.done = True
                time.sleep(0.01)
                fs_store.put_file(key, good)  # the other worker's upload lands meanwhile
            return iter(chunks)

    reader = StoreBundleReader(ReuploadDuringHash())  # type: ignore[arg-type]
    with pytest.raises(Conflict) as err:
        reader.verify(built_b.ref())
    assert err.value.details["reason"] == "cas_changed"
    assert fs_store.exists(cas_key(shared)) and not list(fs_store.list("quarantine/"))
    reader.verify(built_b.ref())  # committing again finds the good copy
    reader.verify(built_a.ref())


def test_verifications_of_one_blob_run_one_at_a_time(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    import threading

    built_a, built_b, shared = _shared_pair(make_trial_dir, tmp_path)
    _upload(fs_store, built_a)
    _upload(fs_store, built_b)
    _corrupt(tmp_path / "store" / cas_key(shared))
    state = {"inside": 0, "most": 0}
    lock = threading.Lock()
    entered = threading.Event()

    class Slow:
        name = "slow"

        def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
            return getattr(fs_store, item)

        def iter_chunks(self, key: str, chunk_size: int, **kw):  # type: ignore[no-untyped-def]
            if key != cas_key(shared):
                return fs_store.iter_chunks(key, chunk_size, **kw)
            with lock:
                state["inside"] += 1
                state["most"] = max(state["most"], state["inside"])
            entered.set()
            chunks = list(fs_store.iter_chunks(key, chunk_size, **kw))
            threading.Event().wait(0.2)  # long enough for the other thread to arrive
            with lock:
                state["inside"] -= 1
            return iter(chunks)

    reader = StoreBundleReader(Slow())  # type: ignore[arg-type]
    reasons: list[str] = []

    def commit(built: LocalBundle) -> None:
        try:
            reader.verify(built.ref())
            reasons.append("ok")
        except Conflict as exc:
            reasons.append(str(exc.details.get("reason")))

    first = threading.Thread(target=commit, args=(built_a,))
    first.start()
    entered.wait(5)
    second = threading.Thread(target=commit, args=(built_b,))
    second.start()
    first.join(10)
    second.join(10)
    assert state["most"] == 1  # never two hashes of the blob at once
    assert sorted(reasons) == ["cas_mismatch", "cas_missing"]  # one quarantines, the other re-uploads
    assert len(list(fs_store.list("quarantine/"))) == 1


class _CountingOp:
    """An OpenDAL operator that counts the requests made per key (metadata and reads)."""

    def __init__(self, op: object) -> None:
        self._op = op
        self.calls: list[tuple[str, str]] = []

    def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
        target = getattr(self._op, item)
        if item not in ("stat", "exists", "read"):
            return target

        def counted(key: str, *args: object, **kwargs: object) -> object:
            self.calls.append((item, key))
            return target(key, *args, **kwargs)

        return counted

    def count(self, key: str, *ops: str) -> int:
        return sum(1 for op, k in self.calls if k == key and op in ops)


def test_verify_stats_each_object_once(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    from nacra.store.blobstore import TieredBlobStore

    built = SeekableBundleBuilder(level=3).build(
        TRIAL,
        make_trial_dir(big=20_000, files={"output/trajectory.json": b'{"steps": []}'}),
        tmp_path / "out",
        created_at=T0,
        cas_threshold=8192,
        trajectory="output/trajectory.json",
    )
    tier = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "store")})
    _upload(tier, built)
    counting = _CountingOp(tier._op)
    tier._op = counting  # type: ignore[assignment]
    reader = StoreBundleReader(TieredBlobStore(tier))
    ref = built.ref()
    (cas,) = ref.cas
    reader.verify(ref)
    keys = {
        "bundle": ref.key,
        "cas": cas_key(cas),
        "index": index_key(TRIAL, 1),
        "result": result_key(TRIAL, 1),
    }
    for what, key in keys.items():  # at most one metadata request per object, no exists probes
        assert counting.count(key, "stat", "exists") <= 1, (what, counting.calls)
    assert counting.count(ref.key, "stat", "exists") == 1
    assert counting.count(ref.key, "read") == 1  # one chunk; the seek table comes from its tail
    assert counting.count(cas_key(cas), "read") == 1
    # a second commit that references the unchanged blob: one metadata request, no read
    counting.calls.clear()
    reader.verify(ref)
    assert counting.count(cas_key(cas), "stat", "exists") == 1 and counting.count(cas_key(cas), "read") == 0


def test_a_committed_trials_missing_object_is_reported_missing(
    uploaded: tuple[OpenDalBlobStore, LocalBundle, Path],
) -> None:
    store, built, _ = uploaded
    ref = built.ref()
    at_commit = StoreBundleReader(store)  # the check before trial.committed: nothing is committed
    committed = StoreBundleReader(store, committed_ref=lambda t: ref if t == TRIAL else None)
    committed.verify(ref)
    store.delete(result_key(TRIAL, 1))
    with pytest.raises(Conflict) as lost:
        committed.verify(ref)  # a store verify of the committed trial
    assert lost.value.details["reason"] == "missing"
    assert "was committed but is missing from the store" in lost.value.message
    with pytest.raises(Conflict) as never:
        at_commit.verify(ref)
    assert "was not uploaded" in never.value.message and "reason" not in never.value.details
    (cas,) = ref.cas
    _upload(store, built)
    store.delete(cas_key(cas))
    with pytest.raises(Conflict) as blob:
        committed.verify(ref)
    assert blob.value.details["reason"] == "cas_missing"
    assert "was committed but is missing from the store" in blob.value.message


# ------------------------------------------------------------- round 6: CAS read-ahead (R6-ST-2)


def _cas_member(make_trial_dir: MakeTrialDir, tmp_path: Path, store: OpenDalBlobStore, size: int) -> bytes:
    data = os.urandom(size)
    built = SeekableBundleBuilder(level=3).build(
        TRIAL,
        make_trial_dir(files={"output/blob.bin": data}),
        tmp_path / "out",
        created_at=T0,
        cas_threshold=8192,
    )
    _upload(store, built)
    entry = built.index.find("output/blob.bin")
    assert entry is not None and entry.storage is EntryStorage.CAS
    return data


class _CountingRanges:
    """A store that records the CAS range reads (key, offset, length)."""

    name = "counting"

    def __init__(self, inner: OpenDalBlobStore) -> None:
        self.inner = inner
        self.cas: list[tuple[int, int]] = []

    def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
        return getattr(self.inner, item)

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        if key.startswith("cas/"):
            self.cas.append((offset, length))
        return self.inner.get_range(key, offset, length)


def test_sequential_cas_chunk_reads_share_one_backend_range(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading a CAS member in rollout_read_max_bytes (64 KiB) chunks costs one backend range
    request per 4 MiB window, not one per chunk (S3: 77 ms each, 128 MiB in about 2.5 minutes):
    the first chunk is fetched as asked, and the read that continues it fetches its window."""
    from nacra.store import reader as reader_mod

    data = _cas_member(make_trial_dir, tmp_path, fs_store, (1 << 20) + 12_345)
    counting = _CountingRanges(fs_store)
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    chunk = 64 * 1024
    got = b"".join(reader.read(TRIAL, "output/blob.bin", off, chunk) for off in range(0, len(data), chunk))
    assert got == data
    assert counting.cas == [(0, chunk), (0, len(data))]  # then one window holds the whole blob
    # windows are aligned and fetched once each; a read across two windows fetches both at once
    monkeypatch.setattr(reader_mod, "_CAS_WINDOW", 256 * 1024)
    counting.cas.clear()
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    got = b"".join(reader.read(TRIAL, "output/blob.bin", off, chunk) for off in range(0, len(data), chunk))
    assert got == data
    assert [off for off, _ in counting.cas] == [0, 0, 256 << 10, 512 << 10, 768 << 10, 1 << 20]
    counting.cas.clear()
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    start = (256 << 10) - 30
    assert reader.read(TRIAL, "output/blob.bin", start, 20) == data[start : start + 20]
    assert reader.read(TRIAL, "output/blob.bin", start + 20, 20) == data[start + 20 : start + 40]
    assert counting.cas == [(start, 20), (0, 512 << 10)]
    # a whole-member read fetches just the member and checks it against the digest
    counting.cas.clear()
    assert reader.read(TRIAL, "output/blob.bin", 0, len(data)) == data
    assert counting.cas == [(0, len(data))]


def test_cas_read_ahead_respects_the_cache_budget(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-ahead windows count against the frame cache's byte budget: they are evicted like
    frames, and a cache too small for one window reads only the bytes asked for."""
    from nacra.store import reader as reader_mod

    monkeypatch.setattr(reader_mod, "_CAS_WINDOW", 128 * 1024)
    data = _cas_member(make_trial_dir, tmp_path, fs_store, 1 << 20)
    counting = _CountingRanges(fs_store)
    chunk = 32 * 1024
    reader = StoreBundleReader(counting, frame_cache_bytes=256 * 1024)  # type: ignore[arg-type]
    for off in range(0, len(data), chunk):
        assert reader.read(TRIAL, "output/blob.bin", off, chunk) == data[off : off + chunk]
        assert reader._frames._bytes <= 256 * 1024
    assert len(counting.cas) == 9  # the first chunk, then one per window
    counting.cas.clear()
    assert reader.read(TRIAL, "output/blob.bin", 0, chunk) == data[:chunk]  # evicted: fetched again
    assert reader.read(TRIAL, "output/blob.bin", chunk, chunk) == data[chunk : 2 * chunk]
    assert counting.cas == [(0, chunk), (0, 128 * 1024)]
    counting.cas.clear()
    small = StoreBundleReader(counting, frame_cache_bytes=64 * 1024)  # type: ignore[arg-type]
    for off in range(0, 4 * chunk, chunk):
        assert small.read(TRIAL, "output/blob.bin", off, chunk) == data[off : off + chunk]
    assert counting.cas == [(off, chunk) for off in range(0, 4 * chunk, chunk)]
    assert small._frames._bytes == 0


def test_a_quarantined_cas_blob_leaves_no_read_ahead_window(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    """Partial reads of a corrupt blob cache its window (the second continues the first); the
    verification that quarantines the blob drops it, so reads of the copy uploaded again return its
    bytes."""
    built_a, _, shared = _shared_pair(make_trial_dir, tmp_path)
    _upload(fs_store, built_a)
    good = fs_store.get(cas_key(shared))
    _corrupt(tmp_path / "store" / cas_key(shared))
    reader = StoreBundleReader(fs_store)
    reader.read(TRIAL, "output/big.bin", 970, 20)
    assert reader.read(TRIAL, "output/big.bin", 990, 20) != good[990:1010]  # partial reads are not checked
    assert reader._frames._bytes > 0  # the window
    with pytest.raises(Conflict):
        reader.verify(built_a.ref())
    assert reader._frames._bytes == 0
    fs_store.put_file(cas_key(shared), built_a.local_path(UploadKind.CAS, shared))  # uploaded again
    assert reader.read(TRIAL, "output/big.bin", 990, 20) == good[990:1010]


def test_scattered_partial_cas_reads_fetch_only_what_they_ask_for(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 6 review: a first or scattered partial read of a CAS blob (peeking at its head or its
    tail) fetches only its bytes and caches nothing, so it neither amplifies the transfer to a whole
    window nor evicts the frames other reads use; a read that continues it reads ahead."""
    from nacra.store import reader as reader_mod

    monkeypatch.setattr(reader_mod, "_CAS_WINDOW", 256 * 1024)
    data = _cas_member(make_trial_dir, tmp_path, fs_store, 1 << 20)
    counting = _CountingRanges(fs_store)
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    for off in (0, len(data) - 4096, 300_000, 0):
        assert reader.read(TRIAL, "output/blob.bin", off, 4096) == data[off : off + 4096]
    assert counting.cas == [(0, 4096), (len(data) - 4096, 4096), (300_000, 4096), (0, 4096)]
    assert reader._frames._bytes == 0
    counting.cas.clear()
    # two passes through the blob at once: each continuation is recognised
    for off in (4096, 304_096):
        assert reader.read(TRIAL, "output/blob.bin", off, 4096) == data[off : off + 4096]
    assert counting.cas == [(0, 256 << 10), (256 << 10, 256 << 10)]


# ------------------------------------------------- round 7: a frame's compressed size is bounded


class _AllRanges:
    """A store that records every range read (key, offset, length)."""

    name = "counting"

    def __init__(self, inner: OpenDalBlobStore) -> None:
        self.inner = inner
        self.ranges: list[tuple[str, int, int]] = []

    def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
        return getattr(self.inner, item)

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        self.ranges.append((key, offset, length))
        return self.inner.get_range(key, offset, length)


def _pad_last_frame(built: LocalBundle, junk: int) -> bytes:
    """The bundle with ``junk`` random bytes after its last frame, and a seek table that counts them
    into that frame (what a hand-built bundle can claim)."""
    import struct

    from nacra.store.seekable import FOOTER_SIZE, SeekTable

    original = built.bundle_path.read_bytes()
    size = SeekTable.table_size_from_footer(original[-FOOTER_SIZE:])
    table = SeekTable.parse(original[-size:])
    raw = bytearray(original[-size:])
    pos = 8 + (table.frames - 1) * (12 if table.checksums else 8)
    c_size, d_size = struct.unpack_from("<II", raw, pos)
    struct.pack_into("<II", raw, pos, c_size + junk, d_size)
    return original[:-size] + os.urandom(junk) + bytes(raw)


def test_verify_refuses_an_oversized_compressed_frame(
    make_trial_dir: MakeTrialDir, tmp_path: Path, mem_store: OpenDalBlobStore
) -> None:
    """R7-RT-1: a seek table that gives a frame 8 MiB of junk after its zstd frame passed the commit
    check (only decompressed sizes were bounded), and every read of a 6-byte member in that frame
    then fetched the whole 8 MiB. The commit check now refuses it (frame_corrupt, from the seek
    table), and a read fetches the footer and the seek table, never the frame."""
    src = make_trial_dir(files={"output/log.txt": b"hello\n"})
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, src, tmp_path / "out", created_at=T0, cas_threshold=8192
    )
    _upload(mem_store, built)
    crafted = _pad_last_frame(built, 8 << 20)
    key = bundle_key(TRIAL, 1)
    mem_store.put(key, crafted)
    ref = built.ref().model_copy(update={"digest": digest_bytes(crafted), "size": len(crafted)})
    with pytest.raises(Conflict) as refused:
        StoreBundleReader(mem_store).verify(ref)  # the commit check
    details = refused.value.details
    assert details["reason"] == "frame_corrupt" and details["key"] == key
    assert "can compress to" in refused.value.message
    counting = _AllRanges(mem_store)
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    for _ in range(2):  # a refused table is not cached: each read asks again, as cheaply
        with pytest.raises(Conflict) as read:
            reader.read(TRIAL, "output/log.txt", 0, 6)
        assert read.value.details["reason"] == "frame_corrupt"
    fetched = [length for k, _, length in counting.ranges if k == key]
    assert fetched and max(fetched) < 4096, fetched  # the footer and the seek table only


# ------------------------------------------- round 7: read-ahead across trimmed UTF-8 characters


def test_read_ahead_continues_across_a_trimmed_utf8_character(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    """R7-ST-1: rollout_chunk returns a 64 KiB chunk without the 3-byte character its cap cut, so the
    client's next offset is 1-2 bytes before the end the reader recorded; that read never counted as
    continuing and every chunk of CJK text was its own backend request (193 for 12 MiB). A read that
    starts up to 3 bytes before a recorded end continues it: one request per 4 MiB window again."""
    import math

    text = ("中文日本語한국어" * 100_000).encode()[: 2 << 20]
    text = text[: len(text) - len(text) % 3]
    built = SeekableBundleBuilder(level=3).build(
        TRIAL,
        make_trial_dir(files={"output/cjk.txt": text}),
        tmp_path / "out",
        created_at=T0,
        cas_threshold=8192,
    )
    _upload(fs_store, built)
    counting = _CountingRanges(fs_store)
    reader = StoreBundleReader(counting)  # type: ignore[arg-type]
    offset, got, chunks = 0, b"", 0
    while True:  # what `nacra rollout read --all` does: next offset = offset + bytes returned
        chunk = rollout_chunk(reader, TRIAL, "output/cjk.txt", offset, 65536)
        piece = chunk.data.encode()
        got += piece
        offset += len(piece)
        chunks += 1
        if chunk.eof:
            break
    assert got == text and chunks > 30
    assert len(counting.cas) <= math.ceil(len(text) / (4 << 20)) + 1, counting.cas
    # a read that starts more than 3 bytes before the last end is no continuation
    counting.cas.clear()
    fresh = StoreBundleReader(counting)  # type: ignore[arg-type]
    fresh.read(TRIAL, "output/cjk.txt", 0, 4096)
    fresh.read(TRIAL, "output/cjk.txt", 4096 - 4, 4096)
    assert counting.cas == [(0, 4096), (4092, 4096)] and fresh._frames._bytes == 0


# ------------------------------------------- round 7: a verification drops cached CAS windows


def test_a_passing_deep_verify_drops_cached_read_ahead_windows(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    """R7-ST-2: read-ahead windows cached from a corrupt copy outlived a repair: after the store copy
    was good again and `store verify --deep` passed, reads still returned the corrupt cached bytes
    (and pointed at that same verify). A verification that re-hashes a blob drops its windows, pass
    or fail, so the next read comes from the store."""
    built_a, _, shared = _shared_pair(make_trial_dir, tmp_path)
    _upload(fs_store, built_a)
    path = tmp_path / "store" / cas_key(shared)
    good = path.read_bytes()
    _corrupt(path)
    reader = StoreBundleReader(fs_store)
    reader.read(TRIAL, "output/big.bin", 970, 20)
    assert reader.read(TRIAL, "output/big.bin", 990, 20) != good[990:1010]  # served from the window
    assert reader._frames._bytes > 0
    path.write_bytes(good)  # the store copy is repaired (bit rot flipped back, a copy restored)
    assert reader.read(TRIAL, "output/big.bin", 990, 20) != good[990:1010]  # still the cached window
    reader.verify(built_a.ref(), deep=True)  # passes: the store copy is good
    assert reader._frames._bytes == 0
    assert reader.read(TRIAL, "output/big.bin", 990, 20) == good[990:1010]
    # a re-hash for one trial (rehash_cas, what `store verify --trial` runs) drops them too
    _corrupt(path)
    reader.read(TRIAL, "output/big.bin", 970, 20)
    reader.read(TRIAL, "output/big.bin", 990, 20)
    assert reader._frames._bytes > 0
    path.write_bytes(good)
    reader.verify(built_a.ref(), rehash_cas=True)
    assert reader._frames._bytes == 0
    assert reader.read(TRIAL, "output/big.bin", 990, 20) == good[990:1010]


def test_verify_refuses_frames_smaller_than_the_index_frame_size(
    make_trial_dir: MakeTrialDir, tmp_path: Path, mem_store: OpenDalBlobStore
) -> None:
    """R7 review: a hand-built bundle could put many small frames between two real ones, so one short
    read across them fetched every frame in between (each within its own compress bound). The
    commit check now holds a bundle to the layout the builder writes: every frame but the last holds
    exactly the index's frame size. Here the bundle is built with 512-byte frames and its index
    claims 1024 (so no frame is larger than the index allows): the check refuses it, naming frame 0."""
    src = make_trial_dir(files={"output/log.txt": os.urandom(6000)})
    built = SeekableBundleBuilder(level=3).build(
        TRIAL, src, tmp_path / "out", created_at=T0, cas_threshold=1 << 20, frame_size=512
    )
    _upload(mem_store, built)
    StoreBundleReader(mem_store).verify(built.ref())  # the builder's own layout passes
    forged = built.index.model_copy(update={"frame_size": 1024})
    raw = canonical_json(forged)
    mem_store.put(index_key(TRIAL, 1), raw)
    ref = built.ref().model_copy(update={"index_digest": digest_bytes(raw)})
    with pytest.raises(Conflict) as refused:
        StoreBundleReader(mem_store).verify(ref)
    details = refused.value.details
    assert details["reason"] == "frame_corrupt" and details["frame"] == 0
    assert details["current"] == 512 and details["expected"] == 1024
    assert "every frame but the last" in refused.value.message
