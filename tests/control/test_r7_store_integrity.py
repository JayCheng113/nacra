"""Store integrity through the control plane with the real blob store and bundle reader (round 7):
seek-table bounds at commit and on read, which verify pass closes which issue, read-ahead over
trimmed UTF-8 chunks, and reads of trials whose CAS blob is in quarantine."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import pytest
from control_fakes import ALICE, WORKER, Env, host_facts, spec
from test_store_issues_r2 import _build, _run, _store_env, _upload

from nacra.core.api import TrialAssignment
from nacra.core.bundle import BundleRef, ScrubReport
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.errors import Conflict
from nacra.core.ids import digest_bytes
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, Trial, TrialState
from nacra.store.seekable import FOOTER_SIZE, SeekTable

pytestmark = pytest.mark.usefixtures("small_frames")  # test_store_issues_r2._build uses 4 KiB frames


@pytest.fixture
def store_env(config: NacraConfig, clock: FakeClock, tmp_path: Path) -> Iterator[Env]:
    environment = _store_env(config, clock, tmp_path)
    yield environment
    environment.plane.close()


def _pad_last_frame(original: bytes, junk: int) -> bytes:
    """A bundle with ``junk`` zero bytes after its last frame, counted into that frame by the seek
    table (what a worker that builds its bundle by hand can upload)."""
    size = SeekTable.table_size_from_footer(original[-FOOTER_SIZE:])
    table = SeekTable.parse(original[-size:])
    raw = bytearray(original[-size:])
    pos = 8 + (table.frames - 1) * (12 if table.checksums else 8)
    c_size, d_size = struct.unpack_from("<II", raw, pos)
    struct.pack_into("<II", raw, pos, c_size + junk, d_size)
    return original[:-size] + bytes(junk) + bytes(raw)


def _commit_ref(env: Env, assignment: TrialAssignment, ref: BundleRef) -> Trial:
    trial = assignment.trial
    return (
        env.api(WORKER)
        .commit_trial(
            trial.id,
            assignment.lease.id,
            assignment.lease.epoch,
            outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
            classification=Classification(kind=ClassKind.OK),
            bundle=ref,
            scrub=ScrubReport(clean=True, scanned_files=2),
            facts_digest=host_facts().digest(),
            op_id=env.op("trial.commit"),
        )
        .result
    )


# ================================================================ C02: seek-table bounds


def test_commit_of_an_oversized_frame_is_refused(store_env: Env, tmp_path: Path) -> None:
    """R7-RT-1: a worker committed a bundle whose seek table gave a frame 128 MiB of compressed bytes
    for 1 MiB of content, and every viewer read of a member in it loaded the whole frame into
    nacrad. The commit is refused (frame_corrupt), so no such bundle is committed."""
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    built = _build(env, assignment.trial, tmp_path, {"output/log.txt": b"hello\n"})
    _upload(env, built)
    crafted = _pad_last_frame(built.bundle_path.read_bytes(), 1 << 20)
    key = built.ref().key
    env.blobs.put(key, crafted)
    forged = built.ref().model_copy(update={"digest": digest_bytes(crafted), "size": len(crafted)})
    with pytest.raises(Conflict) as refused:
        _commit_ref(env, assignment, forged)
    assert refused.value.details["reason"] == "frame_corrupt" and refused.value.details["key"] == key
    assert env.api(ALICE).trial_get(assignment.trial.id).state is not TrialState.COMMITTED
    assert not env.plane.events.read(0, ["store.corrupt"])  # nothing committed was damaged
    _upload(env, built)  # the worker's own bundle, uploaded again, commits
    assert _commit_ref(env, assignment, built.ref()).state is TrialState.COMMITTED


def test_a_read_of_a_committed_oversized_frame_is_refused_from_the_seek_table(
    store_env: Env, tmp_path: Path
) -> None:
    """A committed bundle whose seek table was damaged since is refused on read from its seek table,
    recorded once as a frame issue, and found by a plain store verify too."""
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path, {"output/log.txt": b"hello\n"})
    assert committed.bundle is not None
    path = tmp_path / "store" / committed.bundle.key
    path.write_bytes(_pad_last_frame(path.read_bytes(), 1 << 20))
    env.bundles.invalidate()  # type: ignore[attr-defined]
    owner = env.api(ALICE)
    for _ in range(2):
        with pytest.raises(Conflict) as err:
            owner.rollout_read(committed.id, "output/log.txt")
        assert err.value.details["reason"] == "frame_corrupt"
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.subject == committed.id and corrupt.data["what"] == "bundle frame"
    assert [f.reason for f in owner.store_verify().failed] == ["mismatch"]  # changed since commit


# ================================================================ C04: which pass closes which issue


def _commit_corrupt_frame(env: Env, host: str, root: Path) -> Trial:
    """A trial committed with a bundle its worker built with a corrupt frame 0: the bytes match the
    committed digest, so only decompressing the frame shows it."""
    assignment = env.lease(host)
    assert assignment is not None
    built = _build(env, assignment.trial, root, {"output/notes.txt": b"lorem ipsum dolor " * 2000})
    _upload(env, built)
    crafted = bytearray(built.bundle_path.read_bytes())
    crafted[40] ^= 0xFF  # inside frame 0 (frames carry a content checksum)
    env.blobs.put(built.ref().key, bytes(crafted))
    ref = built.ref().model_copy(update={"digest": digest_bytes(bytes(crafted)), "size": len(crafted)})
    committed = _commit_ref(env, assignment, ref)
    assert committed.state is TrialState.COMMITTED  # a plain check cannot see it
    return committed


def _store_items(env: Env) -> list[str]:
    return [a.summary for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "store"]


def test_a_non_deep_pass_keeps_a_read_found_frame_issue_open(store_env: Env, tmp_path: Path) -> None:
    """R7-RT-2: a read found frame_corrupt and opened store.corrupt; the plain `store verify` that
    brief advised re-hashed the bundle against the digest its worker committed, reported 1 ok and
    closed the issue (store.repaired) while every read still failed. A plain pass now keeps such an
    issue open and lists the trial as failed (needs_deep); the read's fix and brief name --deep."""
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _commit_corrupt_frame(env, host, tmp_path)
    owner = env.api(ALICE)
    with pytest.raises(Conflict) as err:
        owner.rollout_read(committed.id, "trial.json")
    assert err.value.details["reason"] == "frame_corrupt"
    assert f"`nacra store verify --trial {committed.id} --deep`" in err.value.details["fix"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.data["what"] == "bundle frame" and corrupt.data["reason"] == "frame_corrupt"
    (item,) = _store_items(env)
    assert f"check again with `nacra store verify --trial {committed.id} --deep`" in item
    # the check and its note come before the quoted (untrusted) error (round 11, C04)
    assert "(only --deep re-checks a frame or member); its error (" in item
    report = owner.store_verify()  # a plain pass over every committed trial
    assert report.ok == 0 and [(f.trial, f.reason) for f in report.failed] == [(committed.id, "needs_deep")]
    assert f"nacra store verify --trial {committed.id} --deep" in report.failed[0].error
    assert not env.plane.events.read(0, ["store.repaired"])  # still open
    assert len(_store_items(env)) == 1


def test_verify_trial_runs_deep_for_a_read_found_frame_issue(store_env: Env, tmp_path: Path) -> None:
    """`store verify --trial T` of a trial with an open frame or member issue runs the deep check,
    the only one that can see it: it fails while the frame is corrupt, and closes the issue once the
    store copy is good again; a plain pass never does."""
    env = store_env
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    built_by_worker = _commit_corrupt_frame(env, host, tmp_path)
    owner = env.api(ALICE)
    with pytest.raises(Conflict):
        owner.rollout_read(built_by_worker.id, "trial.json")
    report = owner.store_verify(trial=built_by_worker.id)
    assert report.deep and [f.reason for f in report.failed] == ["frame_corrupt"]
    # a frame damaged in the store after commit, found by a read: the store copy is restored
    committed = _run(env, host, tmp_path, {"output/notes.txt": b"lorem ipsum dolor " * 2000})
    assert committed.bundle is not None
    path = tmp_path / "store" / committed.bundle.key
    good = path.read_bytes()
    bad = bytearray(good)
    bad[40] ^= 0xFF
    path.write_bytes(bytes(bad))
    env.bundles.invalidate()  # type: ignore[attr-defined]
    with pytest.raises(Conflict):
        owner.rollout_read(committed.id, "trial.json")
    path.write_bytes(good)
    plain = owner.store_verify()
    assert sorted((f.trial, f.reason) for f in plain.failed) == sorted(
        [(built_by_worker.id, "needs_deep"), (committed.id, "needs_deep")]
    )
    assert not env.plane.events.read(0, ["store.repaired"])
    report = owner.store_verify(trial=committed.id)
    assert report.deep and report.ok == 1 and not report.failed
    (repaired,) = env.plane.events.read(0, ["store.repaired"])
    assert repaired.subject == committed.id
    assert owner.rollout_read(committed.id, "trial.json").data


def test_a_deep_found_member_issue_is_closed_only_by_a_deep_pass(store_env: Env, tmp_path: Path) -> None:
    """A member mismatch that `store verify --deep` found (a bundle its worker built with a member
    that does not match the index) is not closed by a later plain pass either."""
    from nacra.core.bundle import index_key
    from nacra.core.ids import canonical_json

    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    built = _build(env, assignment.trial, tmp_path, {"output/answer.txt": b"42\n"})
    _upload(env, built)
    entries = [
        e.model_copy(update={"digest": digest_bytes(b"43\n")}) if e.path == "output/answer.txt" else e
        for e in built.index.entries
    ]
    raw = canonical_json(built.index.model_copy(update={"entries": entries}))
    env.blobs.put(index_key(assignment.trial.id, assignment.trial.attempt), raw)
    committed = _commit_ref(
        env, assignment, built.ref().model_copy(update={"index_digest": digest_bytes(raw)})
    )
    owner = env.api(ALICE)
    deep = owner.store_verify(deep=True)
    assert [f.reason for f in deep.failed] == ["member_mismatch"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.data["reason"] == "member_mismatch"
    assert [f.reason for f in owner.store_verify().failed] == ["needs_deep"]
    assert not env.plane.events.read(0, ["store.repaired"])
    assert f"`nacra store verify --trial {committed.id} --deep`" in _store_items(env)[0]


# ================================================================ C07: read-ahead over trimmed UTF-8


class _Counting:
    """The blob store, recording every range read (key, offset, length)."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.ranges: list[tuple[str, int, int]] = []

    def get_range(self, key: str, offset: int, length: int) -> bytes:
        self.ranges.append((key, offset, length))
        return self.inner.get_range(key, offset, length)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)


def test_rollout_read_of_a_cjk_member_uses_read_ahead(store_env: Env, tmp_path: Path) -> None:
    """R7-ST-1, through ControlService.rollout_read: a 2 MiB member of 3-byte characters read in
    64 KiB chunks (next offset = offset + bytes returned) makes as few backend requests as ASCII of
    the same size, not one per chunk."""
    from nacra.core.bundle import EntryStorage, cas_key
    from nacra.store.reader import StoreBundleReader

    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    cjk = ("中文日本語" * 140_000).encode()[: 2 << 20]
    cjk = cjk[: len(cjk) - len(cjk) % 3]
    ascii_ = b"abcdefghij" * ((2 << 20) // 10)
    committed = _run(env, host, tmp_path, {"output/cjk.txt": cjk, "output/ascii.txt": ascii_})
    counting = _Counting(env.blobs)
    env.plane.components.bundles = StoreBundleReader(counting)  # type: ignore[arg-type,assignment]
    owner = env.api(ALICE)

    def read_all(path: str) -> tuple[bytes, int]:
        entry = env.plane.components.bundles.index(committed.id).find(path)  # type: ignore[union-attr]
        assert entry is not None and entry.storage is EntryStorage.CAS
        before, offset, data = len(counting.ranges), 0, b""
        while True:
            chunk = owner.rollout_read(committed.id, path, offset=offset, limit=65536)
            data += chunk.data.encode()
            offset += len(chunk.data.encode())
            if chunk.eof:
                break
        return data, sum(1 for k, _, _ in counting.ranges[before:] if k == cas_key(entry.digest))

    cjk_data, cjk_gets = read_all("output/cjk.txt")
    ascii_data, ascii_gets = read_all("output/ascii.txt")
    assert cjk_data == cjk and ascii_data == ascii_
    assert ascii_gets <= 3 and cjk_gets <= 3, (ascii_gets, cjk_gets)


def test_rollout_read_inside_a_character_resyncs(store_env: Env, tmp_path: Path) -> None:
    """R9-ST-4, through ControlService.rollout_read: an offset inside a 3-byte character with a
    limit that is a multiple of 3 returned base64 forever; now the first chunk is the character's
    tail and the next one is text."""
    import base64

    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    cjk = "\u6f22\u5b57" * 20_000
    committed = _run(env, host, tmp_path, {"output/cjk.txt": cjk.encode()})
    owner = env.api(ALICE)
    first = owner.rollout_read(committed.id, "output/cjk.txt", offset=1, limit=30_000)
    assert first.encoding == "base64" and base64.b64decode(first.data) == cjk.encode()[1:3]
    assert first.next_offset == 3 and not first.eof
    nxt = owner.rollout_read(committed.id, "output/cjk.txt", offset=3, limit=30_000)
    assert nxt.encoding == "utf-8" and nxt.data == cjk[1:10_001] and nxt.next_offset == 30_003


# ================================================================ C26: reads of a quarantined blob


def test_a_read_of_a_trial_whose_blob_is_quarantined_joins_the_blob_issue(
    store_env: Env, tmp_path: Path
) -> None:
    """R7-ST-5: after a verify quarantined a shared CAS blob, a read of another trial that references
    it said the blob was missing (advising a backup restore) and opened a trial issue of its own,
    which the commit that uploaded the blob again did not close. The read now says since when the
    blob is in quarantine, counts in the blob's one issue, and that commit closes it."""
    from test_store_issues_r2 import SHARED, _rot

    from nacra.core.bundle import cas_key
    from nacra.core.errors import NotFound

    env = store_env
    env.task("t1")
    host = env.host(slots=3)
    env.apply(spec(k=3))
    first, second = _run(env, host, tmp_path), _run(env, host, tmp_path)
    (digest,) = first.bundle.cas  # type: ignore[union-attr]
    _rot(env, tmp_path, digest)
    owner = env.api(ALICE)
    assert [f.reason for f in owner.store_verify(trial=first.id).failed] == ["cas_mismatch"]
    (issue,) = env.plane.events.read(0, ["store.corrupt"])
    assert issue.subject == cas_key(digest) and issue.data["trials_total"] == 2
    with pytest.raises(NotFound) as err:
        owner.rollout_read(second.id, "output/shared.bin")
    details = err.value.details
    assert "is in quarantine since" in err.value.message and second.id in err.value.message
    assert details["reason"] == "missing" and details["quarantined"].startswith("quarantine/")
    assert "backup" not in details["fix"] and "uploads the blob again" in details["fix"]
    assert len(env.plane.events.read(0, ["store.corrupt"])) == 1  # counted in the blob's issue
    assert _run(env, host, tmp_path, {"output/shared.bin": SHARED}).state is TrialState.COMMITTED
    assert [e.kind for e in env.plane.events.read(0, ["store."])] == ["store.corrupt", "store.repaired"]
    assert not [a for a in owner.brief(budget_tokens=20000).attention if a.kind == "store"]
    assert owner.rollout_read(second.id, "output/shared.bin").size == len(SHARED)


def test_the_repair_commit_closes_a_read_found_missing_issue(store_env: Env, tmp_path: Path) -> None:
    """A read that finds a committed trial's CAS blob gone (not in quarantine: lost) opens the blob's
    issue (the backup advice stays), and the next commit that uploads the blob closes it."""
    from test_store_issues_r2 import SHARED

    from nacra.core.bundle import cas_key
    from nacra.core.errors import NotFound

    env = store_env
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    first = _run(env, host, tmp_path)
    (digest,) = first.bundle.cas  # type: ignore[union-attr]
    env.blobs.delete(cas_key(digest))
    owner = env.api(ALICE)
    for _ in range(2):
        with pytest.raises(NotFound) as err:
            owner.rollout_read(first.id, "output/shared.bin")
        assert "is missing from the store" in err.value.message and "backup" in err.value.details["fix"]
    (issue,) = env.plane.events.read(0, ["store.corrupt"])  # once, for the blob
    assert issue.subject == cas_key(digest) and issue.data["what"] == "CAS blob"
    assert issue.data["reason"] == "cas_missing" and issue.data["trials"] == [first.id]
    assert _run(env, host, tmp_path, {"output/shared.bin": SHARED}).state is TrialState.COMMITTED
    (repaired,) = env.plane.events.read(0, ["store.repaired"])
    assert repaired.subject == cas_key(digest)
    assert not [a for a in owner.brief(budget_tokens=20000).attention if a.kind == "store"]


# ================================================================ C24: compaction failures are shown


def test_a_catalog_compaction_failure_shows_in_brief_and_healthz(
    store_env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7-ST-3: compactions that failed under limits.query_memory_limit were only logged while parts
    piled up past max_parts; brief showed nothing. brief has a catalog item naming the tables, the
    error and the setting, and /healthz a `catalog` entry, until the table compacts."""
    import duckdb
    from starlette.testclient import TestClient

    from nacra.control.app import create_app
    from nacra.store.catalog import ParquetCatalog

    env = store_env
    catalog = ParquetCatalog(tmp_path / "catalog")
    monkeypatch.setattr(env.plane.components, "catalog", catalog)
    with TestClient(create_app(env.plane), base_url="http://testserver") as http:
        assert http.get("/healthz").json()["catalog"] == {"ok": True}
        oom = duckdb.OutOfMemoryException("failed to allocate 32.0 KiB")
        catalog._compaction_failed("trials", 70, oom)  # what a merge out of memory records
        (item,) = [a for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "catalog"]
        assert item.summary.startswith("catalog compaction of trials (70 parts) has failed 1 time(s)")
        assert "OutOfMemoryException" in item.summary and "past max_parts (64)" in item.summary
        assert item.summary.endswith("`nacra catalog rebuild` merges the parts meanwhile")
        health = http.get("/healthz")
        assert health.status_code == 200  # the database still takes writes
        body = health.json()["catalog"]
        assert body["ok"] is False and body["tables"] == {"trials": 70}
        assert "limits.query_memory_limit" in body["fix"]
        catalog.compact()  # nothing to merge: the table no longer needs it
        assert http.get("/healthz").json()["catalog"] == {"ok": True}
        assert not [a for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "catalog"]
    catalog.close()
