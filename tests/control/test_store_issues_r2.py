"""Store integrity through the control plane with the real blob store and bundle reader (second
dogfooding round): bit rot that keeps a CAS blob's fingerprint, one issue per corrupt shared blob,
repairs, and corrupt frames found by reads."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from control_fakes import (
    ALICE,
    WORKER,
    Env,
    FakeCatalog,
    FakePolicyEngine,
    FakeTaskStore,
    FakeVerdictMachine,
    host_facts,
    spec,
)

from nacra.control.plane import Components, ControlPlane
from nacra.core.api import TrialAssignment
from nacra.core.bundle import ScrubReport, UploadKind, cas_key, index_key
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig, StoreConfig
from nacra.core.errors import Conflict, NotFound
from nacra.core.ids import digest_bytes
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, Trial, TrialState
from nacra.store.blobstore import OpenDalBlobStore
from nacra.store.builder import LocalBundle, SeekableBundleBuilder
from nacra.store.reader import StoreBundleReader
from nacra.store.upload import object_key

T0 = datetime(2026, 1, 2, tzinfo=UTC)
SHARED = bytes(range(256)) * 80  # 20 KiB: a CAS blob at the tests' 8 KiB threshold


pytestmark = pytest.mark.usefixtures("small_frames")  # small fixture bundles with many frames


def _store_env(config: NacraConfig, clock: FakeClock, root: Path) -> Env:
    """A control plane with the fakes except the blob store (fs) and the bundle reader."""
    tasks, engine, catalog = FakeTaskStore(clock), FakePolicyEngine(), FakeCatalog()
    blobs = OpenDalBlobStore("local", "fs", {"root": str(root / "store")})
    bundles = StoreBundleReader(blobs)
    components = Components(
        tasks=tasks,
        policy=engine,
        verdicts=FakeVerdictMachine(engine),
        catalog=catalog,
        blobs=blobs,
        bundles=bundles,
    )
    plane = ControlPlane(config, components, clock=clock)
    plane.start()
    plane.bootstrap("alice")
    return Env(plane, clock, tasks, engine, blobs, bundles, catalog)  # type: ignore[arg-type]


@pytest.fixture
def store_env(config: NacraConfig, clock: FakeClock, tmp_path: Path) -> Iterator[Env]:
    environment = _store_env(config, clock, tmp_path)
    yield environment
    environment.plane.close()


def _build(env: Env, trial: Trial, root: Path, files: dict[str, bytes]) -> LocalBundle:
    src = root / f"src-{trial.id}-{trial.attempt}"
    (src / "output").mkdir(parents=True)
    (src / "trial.json").write_text(json.dumps({"id": trial.id, "attempt": trial.attempt}))
    (src / "result.json").write_text(json.dumps({"status": "completed", "reward": 1.0, "passed": True}))
    for rel, data in files.items():
        (src / rel).write_bytes(data)
    return SeekableBundleBuilder(level=3).build(
        trial.id,
        src,
        root / f"out-{trial.id}-{trial.attempt}",
        created_at=T0,
        cas_threshold=8192,
        frame_size=4096,
    )


def _upload(env: Env, built: LocalBundle) -> None:
    """Upload like a worker: a CAS blob the store already has is skipped (``exists=true``)."""
    trial, attempt = built.index.trial, built.index.attempt
    for obj in built.upload_objects():
        key = object_key(trial, attempt, obj)
        if obj.kind is UploadKind.CAS and env.blobs.exists(key):
            continue
        env.blobs.put_file(key, built.local_path(obj.kind, obj.digest))


def _commit(env: Env, assignment: TrialAssignment, built: LocalBundle) -> Trial:
    trial = assignment.trial
    return (
        env.api(WORKER)
        .commit_trial(
            trial.id,
            assignment.lease.id,
            assignment.lease.epoch,
            outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
            classification=Classification(kind=ClassKind.OK),
            bundle=built.ref(),
            scrub=ScrubReport(clean=True, scanned_files=2),
            facts_digest=host_facts().digest(),
            op_id=env.op("trial.commit"),
        )
        .result
    )


def _run(env: Env, host: str, root: Path, files: dict[str, bytes] | None = None) -> Trial:
    assignment = env.lease(host)
    assert assignment is not None
    built = _build(env, assignment.trial, root, files or {"output/shared.bin": SHARED})
    _upload(env, built)
    return _commit(env, assignment, built)


def _rot(env: Env, root: Path, digest: str) -> None:
    """Flip one byte of a stored CAS blob and keep its size and modification time (bit rot)."""
    store = env.blobs
    stamp = store.fingerprint(cas_key(digest))  # type: ignore[attr-defined]
    path = root / "store" / cas_key(digest)
    st = path.stat()
    data = bytearray(path.read_bytes())
    data[10] ^= 0xFF
    path.write_bytes(bytes(data))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert store.fingerprint(cas_key(digest)) == stamp  # type: ignore[attr-defined]


# ================================================================ bit rot and the advised verify


def test_store_verify_of_a_trial_rehashes_its_cas_blobs(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path)
    assert committed.state is TrialState.COMMITTED and committed.bundle is not None
    (digest,) = committed.bundle.cas
    _rot(env, tmp_path, digest)
    owner = env.api(ALICE)
    assert owner.store_verify().ok == 1  # the documented trade-off: an unchanged blob is not re-hashed
    report = owner.store_verify(trial=committed.id)  # what a corrupt read points to
    assert report.ok == 0 and [f.reason for f in report.failed] == ["cas_mismatch"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.subject == cas_key(digest) and corrupt.data["trials"] == [committed.id]


def test_rehash_existing_cas_rehashes_blobs_a_commit_did_not_upload(
    config: NacraConfig, clock: FakeClock, tmp_path: Path
) -> None:
    env = _store_env(
        config.model_copy(update={"store": StoreConfig(rehash_existing_cas=True)}), clock, tmp_path
    )
    try:
        env.task("t1")
        host = env.host(slots=2)
        env.apply(spec(k=2))
        first = _run(env, host, tmp_path)
        assert first.bundle is not None
        (digest,) = first.bundle.cas
        _rot(env, tmp_path, digest)
        second = env.lease(host)
        assert second is not None
        built = _build(env, second.trial, tmp_path, {"output/shared.bin": SHARED})
        _upload(env, built)  # skips the blob: the store has it
        with pytest.raises(Conflict) as err:
            _commit(env, second, built)
        assert err.value.details["reason"] == "cas_mismatch"
        _upload(env, built)  # the worker still holds its copy and uploads it again
        assert _commit(env, second, built).state is TrialState.COMMITTED
        assert [e.kind for e in env.plane.events.read(0, ["store."])] == ["store.corrupt", "store.repaired"]
    finally:
        env.plane.close()


# ================================================================ one issue per shared blob


def test_one_corrupt_shared_blob_is_one_store_issue_and_its_repair_closes_it(
    store_env: Env, tmp_path: Path
) -> None:
    env = store_env
    env.task("t1")
    host = env.host(slots=4)
    env.apply(spec(k=4))
    committed = [_run(env, host, tmp_path) for _ in range(3)]
    (digest,) = committed[0].bundle.cas  # type: ignore[union-attr]
    _rot(env, tmp_path, digest)
    report = env.api(ALICE).store_verify(deep=True)
    assert sorted(f.reason for f in report.failed) == ["cas_mismatch", "cas_missing", "cas_missing"]
    missing = [f for f in report.failed if f.reason == "cas_missing"]
    assert all("is in quarantine since" in f.error and "not uploaded" not in f.error for f in missing)
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])  # one issue, for the blob
    assert corrupt.subject == cas_key(digest) and corrupt.data["trials_total"] == 3
    items = [a for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "store"]
    assert [i.subject for i in items] == [cas_key(digest)]
    # the blob is in quarantine: a verify can only fail cas_missing until it is back, so the item
    # names the quarantined copy and the repair path, not a check (round 8, C34)
    first = corrupt.data["trials"][0]
    summary = items[0].summary
    assert corrupt.data["quarantined"].startswith(f"quarantine/{cas_key(digest)}.")
    assert "failed verification (digest mismatch); in quarantine since " in summary
    suffix = corrupt.data["quarantined"].rsplit(".", 1)[1]
    assert f"(copy: quarantine/<key>.{suffix})" in summary
    assert "uploads it again when it commits" in summary and "restore it in place from a backup" in summary
    assert f"`nacra store verify --trial {first}` closes this" in summary and "check again" not in summary
    # a second verify run does not open per-trial issues either
    env.api(ALICE).store_verify()
    assert len(env.plane.events.read(0, ["store.corrupt"])) == 1
    # the next trial that produces the blob uploads it again: the one issue closes
    assert _run(env, host, tmp_path).state is TrialState.COMMITTED
    assert [e.kind for e in env.plane.events.read(0, ["store."])] == ["store.corrupt", "store.repaired"]
    assert not [a for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "store"]


def test_a_missing_shared_blob_is_one_issue_too(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    committed = [_run(env, host, tmp_path) for _ in range(2)]
    (digest,) = committed[0].bundle.cas  # type: ignore[union-attr]
    (tmp_path / "store" / cas_key(digest)).unlink()
    report = env.api(ALICE).store_verify()
    assert [f.reason for f in report.failed] == ["cas_missing", "cas_missing"]
    # a store verify: the blob was stored with the trial and lost since, not "not uploaded" (round 9 review)
    assert all("was committed but is missing from the store" in f.error for f in report.failed)
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.subject == cas_key(digest) and corrupt.data["trials_total"] == 2


def test_a_trial_issue_about_a_blob_closes_when_the_blob_passes(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path)
    (digest,) = committed.bundle.cas  # type: ignore[union-attr]
    env.api(ALICE)._record_trial_corruption(committed.id, "cas_changed", "changed", blob=cas_key(digest))
    assert env.api(ALICE).store_verify(trial=committed.id).ok == 1
    repaired = env.plane.events.read(0, ["store.repaired"])
    assert [e.subject for e in repaired] == [committed.id]


# ================================================================ concurrent repairs


def test_concurrent_repairs_append_one_store_repaired(
    store_env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from nacra.control import brief

    env = store_env
    subject = cas_key(digest_bytes(b"a shared blob"))
    env.api(ALICE)._store_event("store.corrupt", subject, {"what": "CAS blob", "error": "digest mismatch"})
    reads = brief.open_store_issues

    def slow_read(plane):  # type: ignore[no-untyped-def]
        issues = reads(plane)
        time.sleep(0.2)  # the other commit reads meanwhile, unless the read is in its transaction
        return issues

    monkeypatch.setattr(brief, "open_store_issues", slow_read)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def repair() -> None:
        try:
            barrier.wait(5)
            env.api(ALICE)._record_repaired([subject], found_by="commit:test")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=repair) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors
    assert len(env.plane.events.read(0, ["store.repaired"])) == 1


# ================================================================ corrupt frames found by reads


def test_a_corrupt_frame_on_read_records_store_corrupt(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path, {"output/notes.txt": b"lorem ipsum dolor " * 2000})
    assert committed.bundle is not None
    path = tmp_path / "store" / committed.bundle.key
    data = bytearray(path.read_bytes())
    data[40] ^= 0xFF  # inside frame 0 (frames carry a content checksum)
    path.write_bytes(bytes(data))
    owner = env.api(ALICE)
    for _ in range(2):
        with pytest.raises(Conflict) as err:
            owner.rollout_read(committed.id, "trial.json")
        assert err.value.details["reason"] == "frame_corrupt"
        assert f"nacra store verify --trial {committed.id}" in err.value.details["fix"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])  # once per open issue
    assert corrupt.subject == committed.id and corrupt.data["what"] == "bundle frame"
    assert corrupt.data["found_by"] == f"read:{committed.id}"
    items = [a for a in owner.brief(budget_tokens=20000).attention if a.kind == "store"]
    assert [i.subject for i in items] == [committed.id]
    # only a deep verify decompresses the frames (round 7: R7-RT-2)
    assert f"`nacra store verify --trial {committed.id} --deep`" in items[0].summary


# ================================================================ committed objects lost later


def test_a_lost_committed_bundle_is_reported_missing(
    config: NacraConfig, clock: FakeClock, tmp_path: Path
) -> None:
    from nacra.control.wiring import committed_ref_of

    env = _store_env(config, clock, tmp_path)
    try:
        # the reader the daemon wires: it knows each trial's committed ref
        env.bundles._committed_ref = committed_ref_of(lambda: env.plane)  # type: ignore[attr-defined]
        env.task("t1")
        host = env.host()
        env.apply(spec(k=1))
        committed = _run(env, host, tmp_path, {"output/notes.txt": b"notes " * 100})
        assert committed.bundle is not None
        owner = env.api(ALICE)
        assert owner.rollout_read(committed.id, "output/notes.txt").data.startswith("notes")
        env.bundles.invalidate()  # type: ignore[attr-defined]
        env.blobs.delete(committed.bundle.key)  # the store lost it (restored empty, bucket recreated)
        report = owner.store_verify(trial=committed.id)
        (failure,) = report.failed
        assert failure.reason == "missing" and "was committed but is missing from the store" in failure.error
        with pytest.raises(NotFound) as err:
            owner.rollout_read(committed.id, "output/notes.txt")
        details = err.value.details
        assert details["reason"] == "missing" and "is missing from the store" in err.value.message
        assert f"nacra store verify --trial {committed.id}" in details["fix"]
        # an index that is gone is reported the same way, and a path the index lacks is a plain not_found
        env.blobs.delete(index_key(committed.id, committed.bundle.attempt))
        env.bundles.invalidate()  # type: ignore[attr-defined]
        with pytest.raises(NotFound) as gone:
            owner.rollout_list(committed.id)
        assert gone.value.details["reason"] == "missing"
        (issue,) = env.plane.events.read(0, ["store.corrupt"])  # one open issue for the trial
        assert issue.subject == committed.id and issue.data["error"].startswith("missing")
    finally:
        env.plane.close()


def test_a_member_path_the_index_lacks_is_a_plain_not_found(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path, {"output/notes.txt": b"notes"})
    with pytest.raises(NotFound) as err:
        env.api(ALICE).rollout_read(committed.id, "output/none.txt")
    assert "reason" not in err.value.details and not env.plane.events.read(0, ["store.corrupt"])
