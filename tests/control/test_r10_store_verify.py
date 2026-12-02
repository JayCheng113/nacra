"""Round 10 (C19): `store verify` lists every failing bundle of a trial in one pass, each naming the
object that failed, and brief names the same quarantine time as verify."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from control_fakes import ALICE, WORKER, Env, spec
from test_store_issues_r2 import SHARED, _build, _rot, _run, _store_env, _upload

from nacra.core.bundle import cas_key, index_key, result_key, trajectory_key
from nacra.core.clock import FakeClock, format_ts
from nacra.core.config import NacraConfig
from nacra.core.ids import ulid_time
from nacra.core.models import Classification, ClassKind, TrialState

pytestmark = pytest.mark.usefixtures("small_frames")


@pytest.fixture
def store_env(config: NacraConfig, clock: FakeClock, tmp_path: Path) -> Iterator[Env]:
    environment = _store_env(config, clock, tmp_path)
    yield environment
    environment.plane.close()


def _flip(env: Env, key: str) -> None:
    data = env.blobs.get(key)
    env.blobs.put(key, data[:-1] + bytes([data[-1] ^ 0xFF]))


def test_verify_lists_every_failing_attempt_with_its_object(
    store_env: Env, clock: FakeClock, tmp_path: Path
) -> None:
    env = store_env
    env.task("t1")
    env.apply(spec(k=1, max_attempts=3))
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    trial_id = ""
    for n in "abc":
        clock.advance(7200)  # past the retry backoff
        a = env.lease(env.host(f"host-{n}"))  # a fresh host: the last one is avoided
        assert a is not None
        trial_id = a.trial.id
        built = _build(env, a.trial, tmp_path, {"output/shared.bin": SHARED})
        _upload(env, built)
        env.api(WORKER).release_trial(
            a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), "no server", bundle=built.ref()
        )
    trial = env.plane.repo.require_trial(trial_id)
    assert trial.state is TrialState.FAILED and len(trial.history) == 3
    # attempt 3 has a trajectory copy (any member's bytes: here result.json's), checked when present
    env.blobs.put(trajectory_key(trial_id, 3), env.blobs.get(result_key(trial_id, 3)))
    owner = env.api(ALICE)
    assert owner.store_verify(trial=trial_id, deep=True).ok == 1
    for key in (index_key(trial_id, 1), result_key(trial_id, 2)):
        _flip(env, key)
    env.blobs.put(trajectory_key(trial_id, 3), b'{"forged": true}')
    report = owner.store_verify(trial=trial_id, deep=True)
    assert report.checked == 1 and report.ok == 0
    errors = [f.error for f in report.failed]
    assert len(errors) == 3, errors
    assert errors[0].startswith(f"the bundle of attempt 1 ({index_key(trial_id, 1)}): index ")
    assert errors[1].startswith(f"the bundle of attempt 2 ({result_key(trial_id, 2)}): result.json")
    assert errors[2].startswith(f"the bundle of attempt 3 ({trajectory_key(trial_id, 3)}): trajectory.json")
    # a full pass lists them all too, and counts the trial once
    full = owner.store_verify()
    assert full.checked == 1 and [f.trial for f in full.failed] == [trial_id] * 3


def test_brief_and_verify_name_the_same_quarantine_time(
    store_env: Env, clock: FakeClock, tmp_path: Path
) -> None:
    """The brief's store item took the issue event's time, verify the quarantine copy's: they now
    both say when the copy was made."""
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    committed = _run(env, host, tmp_path)
    assert committed.bundle is not None
    (digest,) = committed.bundle.cas
    _rot(env, tmp_path, digest)
    owner = env.api(ALICE)
    clock.advance(30)  # the event clock and the copy's ULID differ
    assert [f.reason for f in owner.store_verify(trial=committed.id).failed] == ["cas_mismatch"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    since = format_ts(ulid_time(str(corrupt.data["quarantined"]).rsplit(".", 1)[-1]))
    (failure,) = owner.store_verify(trial=committed.id).failed  # now cas_missing: in quarantine
    assert f"in quarantine since {since}" in failure.error
    (item,) = [a.summary for a in owner.brief(budget_tokens=20000).attention if a.kind == "store"]
    assert f"in quarantine since {since}" in item and cas_key(digest) in item


def _missing_then_member_mismatch(env: Env, clock: FakeClock, tmp_path: Path) -> tuple[str, str, bytes]:
    """A trial whose attempt 1 bundle lost its index (``missing``) and whose attempt 2 bundle was
    built with a member that does not match its index (``member_mismatch``, deep only). Returns the
    trial, attempt 1's index key and its bytes."""
    from nacra.core.ids import canonical_json, digest_bytes

    env.task("t1")
    env.apply(spec(k=1, max_attempts=3))
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    trial_id = ""
    for n, forge in (("a", False), ("b", True)):
        clock.advance(7200)  # past the retry backoff
        a = env.lease(env.host(f"host-{n}"))
        assert a is not None
        trial_id = a.trial.id
        built = _build(env, a.trial, tmp_path / n, {"output/answer.txt": b"42\n"})
        _upload(env, built)
        ref = built.ref()
        if forge:
            entries = [
                e.model_copy(update={"digest": digest_bytes(b"43\n")}) if e.path == "output/answer.txt" else e
                for e in built.index.entries
            ]
            raw = canonical_json(built.index.model_copy(update={"entries": entries}))
            env.blobs.put(index_key(trial_id, a.trial.attempt), raw)
            ref = ref.model_copy(update={"index_digest": digest_bytes(raw)})
        env.api(WORKER).release_trial(
            a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), "no server", bundle=ref
        )
    first = index_key(trial_id, 1)
    kept = env.blobs.get(first)
    env.blobs.delete(first)
    return trial_id, first, kept


def test_a_deep_only_failure_of_a_later_attempt_is_not_closed_by_a_plain_pass(
    store_env: Env, clock: FakeClock, tmp_path: Path
) -> None:
    """Round 10 review (C19): a deep pass listed every failing bundle, but the trial's issue kept the
    first (attempt 1 ``missing``), so once that object was restored a plain pass, which cannot see
    attempt 2's member mismatch, closed the issue."""
    env = store_env
    trial_id, first, kept = _missing_then_member_mismatch(env, clock, tmp_path)
    owner = env.api(ALICE)
    deep = owner.store_verify(trial=trial_id, deep=True)
    assert [f.reason for f in deep.failed] == ["missing", "member_mismatch"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.data["reason"] == "member_mismatch"
    env.blobs.put(first, kept)
    assert [f.reason for f in owner.store_verify().failed] == ["needs_deep"]
    assert not env.plane.events.read(0, ["store.repaired"])


def test_a_deep_only_failure_replaces_an_open_plain_issue(
    store_env: Env, clock: FakeClock, tmp_path: Path
) -> None:
    """An issue a plain pass opened (``missing``) is replaced when a later pass finds a failure only
    a deep pass re-checks, so the plain pass cannot close it either."""
    env = store_env
    trial_id, first, kept = _missing_then_member_mismatch(env, clock, tmp_path)
    owner = env.api(ALICE)
    assert [f.reason for f in owner.store_verify().failed] == ["missing"]
    assert [e.data["reason"] for e in env.plane.events.read(0, ["store.corrupt"])] == ["missing"]
    owner.store_verify(trial=trial_id, deep=True)
    reasons = [e.data["reason"] for e in env.plane.events.read(0, ["store.corrupt"])]
    assert reasons == ["missing", "member_mismatch"]
    env.blobs.put(first, kept)
    assert [f.reason for f in owner.store_verify().failed] == ["needs_deep"]
    assert not env.plane.events.read(0, ["store.repaired"])


def test_a_deep_verify_lists_the_orphan_attempt_of_a_trial_without_any_bundle(env: Env) -> None:
    """Round 11 (C08): a failed trial whose only attempt uploaded but never committed or released a
    bundle has no bundle at all; a deep pass (all trials, or that one trial) still lists its attempt
    directory and does not count the trial as checked."""
    env.task("t1")
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(env.host())
    assert a is not None
    env.upload(a)  # bundles/<t>/a1/... and no bundle in the trial's record
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=False)
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op())
    trial = env.plane.repo.require_trial(a.trial.id)
    assert trial.state is TrialState.FAILED and trial.bundle is None
    assert all(h.bundle is None for h in trial.history)
    owner = env.api(ALICE)
    orphan = [f"bundles/{trial.id}/a1/"]
    every = owner.store_verify(deep=True)
    assert every.unreferenced == orphan and every.checked == 0 and not every.failed
    assert owner.store_verify(trial=trial.id, deep=True).unreferenced == orphan
    assert owner.store_verify().unreferenced == []  # a plain pass does not look


def test_a_deep_verify_lists_non_canonical_names_under_a_trial(env: Env) -> None:
    """Round 11 (C09): a01/, a0/, a stray directory and a loose object under a committed trial's
    prefix are all listed; the referenced a1/ is not."""
    env.task("t1")
    env.apply(spec(k=1))
    a = env.lease(env.host())
    assert a is not None
    env.commit(a)
    t = a.trial.id
    for key in (f"bundles/{t}/a01/x", f"bundles/{t}/a0/x", f"bundles/{t}/junk/x", f"bundles/{t}/loose"):
        env.blobs.put(key, b"x")
    report = env.api(ALICE).store_verify(trial=t, deep=True)
    assert report.ok == 1 and not report.failed
    assert report.unreferenced == [
        f"bundles/{t}/a0/",
        f"bundles/{t}/a01/",
        f"bundles/{t}/junk/",
        f"bundles/{t}/loose",
    ]


def test_a_deep_verify_leaves_out_the_live_attempt_of_a_running_trial(env: Env) -> None:
    """Round 11 (C09): the canonical directory of a non-terminal trial's current attempt may still
    commit and is left out; a non-canonical name beside it is listed."""
    env.task("t1")
    env.apply(spec(k=1, max_attempts=3))
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    first = env.lease(env.host())
    assert first is not None
    env.upload(first)
    env.api(WORKER).release_trial(first.trial.id, first.lease.id, first.lease.epoch, infra, env.op())
    env.clock.advance(7200)
    second = env.lease(env.host("host-b"))
    assert second is not None and second.trial.attempt == 2
    env.upload(second)  # uploading, not committed yet
    t = second.trial.id
    env.blobs.put(f"bundles/{t}/a02/x", b"x")
    report = env.api(ALICE).store_verify(deep=True)
    assert report.unreferenced == [f"bundles/{t}/a02/", f"bundles/{t}/a1/"]
