"""Round 9 (C07): `store verify` covers the bundles of earlier attempts (release bundles, bundles of
requeued attempts), so their store issues can close; a release that uploads a quarantined CAS blob
again closes the blob's issue; the brief's store item does not call the referencing trials committed."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from control_fakes import ALICE, WORKER, Env, spec
from test_store_issues_r2 import SHARED, _build, _rot, _run, _store_env, _upload

from nacra.core.bundle import cas_key
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.models import Classification, ClassKind, Trial, TrialState

pytestmark = pytest.mark.usefixtures("small_frames")  # test_store_issues_r2._build uses 4 KiB frames


@pytest.fixture
def store_env(config: NacraConfig, clock: FakeClock, tmp_path: Path) -> Iterator[Env]:
    environment = _store_env(config, clock, tmp_path)
    yield environment
    environment.plane.close()


def _release(env: Env, host: str, root: Path, *, retryable: bool = False) -> tuple[Trial, str]:
    """A trial released with a log bundle (as a worker does when its environment fails to start)."""
    assignment = env.lease(host)
    assert assignment is not None
    built = _build(env, assignment.trial, root, {"output/shared.bin": SHARED})
    _upload(env, built)
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=retryable)
    trial = (
        env.api(WORKER)
        .release_trial(
            assignment.trial.id,
            assignment.lease.id,
            assignment.lease.epoch,
            infra,
            env.op(),
            detail="no server",
            bundle=built.ref(),
        )
        .result
    )
    assert trial.bundle is None and trial.history[-1].bundle == built.ref()
    return trial, built.ref().key


def _store_items(env: Env) -> list[str]:
    return [a.summary for a in env.api(ALICE).brief(budget_tokens=20000).attention if a.kind == "store"]


def test_verify_checks_a_release_bundle_and_its_repair_closes_the_issue(
    store_env: Env, tmp_path: Path
) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    trial, key = _release(env, host, tmp_path)
    assert trial.state is TrialState.FAILED
    owner = env.api(ALICE)
    assert owner.store_verify(trial=trial.id, deep=True).ok == 1
    good = env.blobs.get(key)
    env.blobs.put(key, good[:-1] + bytes([good[-1] ^ 0xFF]))
    report = owner.store_verify(trial=trial.id, deep=True)
    assert report.checked == 1 and report.ok == 0
    assert f"the bundle of attempt 1 ({key})" in report.failed[0].error
    # a full pass visits failed trials that have a bundle too
    full = owner.store_verify()
    assert [f.trial for f in full.failed] == [trial.id]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.subject == trial.id
    (item,) = _store_items(env)
    assert "1 trial(s) reference it" in item and "committed trial" not in item
    assert f"`nacra store verify --trial {trial.id}`" in item
    env.blobs.put(key, good)
    assert owner.store_verify(trial=trial.id).ok == 1
    assert [e.subject for e in env.plane.events.read(0, ["store.repaired"])] == [trial.id]
    assert not _store_items(env)


def test_a_release_that_uploads_a_quarantined_blob_again_closes_its_issue(
    store_env: Env, tmp_path: Path
) -> None:
    env = store_env
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    committed = _run(env, host, tmp_path)
    (digest,) = committed.bundle.cas  # type: ignore[union-attr]
    _rot(env, tmp_path, digest)
    assert env.api(ALICE).store_verify(trial=committed.id).ok == 0  # quarantined
    assert [e.subject for e in env.plane.events.read(0, ["store.corrupt"])] == [cas_key(digest)]
    _release(env, host, tmp_path)  # its worker uploads the blob again, verified at release
    assert [e.kind for e in env.plane.events.read(0, ["store."])] == ["store.corrupt", "store.repaired"]
    assert not _store_items(env)


def test_a_blob_referenced_only_by_a_release_bundle_lists_that_trial(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    trial, _ = _release(env, host, tmp_path)
    (digest,) = trial.history[-1].bundle.cas  # type: ignore[union-attr]
    _rot(env, tmp_path, digest)
    report = env.api(ALICE).store_verify(trial=trial.id)
    assert [f.reason for f in report.failed] == ["cas_mismatch"]
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.subject == cas_key(digest) and corrupt.data["trials"] == [trial.id]


def test_a_deep_verify_of_a_trial_with_only_a_release_bundle_checks_it(env: Env) -> None:
    """The triage repro (R9-ST-2) with the in-memory fakes: ``store verify --trial --deep`` of a
    trial whose only bundle is a release bundle checks that bundle (before: ``checked == 0``)."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    ref = env.upload(assignment)
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    trial = (
        env.api(WORKER)
        .release_trial(
            assignment.trial.id,
            assignment.lease.id,
            assignment.lease.epoch,
            infra,
            env.op(),
            detail="no server",
            bundle=ref,
        )
        .result
    )
    assert trial.history[-1].bundle == ref
    report = env.api(ALICE).store_verify(trial=trial.id, deep=True)
    assert report.checked == 1 and report.ok == 1


@pytest.mark.parametrize(
    ("note", "logs", "reason", "words"),
    [
        (
            "logs withheld: the scrubber found regex:x",
            "withheld",
            "logs_withheld",
            "withheld (a scrub finding)",
        ),
        ("logs not kept: bundle too large", "not_kept", "logs_not_kept", "not kept"),
    ],
)
def test_a_rollout_read_of_an_attempt_released_without_logs_says_why(
    env: Env, note: str, logs: str, reason: str, words: str
) -> None:
    """Round 11 (C23): an attempt released with its logs withheld or not kept has no bundle; a
    rollout ls/read of it says so and quotes the worker's note, not "it has not uploaded one"."""
    from nacra.core.errors import NotFound

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(host)
    assert a is not None
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=False)
    env.api(WORKER).release_trial(
        a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), f"env start failed\x1b[2J; {note}", logs=logs
    )
    owner = env.api(ALICE)
    for call in (
        lambda: owner.rollout_list(a.trial.id, attempt=1),
        lambda: owner.rollout_list(a.trial.id),
        lambda: owner.rollout_read(a.trial.id, "result.json", attempt=1),
    ):
        with pytest.raises(NotFound) as err:
            call()
        assert err.value.details["reason"] == reason and err.value.details["attempt"] == 1
        message = err.value.message
        assert f"released it with the attempt's logs {words}" in message
        assert f'(untrusted trial text): "{note}"' in message and "\x1b" not in message
        assert "has not uploaded one" not in message + err.value.details["fix"]
        assert f"nacra trials get {a.trial.id}" in err.value.details["fix"]


@pytest.mark.parametrize("note", ["logs withheld: the scrubber found 1 secret", "logs not kept: too large"])
def test_a_note_the_adapter_wrote_without_the_workers_record_keeps_the_generic_error(
    env: Env, note: str
) -> None:
    """Round 11 review: the reason code and the system-worded claim came from a marker found in the
    free-text release detail, which starts with what the adapter wrote; an adapter that failed before
    any release bundle was tried could make a rollout read claim a scrub finding. Only the worker's
    structured record (release_trial's logs) decides now."""
    from nacra.core.errors import NotFound

    env.task("t1")
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(env.host())
    assert a is not None
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=False)
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), f"x; {note}")
    assert env.plane.repo.require_trial(a.trial.id).history[-1].logs is None
    with pytest.raises(NotFound) as err:
        env.api(ALICE).rollout_list(a.trial.id, attempt=1)
    assert "reason" not in err.value.details and "withheld" not in err.value.message


def test_a_release_with_an_unknown_logs_value_is_refused(env: Env) -> None:
    from nacra.core.errors import InvalidRequest

    env.task("t1")
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(env.host())
    assert a is not None
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=False)
    with pytest.raises(InvalidRequest):
        env.api(WORKER).release_trial(
            a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), "x", logs="lost"
        )


def test_a_rollout_read_of_an_attempt_without_a_note_keeps_the_generic_error(env: Env) -> None:
    from nacra.core.errors import NotFound

    env.task("t1")
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(env.host())
    assert a is not None
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=False)
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), "no server")
    with pytest.raises(NotFound) as err:
        env.api(ALICE).rollout_list(a.trial.id, attempt=1)
    assert "reason" not in err.value.details
