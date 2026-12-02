"""The write path end to end: scrub -> build -> upload targets -> PUT -> verify -> commit -> prune."""

from __future__ import annotations

import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import httpx
import pytest
from pydantic import SecretStr

from nacra.core.bundle import UploadKind, UploadObject, UploadTarget, cas_key
from nacra.core.errors import Conflict, InvalidRequest
from nacra.core.ids import digest_bytes
from nacra.core.models import Trial, TrialState
from nacra.core.secrets import Canary
from nacra.store.blobstore import OpenDalBlobStore
from nacra.store.builder import LocalBundle, SeekableBundleBuilder
from nacra.store.reader import StoreBundleReader
from nacra.store.scrub import CanaryScrubber
from nacra.store.upload import accept_upload, plan_upload_targets, prune_spool, push_bundle

MakeTrialDir = Callable[..., Path]
MakeTrial = Callable[..., Trial]
NOW = datetime(2026, 1, 2, tzinfo=UTC)
TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
CANARY = Canary(name="account:alice-key:env:ANTHROPIC_API_KEY", value=SecretStr("sk-test-FAKE-canary-0000"))


def _spool(make_trial_dir: MakeTrialDir, name: str = "work", **kw: object) -> Path:
    """``<work>/trials/<trial>/a1/`` like the worker lays it out."""
    root = make_trial_dir(name, **kw)
    spool = root.parent / "trials" / TRIAL / "a1"
    spool.parent.mkdir(parents=True)
    root.rename(spool)
    return spool


def _build(spool: Path, out: Path) -> LocalBundle:
    return SeekableBundleBuilder(level=3).build(TRIAL, spool, out, created_at=NOW, cas_threshold=8192)


def _proxy(obj: UploadObject, key: str) -> tuple[str, dict[str, str]]:
    return f"http://127.0.0.1:7733/v1/uploads/up_{obj.kind.value}", {
        "Content-Type": "application/octet-stream"
    }


def test_plan_targets_keys_dedupe_and_proxy(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    built = _build(_spool(make_trial_dir, big=20_000), tmp_path / "out")
    targets = plan_upload_targets(fs_store, TRIAL, 1, built.upload_objects(), now=NOW, proxy=_proxy)
    assert [t.kind for t in targets] == [o.kind for o in built.upload_objects()]
    by_kind = {t.kind: t for t in targets}
    assert by_kind[UploadKind.BUNDLE].key == f"bundles/{TRIAL}/a1/bundle.tar.zst"
    assert by_kind[UploadKind.CAS].key == cas_key(by_kind[UploadKind.CAS].digest)
    assert all(
        not t.exists and t.url and t.url.startswith("http://127.0.0.1:7733/v1/uploads/") for t in targets
    )
    assert all(t.expires_at == NOW + timedelta(seconds=900) for t in targets)
    # once the CAS blob is stored, the next plan dedupes it
    cas = by_kind[UploadKind.CAS]
    fs_store.put_file(cas.key, built.cas_files[cas.digest])
    again = plan_upload_targets(fs_store, TRIAL, 1, built.upload_objects(), now=NOW, proxy=_proxy)
    assert {t.kind: t.exists for t in again} == {
        UploadKind.BUNDLE: False,
        UploadKind.INDEX: False,
        UploadKind.RESULT: False,
        UploadKind.CAS: True,
    }
    assert next(t for t in again if t.exists).url is None
    # without presign or proxy: in-process uploads, no URL
    plain = plan_upload_targets(fs_store, TRIAL, 1, built.upload_objects(), now=NOW)
    assert all(t.url is None and t.expires_at is None for t in plain)


def test_plan_targets_rejects_malformed_offers(fs_store: OpenDalBlobStore) -> None:
    d = digest_bytes(b"x")
    base = [
        UploadObject(kind=k, digest=d, size=1)
        for k in (UploadKind.BUNDLE, UploadKind.INDEX, UploadKind.RESULT)
    ]
    with pytest.raises(InvalidRequest):
        plan_upload_targets(fs_store, TRIAL, 1, base[:2], now=NOW)
    with pytest.raises(InvalidRequest):
        plan_upload_targets(fs_store, TRIAL, 1, [*base, base[0]], now=NOW)
    cas = UploadObject(kind=UploadKind.CAS, digest=d, size=1)
    with pytest.raises(InvalidRequest):
        plan_upload_targets(fs_store, TRIAL, 1, [*base, cas, cas], now=NOW)
    with pytest.raises(InvalidRequest):
        plan_upload_targets(fs_store, "bad/trial", 1, base, now=NOW)


def test_accept_upload_checks_digest_before_storing(fs_store: OpenDalBlobStore) -> None:
    body = b"bundle bytes" * 1000
    target = UploadTarget(
        kind=UploadKind.BUNDLE, digest=digest_bytes(body), key=f"bundles/{TRIAL}/a1/bundle.tar.zst"
    )
    with pytest.raises(Conflict):
        accept_upload(fs_store, target, body + b"!")
    assert not fs_store.exists(target.key)
    with pytest.raises(Conflict):
        accept_upload(fs_store, target, io.BytesIO(body[:-1]))
    assert not fs_store.exists(target.key)
    with pytest.raises(InvalidRequest):
        accept_upload(fs_store, target, io.BytesIO(body), max_bytes=100)
    assert accept_upload(fs_store, target, io.BytesIO(body)) == len(body)
    assert fs_store.get(target.key) == body
    # an existing CAS blob is never rewritten
    blob = b"large file"
    cas = UploadTarget(kind=UploadKind.CAS, digest=digest_bytes(blob), key=cas_key(digest_bytes(blob)))
    accept_upload(fs_store, cas, blob)
    accept_upload(fs_store, cas, blob)
    assert fs_store.get(cas.key) == blob


def test_push_bundle_requires_matching_targets(
    make_trial_dir: MakeTrialDir, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    built = _build(_spool(make_trial_dir), tmp_path / "out")
    targets = plan_upload_targets(fs_store, TRIAL, 1, built.upload_objects(), now=NOW)
    sent: list[UploadKind] = []

    def put(target: UploadTarget, stream: BinaryIO) -> None:
        sent.append(target.kind)

    with pytest.raises(Conflict):
        push_bundle(built, targets[:-1], put)
    with pytest.raises(Conflict):
        push_bundle(built, [*targets, targets[0]], put)
    stranger = targets[0].model_copy(update={"digest": digest_bytes(b"other")})
    with pytest.raises(Conflict):
        push_bundle(built, [*targets[1:], stranger], put)
    assert sent == []


def test_full_write_path_with_proxied_uploads(
    make_trial_dir: MakeTrialDir, make_trial: MakeTrial, tmp_path: Path, fs_store: OpenDalBlobStore
) -> None:
    spool = _spool(make_trial_dir, big=20_000)
    report = CanaryScrubber().scan(spool, [CANARY])
    assert report.clean
    built = _build(spool, tmp_path / "out")
    targets = plan_upload_targets(fs_store, TRIAL, 1, built.upload_objects(), now=NOW, proxy=_proxy)
    summary = push_bundle(built, targets, lambda t, s: accept_upload(fs_store, t, s))
    assert len(summary.uploaded) == 4 and summary.skipped == []
    StoreBundleReader(fs_store).verify(built.ref(), deep=True)

    # the same large file in a second trial is deduped
    other = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D"
    src2 = make_trial_dir("second", big=20_000)
    built2 = SeekableBundleBuilder().build(other, src2, tmp_path / "out2", created_at=NOW, cas_threshold=8192)
    targets2 = plan_upload_targets(fs_store, other, 1, built2.upload_objects(), now=NOW, proxy=_proxy)
    summary2 = push_bundle(built2, targets2, lambda t, s: accept_upload(fs_store, t, s))
    assert [t.kind for t in summary2.skipped] == [UploadKind.CAS]

    committed = make_trial(trial_id=TRIAL, state=TrialState.COMMITTED, bundle=built.ref())
    assert prune_spool(spool, ref=built.ref(), committed=committed, keep=True) is False
    assert spool.exists()
    assert prune_spool(spool, ref=built.ref(), committed=committed) is True
    assert not spool.exists()


def test_full_write_path_with_presigned_s3(
    make_trial_dir: MakeTrialDir, make_trial: MakeTrial, tmp_path: Path, s3_store: OpenDalBlobStore
) -> None:
    spool = _spool(make_trial_dir, big=20_000)
    built = _build(spool, tmp_path / "out")
    targets = plan_upload_targets(s3_store, TRIAL, 1, built.upload_objects(), now=NOW, proxy=_proxy)
    assert all(t.url and "X-Amz-Signature" in t.url for t in targets)

    def put(target: UploadTarget, stream: BinaryIO) -> None:
        assert target.url is not None
        resp = httpx.put(target.url, content=stream.read(), headers=target.headers)
        resp.raise_for_status()

    push_bundle(built, targets, put)
    reader = StoreBundleReader(s3_store)
    reader.verify(built.ref())
    assert reader.read(TRIAL, "output/answer.txt") == b"42\n"


def test_quarantine_path_never_uploads(make_trial_dir: MakeTrialDir, fs_store: OpenDalBlobStore) -> None:
    leaked = CANARY.value.get_secret_value().encode()
    spool = _spool(make_trial_dir, files={"output/agent.log": b"echo " + leaked})
    report = CanaryScrubber().scan(spool, [CANARY])
    assert not report.clean
    assert report.findings[0].path == "output/agent.log"
    assert leaked.decode() not in report.model_dump_json()
    assert list(fs_store.list("")) == []


def test_prune_refuses_unless_committed_with_this_bundle(
    make_trial_dir: MakeTrialDir, make_trial: MakeTrial, tmp_path: Path
) -> None:
    spool = _spool(make_trial_dir)
    built = _build(spool, tmp_path / "out")
    ref = built.ref()
    uploading = make_trial(trial_id=TRIAL, state=TrialState.UPLOADING)
    with pytest.raises(Conflict):
        prune_spool(spool, ref=ref, committed=uploading)
    other_bundle = ref.model_copy(update={"digest": digest_bytes(b"other")})
    wrong = make_trial(trial_id=TRIAL, state=TrialState.COMMITTED, bundle=other_bundle)
    with pytest.raises(Conflict):
        prune_spool(spool, ref=ref, committed=wrong)
    stranger = make_trial(state=TrialState.COMMITTED, bundle=ref)
    with pytest.raises(Conflict):
        prune_spool(spool, ref=ref, committed=stranger)
    good = make_trial(trial_id=TRIAL, state=TrialState.COMMITTED, bundle=ref)
    unrelated = tmp_path / "somewhere-else"
    unrelated.mkdir()
    with pytest.raises(InvalidRequest):
        prune_spool(unrelated, ref=ref, committed=good)
    assert spool.exists() and unrelated.exists()
