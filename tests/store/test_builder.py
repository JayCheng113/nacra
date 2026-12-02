from __future__ import annotations

import io
import json
import os
import tarfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pyzstd

from nacra.core.bundle import BundleIndex, EntryStorage, UploadKind, bundle_key
from nacra.core.errors import InvalidRequest
from nacra.core.ids import digest_bytes, digest_file
from nacra.core.interfaces import BundleBuilder
from nacra.store.builder import LocalBundle, SeekableBundleBuilder

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
MakeTrialDir = Callable[..., Path]


def _build(src: Path, out: Path, **kw: object) -> LocalBundle:
    return SeekableBundleBuilder(level=3).build(TRIAL, src, out, created_at=T0, **kw)  # type: ignore[arg-type]


def _tar_members(bundle: Path) -> tuple[bytes, dict[str, tarfile.TarInfo], dict[str, bytes]]:
    with pyzstd.SeekableZstdFile(bundle, "r") as f:
        raw = f.read()
    infos: dict[str, tarfile.TarInfo] = {}
    datas: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
        for info in tar.getmembers():
            infos[info.name] = info
            fobj = tar.extractfile(info)
            assert fobj is not None
            datas[info.name] = fobj.read()
    return raw, infos, datas


def test_implements_protocol() -> None:
    assert isinstance(SeekableBundleBuilder(), BundleBuilder)


@pytest.mark.usefixtures("small_frames")
def test_bundle_layout_offsets_and_cas(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir(big=10_000)
    built = _build(src, tmp_path / "out", cas_threshold=8192, frame_size=2048)
    index = built.index
    assert [e.path for e in index.entries] == sorted(e.path for e in index.entries)
    big = index.find("output/big.bin")
    assert big is not None and big.storage is EntryStorage.CAS and big.offset is None
    assert built.cas_files == {big.digest: src / "output" / "big.bin"}
    assert big.digest == digest_file(src / "output" / "big.bin")

    raw, infos, datas = _tar_members(built.bundle_path)
    assert "output/big.bin" not in infos  # CAS files stay out of the tar
    inline = [e for e in index.entries if e.storage is EntryStorage.INLINE]
    assert sorted(infos) == [e.path for e in inline]
    for entry in inline:
        info = infos[entry.path]
        assert (info.uid, info.gid, info.mtime, info.uname, info.gname) == (0, 0, 0, "", "")
        assert info.mode == entry.mode
        assert entry.offset is not None
        assert raw[entry.offset : entry.offset + entry.size] == datas[entry.path]
        assert digest_bytes(datas[entry.path]) == entry.digest
    assert index.find("output/run.sh").mode == 0o755  # type: ignore[union-attr]
    assert index.find("output/empty.txt").size == 0  # type: ignore[union-attr]
    # frames are bounded by frame_size
    with pyzstd.SeekableZstdFile(built.bundle_path, "r") as f:
        frames, _, dsize = f.seek_table_info
    assert frames >= dsize // 2048


def test_index_result_and_ref(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir(big=10_000)
    built = _build(src, tmp_path / "out", cas_threshold=8192, attempt=2)
    parsed = BundleIndex.model_validate_json(built.index_path.read_bytes())
    assert parsed == built.index and parsed.attempt == 2 and parsed.created_at == T0
    assert built.index_digest == digest_file(built.index_path)
    assert built.result_path.read_bytes() == (src / "result.json").read_bytes()
    assert built.result_digest == built.index.find("result.json").digest  # type: ignore[union-attr]
    ref = built.ref()
    assert ref.key == bundle_key(TRIAL, 2)
    assert ref.digest == digest_file(built.bundle_path) and ref.size == built.bundle_path.stat().st_size
    assert ref.entries == len(built.index.entries) and ref.cas == built.index.cas_digests
    kinds = [o.kind for o in built.upload_objects()]
    assert kinds == [UploadKind.BUNDLE, UploadKind.INDEX, UploadKind.RESULT, UploadKind.CAS]
    for obj in built.upload_objects():
        assert digest_file(built.local_path(obj.kind, obj.digest)) == obj.digest


def test_build_is_deterministic(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir()
    a = _build(src, tmp_path / "a")
    os.utime(src / "output" / "answer.txt", (1_000_000, 1_000_000))
    b = _build(src, tmp_path / "b")
    assert a.bundle_digest == b.bundle_digest
    assert a.index_digest == b.index_digest


def test_default_threshold_and_large_file(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir(big=(1 << 20) + 10)
    built = _build(src, tmp_path / "out")
    assert built.index.cas_threshold == 1 << 20
    assert built.index.find("output/big.bin").storage is EntryStorage.CAS  # type: ignore[union-attr]
    small = make_trial_dir("other", files={"output/almost.bin": b"x" * ((1 << 20) - 1)})
    built2 = _build(small, tmp_path / "out2")
    assert built2.index.find("output/almost.bin").storage is EntryStorage.INLINE  # type: ignore[union-attr]


def test_excludes_symlinks_and_bad_names(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    secret_dir = tmp_path / "tmpfs"
    secret_dir.mkdir()
    (secret_dir / "auth.json").write_text('{"token": "sk-test-FAKE-0000000000"}')
    src = make_trial_dir(files={"output/creds/key.json": b"{}", "adapter/cache/token.txt": b"x"})
    (src / "output" / "link.json").symlink_to(secret_dir / "auth.json")
    (src / "output" / "linkdir").symlink_to(secret_dir)
    (src / "output" / "back\\slash.txt").write_text("odd name")
    built = _build(src, tmp_path / "out", exclude=["output/creds", "adapter/cache/*"])
    paths = {e.path for e in built.index.entries}
    assert not any(p.startswith(("output/creds", "adapter/cache", "output/link")) for p in paths)
    assert "output/back\\slash.txt" not in paths
    assert set(built.excluded) == {"output/creds/", "adapter/cache/token.txt"}
    reasons = dict(built.skipped)
    assert reasons["output/link.json"] == "symlink" and reasons["output/linkdir"] == "symlink"
    assert reasons["output/back\\slash.txt"] == "invalid member name"
    _, _, datas = _tar_members(built.bundle_path)
    assert all(b"sk-test-FAKE" not in d for d in datas.values())


def test_trajectory_is_stored_separately(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    traj = json.dumps({"steps": [{"role": "agent", "text": "hello"}]}).encode()
    src = make_trial_dir(files={"output/agent/trajectory.json": traj})
    built = _build(src, tmp_path / "out", trajectory="output/agent/trajectory.json")
    assert built.trajectory_path is not None and built.trajectory_path.read_bytes() == traj
    assert built.trajectory_digest == digest_bytes(traj)
    assert UploadKind.TRAJECTORY in [o.kind for o in built.upload_objects()]
    # auto-detection of the conventional location
    src2 = make_trial_dir("auto", files={"output/trajectory.json": traj})
    assert _build(src2, tmp_path / "out2").trajectory_digest == digest_bytes(traj)
    # no trajectory: none uploaded, and a stale copy in out_dir is removed
    src3 = make_trial_dir("none")
    built3 = _build(src3, tmp_path / "out2")
    assert built3.trajectory_path is None and not (tmp_path / "out2" / "trajectory.json").exists()
    with pytest.raises(InvalidRequest):
        _build(src3, tmp_path / "out3", trajectory="output/missing.json")


def test_result_json_is_required_and_validated(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir()
    (src / "result.json").unlink()
    with pytest.raises(InvalidRequest, match=r"result\.json"):
        _build(src, tmp_path / "out")
    (src / "result.json").write_text('{"status": "not-a-status"}')
    with pytest.raises(InvalidRequest, match="outcome"):
        _build(src, tmp_path / "out")


def test_bad_arguments(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir()
    builder = SeekableBundleBuilder()
    with pytest.raises(InvalidRequest):
        builder.build("bad/trial", src, tmp_path / "out", created_at=T0)
    with pytest.raises(InvalidRequest):
        builder.build(TRIAL, src, src / "inside", created_at=T0)
    with pytest.raises(InvalidRequest):
        builder.build(TRIAL, tmp_path / "missing", tmp_path / "out", created_at=T0)
    with pytest.raises(InvalidRequest):
        builder.build(TRIAL, src, tmp_path / "out", created_at=T0, attempt=0)
    with pytest.raises(InvalidRequest):
        SeekableBundleBuilder(level=0)


def test_long_and_unicode_member_names(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    long_name = "output/" + "d" * 120 + "/" + "f" * 120 + ".txt"
    src = make_trial_dir(files={long_name: b"long", "output/café.txt": b"unicode"})
    built = _build(src, tmp_path / "out")
    raw, _, datas = _tar_members(built.bundle_path)
    assert datas[long_name] == b"long" and datas["output/café.txt"] == b"unicode"
    for path in (long_name, "output/café.txt"):
        entry = built.index.find(path)
        assert entry is not None and entry.offset is not None
        assert raw[entry.offset : entry.offset + entry.size] == datas[path]


def test_attempt_comes_from_the_trial_snapshot(make_trial_dir: MakeTrialDir, tmp_path: Path) -> None:
    src = make_trial_dir(files={"trial.json": json.dumps({"id": TRIAL, "attempt": 3}).encode()})
    assert _build(src, tmp_path / "a").index.attempt == 3
    assert _build(src, tmp_path / "b").ref().key == bundle_key(TRIAL, 3)
    assert _build(src, tmp_path / "c", attempt=2).index.attempt == 2  # explicit wins
    other = make_trial_dir(
        "other", files={"trial.json": json.dumps({"id": "tr_other", "attempt": 4}).encode()}
    )
    assert _build(other, tmp_path / "d").index.attempt == 1
    broken = make_trial_dir("broken", files={"trial.json": b"not json"})
    assert _build(broken, tmp_path / "e").index.attempt == 1
