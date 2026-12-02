"""Materializing a version (reflink or copy) and deterministic archives."""

from __future__ import annotations

import errno
import io
import os
import shutil
import stat
import tarfile
from pathlib import Path

import pytest

from nacra.core.errors import InvalidRequest, NacraError, NotFound
from nacra.tasks import GitTaskStore, system_reflink
from nacra.tasks.files import Reflinker

BIG = os.urandom(200_000)


@pytest.fixture
def imported(store, make_task, alice):
    src = make_task(
        "t1",
        {
            "environment/assets/model.bin": BIG,
            "environment/link": "symlink:assets/model.bin",
            "tests/deep/a/b/c.txt": "deep\n",
        },
    )
    return store.import_dir("t1", src, message="m", author=alice)


def _tree_files(root: Path) -> dict[str, tuple[str, bytes | str, bool]]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            out[rel] = ("link", os.readlink(p), False)
        elif p.is_file():
            out[rel] = ("file", p.read_bytes(), bool(p.stat().st_mode & stat.S_IXUSR))
    return out


def test_materialize_round_trips_to_the_same_version(store, imported, tmp_path, alice):
    dest = store.materialize("t1", imported.id, tmp_path / "out" / "t1")
    files = _tree_files(dest)
    assert files["environment/assets/model.bin"][1] == BIG
    assert files["environment/link"] == ("link", "assets/model.bin", False)
    assert files["tests/test.sh"][2] is True and files["instruction.md"][2] is False
    # importing the materialized directory gives back the identical tree id
    assert store.import_dir("t1", dest, message="again", author=alice) == imported


def test_materialize_by_commit_and_into_an_empty_dir(store, imported, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    store.materialize("t1", imported.commit, empty)
    assert (empty / "instruction.md").is_file()


def test_materialize_refuses_a_non_empty_destination(store, imported, tmp_path):
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_text("mine")
    with pytest.raises(InvalidRequest):
        store.materialize("t1", imported.id, busy)
    assert (busy / "keep.txt").read_text() == "mine"
    with pytest.raises(NotFound):
        store.materialize("t1", "0" * 40, tmp_path / "x")


def test_archive_is_deterministic_and_normalized(store, imported):
    data = store.archive("t1", imported.id)
    assert data == store.archive("t1", imported.commit)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        assert names == sorted(names, key=lambda n: n.encode())
        for m in members:
            assert (m.uid, m.gid, m.uname, m.gname, m.mtime) == (0, 0, "", "", 0)
            if m.isdir():
                assert m.mode == 0o755
            elif m.issym():
                assert m.linkname == "assets/model.bin"
        by_name = {m.name: m for m in members}
        assert by_name["tests/test.sh"].mode == 0o755
        assert by_name["instruction.md"].mode == 0o644
        assert tar.extractfile("environment/assets/model.bin").read() == BIG


def test_archive_bytes_depend_only_on_content(store, imported, make_task, tmp_path, clock, bob):
    # a second store, another task name, author and time: same tree -> same archive bytes
    other = GitTaskStore(tmp_path / "other" / "tasks.git", clock=clock, reflink=None)
    clock.advance(86400)
    src = make_task(
        "t1",
        {
            "environment/assets/model.bin": BIG,
            "environment/link": "symlink:assets/model.bin",
            "tests/deep/a/b/c.txt": "deep\n",
        },
    )
    v = other.import_dir("renamed", src, message="m", author=bob)
    assert v.id == imported.id
    assert other.archive("renamed", v.id) == store.archive("t1", imported.id)


def test_archive_extracts_to_the_same_version(store, imported, tmp_path, alice):
    out = tmp_path / "extracted"
    with tarfile.open(fileobj=io.BytesIO(store.archive("t1", imported.id))) as tar:
        tar.extractall(out, filter="tar")
    assert store.import_dir("t1", out, message="m", author=alice).id == imported.id


class RecordingReflink:
    """A stand-in for FICLONE on filesystems without reflinks: copies and records the calls."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[Path, Path]] = []
        self.fail = fail

    def __call__(self, src: Path, dst: Path) -> None:
        if self.fail:
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")
        self.calls.append((src, dst))
        shutil.copyfile(src, dst)


def test_big_files_are_reflinked_from_the_blob_cache(home, clock, make_task, alice, tmp_path):
    reflink = RecordingReflink()
    store = GitTaskStore(home / "tasks.git", clock=clock, reflink=reflink, reflink_threshold=100_000)
    v = store.import_dir(
        "t1", make_task("t1", {"environment/assets/model.bin": BIG}), message="m", author=alice
    )
    a = store.materialize("t1", v.id, tmp_path / "a")
    b = store.materialize("t1", v.id, tmp_path / "b")

    cloned = [dst for _, dst in reflink.calls if not dst.name.startswith(".reflink-probe")]
    assert cloned == [a / "environment/assets/model.bin", b / "environment/assets/model.bin"]
    cache_files = [p for p in store.blob_cache_dir.rglob("*") if p.is_file()]
    assert len(cache_files) == 1 and cache_files[0].read_bytes() == BIG
    assert not os.access(cache_files[0], os.W_OK) or os.geteuid() == 0
    # clones are independent, writable files
    (a / "environment/assets/model.bin").write_bytes(b"edited")
    assert (b / "environment/assets/model.bin").read_bytes() == BIG
    assert cache_files[0].read_bytes() == BIG
    assert store.prune_blob_cache() == 1
    assert not any(p.is_file() for p in store.blob_cache_dir.rglob("*"))


def test_without_reflink_support_files_are_copied_and_nothing_is_cached(
    home, clock, make_task, alice, tmp_path
):
    store = GitTaskStore(
        home / "tasks.git", clock=clock, reflink=RecordingReflink(fail=True), reflink_threshold=1000
    )
    v = store.import_dir(
        "t1", make_task("t1", {"environment/assets/model.bin": BIG}), message="m", author=alice
    )
    dest = store.materialize("t1", v.id, tmp_path / "a")
    assert (dest / "environment/assets/model.bin").read_bytes() == BIG
    assert not any(p.is_file() for p in store.blob_cache_dir.rglob("*"))


def test_reflink_probe_is_cached_per_filesystem_pair(tmp_path):
    reflink = RecordingReflink(fail=True)
    calls = []

    def counting(src: Path, dst: Path) -> None:
        calls.append(dst)
        reflink(src, dst)

    r = Reflinker(counting)
    assert r.supported(tmp_path, tmp_path) is False
    assert r.supported(tmp_path, tmp_path) is False
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []  # the probe cleans up


def test_system_reflink_answers_without_raising(tmp_path):
    # True on btrfs/XFS/APFS, False elsewhere (ext4, tmpfs); never an exception
    assert Reflinker(system_reflink).supported(tmp_path, tmp_path) in (True, False)


def test_a_tampered_blob_cache_is_detected(home, clock, make_task, alice, tmp_path):
    store = GitTaskStore(
        home / "tasks.git", clock=clock, reflink=RecordingReflink(), reflink_threshold=100_000
    )
    v = store.import_dir(
        "t1", make_task("t1", {"environment/assets/model.bin": BIG}), message="m", author=alice
    )
    store.materialize("t1", v.id, tmp_path / "a")
    (cached,) = [p for p in store.blob_cache_dir.rglob("*") if p.is_file()]
    cached.chmod(0o644)
    cached.write_bytes(b"x" * len(BIG))  # same size, different content
    with pytest.raises(NacraError, match="does not reproduce"):
        store.open_workspace("t1", holder=alice, lease_id="ls_x", root=home / "ws")
    assert list((home / "ws").iterdir()) == []  # nothing half-made is left behind
    store.prune_blob_cache()
    ws = store.open_workspace("t1", holder=alice, lease_id="ls_x", root=home / "ws")
    assert (Path(ws.path) / "environment/assets/model.bin").read_bytes() == BIG
    cached_again = next(p for p in store.blob_cache_dir.rglob("*") if p.is_file())
    cached_again.chmod(0o644)
    cached_again.write_bytes(b"short")  # a size mismatch is repaired on the next use
    out = store.materialize("t1", v.id, tmp_path / "b")
    assert (out / "environment/assets/model.bin").read_bytes() == BIG
