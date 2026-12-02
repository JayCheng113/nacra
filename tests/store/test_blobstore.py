from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from nacra.core.config import StoreTier, load_config
from nacra.core.errors import InvalidRequest, NotFound, Unavailable
from nacra.core.interfaces import BlobStore
from nacra.store.blobstore import (
    FS_TMP_DIR,
    OpenDalBlobStore,
    TieredBlobStore,
    check_key,
    hot_store,
    open_stores,
    open_tier,
    resolve_tier_options,
)


def test_implements_protocol(any_store: OpenDalBlobStore) -> None:
    assert isinstance(any_store, BlobStore)


def test_put_get_range_exists_size_delete(any_store: OpenDalBlobStore) -> None:
    store = any_store
    key = "bundles/tr_x/a1/index.json"
    assert not store.exists(key)
    store.put(key, b"0123456789")
    assert store.exists(key)
    assert store.get(key) == b"0123456789"
    assert store.size(key) == 10
    assert store.get_range(key, 2, 3) == b"234"
    assert store.get_range(key, 8, 10) == b"89"  # clamped at the end
    assert store.get_range(key, 10, 5) == b""
    assert store.get_range(key, 3, 0) == b""
    store.delete(key)
    assert not store.exists(key)
    store.delete(key)  # deleting a missing key is not an error
    with pytest.raises(NotFound):
        store.get(key)
    with pytest.raises(NotFound):
        store.size(key)


def test_streaming_put_of_large_object(any_store: OpenDalBlobStore, tmp_path: Path) -> None:
    data = os.urandom(3 << 20) * 7  # 21 MiB: several 8 MiB parts on S3
    any_store.put("cas/blake3/aa/bb/big", io.BytesIO(data))
    assert any_store.size("cas/blake3/aa/bb/big") == len(data)
    assert any_store.get_range("cas/blake3/aa/bb/big", 9 << 20, 16) == data[9 << 20 : (9 << 20) + 16]
    src = tmp_path / "small.bin"
    src.write_bytes(b"small file")
    any_store.put_file("results/x", src)
    assert any_store.get("results/x") == b"small file"
    assert b"".join(any_store.iter_chunks("cas/blake3/aa/bb/big", 5 << 20)) == data


def test_list_by_prefix(any_store: OpenDalBlobStore) -> None:
    for key in ["bundles/tr_a/a1/index.json", "bundles/tr_a/a2/index.json", "bundles/tr_ab/a1/x", "cas/k"]:
        any_store.put(key, b"x")
    assert list(any_store.list("bundles/tr_a/")) == [
        "bundles/tr_a/a1/index.json",
        "bundles/tr_a/a2/index.json",
    ]
    assert list(any_store.list("bundles/tr_a")) == [
        "bundles/tr_a/a1/index.json",
        "bundles/tr_a/a2/index.json",
        "bundles/tr_ab/a1/x",
    ]
    assert list(any_store.list("nothing/here/")) == []
    assert "cas/k" in list(any_store.list(""))


def test_fs_writes_are_atomic_and_tmp_dir_is_hidden(fs_store: OpenDalBlobStore, tmp_path: Path) -> None:
    fs_store.put("a/b", b"1")
    assert (tmp_path / "store" / "a" / "b").read_bytes() == b"1"
    assert all(not k.startswith(FS_TMP_DIR) for k in fs_store.list(""))


def test_a_failed_fs_put_leaves_no_temp_file(tmp_path: Path) -> None:
    """A put cut off by the file system (here a 1 MiB file-size limit; a full disk alike) removes its
    temporary file at once, so worker retries do not pile up partial copies (round 4: NEW-1), and
    says why (reason file_too_large)."""
    script = textwrap.dedent(
        """
        import json, os, resource, signal, sys
        from pathlib import Path
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        from nacra.core.errors import Unavailable
        from nacra.store.blobstore import FS_TMP_DIR, OpenDalBlobStore
        root = Path(sys.argv[1])
        store = OpenDalBlobStore("local", "fs", {"root": str(root)}, role="hot")
        reasons = []
        for data in (os.urandom(3 << 20), open(sys.argv[2], "rb")):
            try:
                store.put("bundles/tr_x/a1/bundle.tar.zst", data)
            except Unavailable as exc:
                reasons.append(exc.details.get("reason"))
        store.put("bundles/tr_x/a1/index.json", b"{}")  # a small write still works
        left = [p.name for p in (root / FS_TMP_DIR).rglob("*") if p.is_file()]
        print(json.dumps({"reasons": reasons, "left": left, "health": store.health()["ok"]}))
        """
    )
    big = tmp_path / "spool.bin"
    big.write_bytes(os.urandom(20 << 20))  # a streamed put: several chunks
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "store"), str(big)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        cwd=tmp_path,
    )
    result = json.loads(out.stdout)
    assert result == {"reasons": ["file_too_large", "file_too_large"], "left": [], "health": True}
    assert not (tmp_path / "store" / "bundles" / "tr_x" / "a1" / "bundle.tar.zst").exists()


def test_fs_put_permission_and_directory_errors_name_the_root(
    fs_store: OpenDalBlobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A put refused by the tier's set-up says what to fix, naming the root and the errno, instead
    of the generic 'configure the blobs component' (round 5: R5-ST-4); nothing is left behind."""
    root = tmp_path / "store"
    # a directory at the destination (EISDIR)
    (root / "bundles" / "t3" / "a1" / "bundle.tar.zst").mkdir(parents=True)
    with pytest.raises(Unavailable) as caught:
        fs_store.put("bundles/t3/a1/bundle.tar.zst", b"d" * 1000)
    err = caught.value.to_dict()
    assert err["reason"] == "not_a_file" and err["errno"] == "EISDIR"
    assert str(root) in err["fix"] and "bundles/t3/a1/bundle.tar.zst" in err["fix"]
    assert "configure the blobs component" not in err["fix"]
    # a file where a directory of the key should be (ENOTDIR)
    (root / "bundles" / "t5").write_bytes(b"x")
    with pytest.raises(Unavailable) as caught:
        fs_store.put("bundles/t5/a1/index.json", b"{}")
    assert caught.value.details["reason"] == "not_a_file" and caught.value.details["errno"] == "ENOTDIR"
    # permissions (EACCES at the temporary file, as for a read-only root or .nacra-tmp)
    real_open = os.open

    def refused(path, flags, mode=0o777):  # type: ignore[no-untyped-def]
        if FS_TMP_DIR in str(path):
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", refused)
    with pytest.raises(Unavailable) as caught:
        fs_store.put("cas/ab/cd", b"x")
    monkeypatch.setattr(os, "open", real_open)
    err = caught.value.to_dict()
    assert err["reason"] == "permission" and err["errno"] == "EACCES"
    assert str(root) in err["fix"] and FS_TMP_DIR in err["fix"] and "retried" in err["fix"]
    # another errno stays without a reason but names it
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")))
    with pytest.raises(Unavailable) as caught:
        fs_store.put("cas/ab/ef", b"x")
    monkeypatch.setattr(os, "fsync", real_fsync)
    err = caught.value.to_dict()
    assert "reason" not in err and err["errno"] == "EIO" and "EIO" in err["fix"] and str(root) in err["fix"]
    assert list((root / FS_TMP_DIR).iterdir()) == []


def test_a_full_disk_is_unavailable_with_a_fix_and_leaves_nothing(
    fs_store: OpenDalBlobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fsync = os.fsync

    def full(fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(Unavailable) as caught:
        fs_store.put("cas/ab/cd", b"x" * 4096)
    monkeypatch.setattr(os, "fsync", real_fsync)
    err = caught.value.to_dict()
    assert err["reason"] == "disk_full" and str(tmp_path / "store") in err["fix"]
    assert not fs_store.health()["ok"]
    assert list((tmp_path / "store" / FS_TMP_DIR).iterdir()) == []
    assert not fs_store.exists("cas/ab/cd")

    # a stream that fails half way leaves nothing either
    class Broken(io.RawIOBase):
        def readable(self) -> bool:
            return True

        def read(self, n: int = -1) -> bytes:
            raise Unavailable("blobs", "the source tier stalled")

    with pytest.raises(Unavailable, match="source tier"):
        fs_store.put("cas/ab/ef", Broken())  # type: ignore[arg-type]
    assert list((tmp_path / "store" / FS_TMP_DIR).iterdir()) == []
    fs_store.put("cas/ab/cd", b"ok")
    assert fs_store.get("cas/ab/cd") == b"ok" and fs_store.health()["ok"]


@pytest.mark.parametrize("key", ["", "/abs", "a/../b", "a//b", "a/./b", "dir/", "a\\b", f"{FS_TMP_DIR}/x"])
def test_bad_keys_are_rejected(key: str, mem_store: OpenDalBlobStore) -> None:
    with pytest.raises(InvalidRequest):
        check_key(key)
    with pytest.raises(InvalidRequest):
        mem_store.put(key, b"x")


def test_presign_on_fs_is_unavailable(fs_store: OpenDalBlobStore) -> None:
    assert fs_store.presign_put("cas/x", 60) is None


def test_presigned_put_on_s3(s3_store: OpenDalBlobStore, s3_endpoint: str, s3_env: dict[str, str]) -> None:
    signed = s3_store.presign_put("bundles/tr_p/a1/bundle.tar.zst", 600)
    assert signed is not None
    url, headers = signed
    assert url.startswith(s3_endpoint) and "X-Amz-Signature" in url
    assert s3_env["NACRA_TEST_S3_SECRET"] not in url and s3_env["NACRA_TEST_S3_SECRET"] not in str(headers)
    resp = httpx.put(url, content=b"direct upload", headers=headers)
    assert resp.status_code == 200
    assert s3_store.get("bundles/tr_p/a1/bundle.tar.zst") == b"direct upload"
    guarded = s3_store.presign_put("cas/blake3/00/11/x", 600, if_not_exists=True)
    assert guarded is not None
    objects = json.loads(httpx.get(f"{s3_endpoint}/_mock/objects").text)
    assert any(k.endswith("bundles/tr_p/a1/bundle.tar.zst") for k in objects)


# ------------------------------------------------------------------------------------ tiers


def test_tier_options_reject_literal_credentials() -> None:
    for key, value in [
        ("secret_access_key", "x" * 20),
        ("access_key_id", "test-FAKE"),
        ("refresh_token", "test-FAKE"),
        ("password", "test-FAKE"),
        ("client_secret", "test-FAKE"),
    ]:
        tier = StoreTier(name="t", scheme="s3", options={"bucket": "b", key: value})
        with pytest.raises(InvalidRequest) as err:
            resolve_tier_options(tier, env={})
        assert value not in err.value.message  # the error names the option, never the value
    tier = StoreTier(name="t", scheme="s3", options={"bucket": "b", "endpoint": "sk-test-FAKE-value"})
    with pytest.raises(InvalidRequest):
        resolve_tier_options(tier, env={})


def test_tier_env_indirection() -> None:
    tier = StoreTier(name="t", scheme="s3", options={"bucket": "b", "secret_access_key_env": "MY_S3_SECRET"})
    assert resolve_tier_options(tier, env={"MY_S3_SECRET": "test-FAKE"}) == {
        "bucket": "b",
        "secret_access_key": "test-FAKE",
    }
    with pytest.raises(InvalidRequest) as err:
        resolve_tier_options(tier, env={})
    assert "MY_S3_SECRET" in err.value.message
    bad = StoreTier(name="t", scheme="s3", options={"secret_access_key_env": "not a var"})
    with pytest.raises(InvalidRequest):
        resolve_tier_options(bad, env={})


@pytest.mark.parametrize("scheme", ["gdrive", "dropbox", "sftp", "onedrive"])
def test_consumer_drives_and_sftp_are_cold_only(scheme: str) -> None:
    hot = StoreTier(name="t", scheme=scheme, role="hot", options={"root": "/x"})
    with pytest.raises(InvalidRequest, match="cold"):
        resolve_tier_options(hot, env={})
    cold = StoreTier(name="t", scheme=scheme, role="cold", options={"root": "/x", "refresh_token_env": "TOK"})
    assert resolve_tier_options(cold, env={"TOK": "test-FAKE"})["refresh_token"] == "test-FAKE"


def test_unavailable_or_misconfigured_scheme_is_invalid_request() -> None:
    tier = StoreTier(name="nas", scheme="sftp", role="cold", options={"endpoint": "ssh://127.0.0.1:1"})
    with pytest.raises(InvalidRequest):
        open_tier(tier, env={})
    drive = StoreTier(name="drive", scheme="gdrive", role="cold", options={"root": "/x"})
    with pytest.raises(InvalidRequest):  # no token configured
        open_tier(drive, env={})


def test_default_and_configured_tiers(
    tmp_path: Path, make_s3_tier: Callable[[str], StoreTier], s3_env: dict[str, str]
) -> None:
    home = tmp_path / "home"
    cfg = load_config(home, env={})
    stores = open_stores(cfg, env={})
    assert list(stores) == ["local"]
    assert stores["local"].scheme == "fs"
    assert (home / "store").is_dir()
    (home / "config.yaml").write_text(
        "store:\n  tiers:\n"
        "    - {name: rel, scheme: fs, role: hot, options: {root: blobs}}\n"
        f"    - {{name: archive, scheme: fs, role: cold, options: {{root: {tmp_path / 'cold'}}}}}\n"
    )
    cfg = load_config(home, env={})
    store = hot_store(cfg, env={})
    assert store.name == "rel"
    store.put("k", b"v")
    assert (home / "blobs" / "k").read_bytes() == b"v"
    assert sorted(open_stores(cfg, env={})) == ["archive", "rel"]
    s3 = open_tier(make_s3_tier("/tiers"), env=s3_env)
    s3.put("k", b"v")
    assert s3.get("k") == b"v"
    assert s3_env["NACRA_TEST_S3_SECRET"] not in repr(s3)


def test_a_stalled_backend_times_out_as_unavailable(make_s3_tier, s3_env: dict[str, str]) -> None:
    """A backend that accepts connections but never answers fails within the tier's timeout."""
    import socket
    import time

    from nacra.core.errors import Unavailable

    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(16)  # never accepted, never answered
    try:
        port = silent.getsockname()[1]
        tier = make_s3_tier("/stalled").model_copy(update={"timeout_s": 1.0})
        tier = tier.model_copy(update={"options": {**tier.options, "endpoint": f"http://127.0.0.1:{port}"}})
        store = open_tier(tier, env=s3_env)
        assert store.health()["ok"]
        start = time.monotonic()
        with pytest.raises(Unavailable) as err:
            store.exists("cas/blake3/00/00/x")
        assert time.monotonic() - start < 10
        assert err.value.details["component"] == "blobs" and err.value.http_status == 503
        health = store.health()
        assert not health["ok"] and "exists" in health["error"]
    finally:
        silent.close()


def test_fingerprint_changes_when_an_object_is_rewritten(fs_store: OpenDalBlobStore, tmp_path: Path) -> None:
    import time

    key = "cas/blake3/00/11/abc"
    fs_store.put(key, b"0123456789")
    first = fs_store.fingerprint(key)
    assert fs_store.fingerprint(key) == first
    time.sleep(0.01)
    path = tmp_path / "store" / key
    with open(path, "r+b") as f:  # same size, one byte flipped in place
        f.seek(3)
        f.write(b"X")
    assert fs_store.fingerprint(key) != first


def test_move(any_store: OpenDalBlobStore) -> None:
    any_store.put("cas/blake3/aa/bb/x", b"payload" * 1000)
    any_store.move("cas/blake3/aa/bb/x", "quarantine/cas/blake3/aa/bb/x")
    assert not any_store.exists("cas/blake3/aa/bb/x")
    assert any_store.get("quarantine/cas/blake3/aa/bb/x") == b"payload" * 1000


# ------------------------------------------------------------------------------ tiered reads


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class _DownTier:
    """A tier that fails every call with ``Unavailable`` after ``stall_s`` (on the fake clock)."""

    def __init__(self, clock: _Clock, stall_s: float, name: str = "hot", timeout_s: float = 15.0) -> None:
        self.name, self.role, self.timeout_s = name, "hot", timeout_s
        self.clock, self.stall_s, self.calls = clock, stall_s, 0

    def _fail(self, *args: object) -> bytes:
        self.calls += 1
        self.clock.t += self.stall_s
        raise Unavailable("blobs", f"blob store {self.name!r}: get failed: timed out", store=self.name)

    get = exists = size = _fail


def _stalled_s3(make_s3_tier, s3_env, timeout_s: float = 1.0):  # type: ignore[no-untyped-def]
    import socket

    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(16)  # never accepted, never answered
    tier = make_s3_tier("/stalled").model_copy(update={"timeout_s": timeout_s, "name": "moto"})
    tier = tier.model_copy(
        update={"options": {**tier.options, "endpoint": f"http://127.0.0.1:{silent.getsockname()[1]}"}}
    )
    return silent, open_tier(tier, env=s3_env)


def test_reads_fall_back_to_the_warm_tier_when_the_hot_tier_is_unavailable(
    make_s3_tier, s3_env: dict[str, str], tmp_path: Path
) -> None:
    silent, hot = _stalled_s3(make_s3_tier, s3_env)
    try:
        warm = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "old")}, role="warm")
        warm.put("bundles/tr_x/a1/index.json", b"{}")
        tiered = TieredBlobStore(hot, [warm])
        assert tiered.get("bundles/tr_x/a1/index.json") == b"{}"
        assert tiered.exists("bundles/tr_x/a1/index.json")
        assert tiered.size("bundles/tr_x/a1/index.json") == 2
        # an object no tier that answered has: the hot tier may hold it, so Unavailable, not NotFound
        with pytest.raises(Unavailable) as err:
            tiered.get("bundles/tr_y/a1/index.json")
        assert err.value.details["store"] == "moto"
        with pytest.raises(Unavailable):
            tiered.exists("cas/blake3/00/00/y")
    finally:
        silent.close()


def test_a_stalled_tier_is_skipped_until_it_answers(tmp_path: Path) -> None:
    clock = _Clock()
    hot = _DownTier(clock, stall_s=15.0)  # every call stalls for its whole timeout
    warm = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "old")}, role="warm")
    warm.put("k/a", b"a")
    tiered = TieredBlobStore(hot, [warm])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    assert tiered.get("k/a") == b"a" and hot.calls == 1
    for _ in range(5):  # skipped: the stalled tier is not asked again for objects warm has
        assert tiered.get("k/a") == b"a"
    assert hot.calls == 1
    with pytest.raises(Unavailable) as err:  # still not NotFound: the skipped tier may have it
        tiered.get("k/missing")  # no other tier has it: the skipped tier is asked after all
    assert err.value.details["store"] == "hot" and hot.calls == 2
    clock.t += 3600.0  # however long it lasts, a skip ends only when the tier answers
    for _ in range(3):
        assert tiered.get("k/a") == b"a"
    assert hot.calls == 2
    # a tier that fails fast is not skipped (a quick refusal costs nothing to retry)
    quick = _DownTier(clock, stall_s=0.0)
    tiered = TieredBlobStore(quick, [warm])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    for _ in range(3):
        assert tiered.get("k/a") == b"a"
    assert quick.calls == 3
    # NotFound only when every tier answered NotFound
    healthy = TieredBlobStore(OpenDalBlobStore("h", "memory", {}), [warm])
    with pytest.raises(NotFound):
        healthy.get("k/missing")
    assert not healthy.exists("k/missing")


def test_move_skips_a_stalled_tier(tmp_path: Path) -> None:
    """A quarantine move of a warm-only object is made on the warm tier while the hot tier is
    skipped, not refused after waiting on it (round 4: R4-ST-6)."""
    clock = _Clock()
    hot = _DownTier(clock, stall_s=15.0)
    hot.move = hot._fail  # type: ignore[method-assign]
    warm = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "old")}, role="warm")
    warm.put("cas/blake3/aa/bb/x", b"x")
    tiered = TieredBlobStore(hot, [warm])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    assert tiered.get("cas/blake3/aa/bb/x") == b"x" and hot.calls == 1  # the stall: hot is skipped
    tiered.move("cas/blake3/aa/bb/x", "quarantine/cas/blake3/aa/bb/x.1")
    assert hot.calls == 1
    assert warm.get("quarantine/cas/blake3/aa/bb/x.1") == b"x" and not warm.exists("cas/blake3/aa/bb/x")
    with pytest.raises(Unavailable):  # an object no answering tier has: the skipped tier may hold it
        tiered.move("cas/blake3/aa/bb/y", "quarantine/y")


class _FlakyTier:
    """A working memory tier whose reads fail with ``Unavailable`` after ``stall_s`` while ``down``,
    or block until ``release`` is set while ``hold``."""

    def __init__(self, clock: _Clock, stall_s: float = 1.5) -> None:
        self.inner = OpenDalBlobStore("hot", "memory", {}, role="hot")
        self.name, self.role, self.timeout_s = "hot", "hot", 60.0
        self.clock, self.stall_s, self.calls = clock, stall_s, 0
        self.down, self.hold, self.entered, self.release = False, False, threading.Event(), threading.Event()

    def _read(self, op: str, key: str) -> object:
        self.calls += 1
        if self.hold:
            self.entered.set()
            self.release.wait(10)
        if self.down:
            self.clock.t += self.stall_s
            raise Unavailable("blobs", f"blob store 'hot': {op} {key!r} failed: 503", store="hot", key=key)
        return getattr(self.inner, op)(key)

    def get(self, key: str) -> object:
        return self._read("get", key)

    def exists(self, key: str) -> object:
        return self._read("exists", key)

    def size(self, key: str) -> object:
        return self._read("size", key)


def test_one_slow_failure_of_the_only_tier_does_not_black_out_reads() -> None:
    clock = _Clock()
    hot = _FlakyTier(clock)
    hot.inner.put("bundles/tr_x/a1/index.json", b"{}")
    tiered = TieredBlobStore(hot, [])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    hot.down = True
    with pytest.raises(Unavailable):  # one GET that fails after 1.5 s (a 5xx after the SDK's retries)
        tiered.get("bundles/tr_x/a1/index.json")
    hot.down = False  # healthy again, well within its 60 s window
    clock.t += 5
    assert tiered.get("bundles/tr_x/a1/index.json") == b"{}"  # no other tier: asked anyway
    assert tiered.exists("bundles/tr_x/a1/index.json") and not tiered.exists("bundles/tr_y/a1/index.json")
    assert tiered.size("bundles/tr_x/a1/index.json") == 2 and not tiered._skip  # recovered: not skipped


def test_a_skipped_tier_that_no_other_tier_backs_is_asked_by_one_reader_at_a_time() -> None:
    clock = _Clock()
    hot = _FlakyTier(clock)
    hot.inner.put("k/a", b"a")
    tiered = TieredBlobStore(hot, [])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    hot.down = True
    with pytest.raises(Unavailable):
        tiered.get("k/a")  # stalls: skipped from now on
    hot.hold = True  # the next reader's try hangs ...
    results: list[object] = []
    reader = threading.Thread(target=lambda: results.append(tiered.get("k/a")))
    hot.down = False
    reader.start()
    assert hot.entered.wait(10)
    calls = hot.calls
    with pytest.raises(Unavailable) as err:  # ... so others fail fast instead of piling onto it
        tiered.get("k/a")
    assert "skip" in err.value.message and hot.calls == calls
    hot.release.set()
    reader.join(10)
    assert results == [b"a"]
    hot.hold = False
    assert tiered.get("k/a") == b"a"


def test_get_range_on_a_stalled_tier_takes_one_timeout(make_s3_tier, s3_env: dict[str, str]) -> None:
    """The range-clamp retry runs only for a range past the end, never after a timeout."""
    import time

    silent, store = _stalled_s3(make_s3_tier, s3_env, timeout_s=1.0)
    try:
        start = time.monotonic()
        with pytest.raises(Unavailable) as err:
            store.get_range("bundles/tr_x/a1/bundle.tar.zst", 0, 16)
        elapsed = time.monotonic() - start
        assert "get_range" in err.value.message
        assert elapsed < 1.8, elapsed  # one timeout of 1 s, not two (read, then stat to clamp)
    finally:
        silent.close()


def test_presign_does_not_mark_a_failing_tier_healthy(make_s3_tier, s3_env: dict[str, str]) -> None:
    silent, store = _stalled_s3(make_s3_tier, s3_env)
    try:
        with pytest.raises(Unavailable):
            store.exists("cas/blake3/00/00/x")
        assert not store.health()["ok"]
        assert store.presign_put("bundles/tr_x/a1/bundle.tar.zst", 60) is not None  # signs locally
        assert not store.health()["ok"]  # still failing: presigning reached no backend
    finally:
        silent.close()


def test_leftover_partial_writes_are_removed_at_open(tmp_path: Path) -> None:
    import time

    root = tmp_path / "store"
    tmp = root / FS_TMP_DIR
    tmp.mkdir(parents=True)
    old = tmp / "e62a129b.TLA32d3g"  # a write a crash cut off, hours ago
    old.write_bytes(b"x" * 4096)
    stamp = time.time() - 2 * 3600
    os.utime(old, (stamp, stamp))
    running = tmp / "0f1e2d3c.Qw8RtY2a"  # a write another process is making right now
    running.write_bytes(b"y")
    store = OpenDalBlobStore("local", "fs", {"root": str(root)})
    assert not old.exists() and running.exists()
    store.put("bundles/tr_x/a1/index.json", b"{}")  # writes still work
    assert store.get("bundles/tr_x/a1/index.json") == b"{}"
    # the daemon's hourly maintenance removes what a crash leaves later (here: aged by hand)
    os.utime(running, (stamp, stamp))
    assert TieredBlobStore(store).clean_tmp() == (1, 1)
    assert not running.exists()


def test_a_recovered_tier_is_read_first_again_after_one_answer(tmp_path: Path) -> None:
    clock = _Clock()
    hot = _FlakyTier(clock)
    hot.inner.put("k/new", b"new")
    hot.inner.put("k/both", b"hot copy")
    warm = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "old")}, role="warm")
    warm.put("k/both", b"warm copy")
    tiered = TieredBlobStore(hot, [warm])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    hot.down = True
    assert tiered.get("k/both") == b"warm copy"  # the stall starts the skip
    hot.down = False
    assert tiered.get("k/both") == b"warm copy"  # still skipped: warm answers
    assert tiered.get("k/new") == b"new"  # only the skipped tier has it: asked, and it answers
    assert not tiered._skip
    assert tiered.get("k/both") == b"hot copy"  # in order again


def test_a_skip_never_lapses_while_a_probe_is_in_flight(tmp_path: Path) -> None:
    """Readers of objects on a healthy tier never wait on a stalled one, however long its probe
    takes; readers that need the stalled tier try it one at a time."""
    clock = _Clock()
    hot = _FlakyTier(clock, stall_s=60.0)
    hot.inner.put("k/hot-only", b"h")
    warm = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "old")}, role="warm")
    warm.put("k/warm", b"w")
    tiered = TieredBlobStore(hot, [warm])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    hot.down = True
    assert tiered.get("k/warm") == b"w" and hot.calls == 1  # stalled: skipped from now on
    hot.down, hot.hold = False, True  # the next try of the hot tier hangs until released
    results: list[object] = []
    prober = threading.Thread(target=lambda: results.append(tiered.get("k/hot-only")))
    prober.start()
    assert hot.entered.wait(10)
    calls = hot.calls
    clock.t += 3600.0  # the probe outlasts any window
    for _ in range(5):
        assert tiered.get("k/warm") == b"w"  # served by warm, the stalled tier is not asked
        with pytest.raises(Unavailable):
            tiered.get("k/hot-only")  # the probe is in flight: fail fast, do not pile on
    assert hot.calls == calls
    hot.release.set()
    prober.join(10)
    assert results == [b"h"] and not tiered._skip


def test_a_skipped_tier_error_names_the_requested_key() -> None:
    clock = _Clock()
    hot = _FlakyTier(clock)
    hot.inner.put("bundles/tr_a/a1/index.json", b"{}")
    hot.inner.put("bundles/tr_b/a1/index.json", b"{}")
    tiered = TieredBlobStore(hot, [])  # type: ignore[arg-type]
    tiered.monotonic = clock  # type: ignore[method-assign]
    tiered.wall_clock = lambda: 1_800_000_000.0  # type: ignore[method-assign]
    hot.down = True
    with pytest.raises(Unavailable) as first:
        tiered.get("bundles/tr_a/a1/index.json")  # another trial's object stalls the tier
    assert "tr_a" in first.value.message
    hot.down, hot.hold = False, True
    reader = threading.Thread(target=lambda: tiered.get("bundles/tr_a/a1/index.json"))
    reader.start()
    assert hot.entered.wait(10)
    try:
        with pytest.raises(Unavailable) as err:
            tiered.size("bundles/tr_b/a1/index.json")
    finally:
        hot.release.set()
        reader.join(10)
    message, details = err.value.message, err.value.details
    assert "'bundles/tr_b/a1/index.json'" in message and "tr_a" not in message
    assert "skipped since a get stalled at 08:00:00 UTC" in message
    assert details["key"] == "bundles/tr_b/a1/index.json" and details["store"] == "hot"
    assert "tr_a" in details["cause"] and details["skipped_since"].startswith("2027-01-15T08:00:00")
    assert "retry" in details["fix"] and "nacra store tiers" in details["fix"]


def test_a_backend_error_says_to_retry_and_check_the_tiers(tmp_path: Path) -> None:
    """R3-ST-11 leftover (C24): a timeout or backend error of a configured tier is not a missing
    component: its fix says to retry and check `nacra store tiers`."""
    import concurrent.futures

    store = OpenDalBlobStore("local", "fs", {"root": str(tmp_path / "blobs")}, role="hot")
    with pytest.raises(Unavailable) as err, store._errors("get", "k"):
        raise concurrent.futures.TimeoutError
    fix = err.value.details["fix"]
    assert "nacra store tiers" in fix and "configure" not in fix and "timed out" in err.value.message


def test_tiers_reports_a_tier_whose_last_write_failed(
    fs_store: OpenDalBlobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-ST-6: with its temporary directory read-only every write to an fs tier failed while
    `nacra store tiers` said OK (its probe only stats a key, which works) and a read made /healthz
    look healthy again. A tier whose last write failed is not ok, with that write's error and fix,
    until a write works again."""
    tiered = TieredBlobStore(fs_store)
    fs_store.put("cas/ab/cd", b"ok")
    real_fsync = os.fsync

    def refused(fd: int) -> None:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "fsync", refused)
    with pytest.raises(Unavailable):
        fs_store.put("cas/ab/ef", b"x")
    monkeypatch.setattr(os, "fsync", real_fsync)
    assert fs_store.get("cas/ab/cd") == b"ok" and fs_store.exists("cas/ab/cd")  # reads still work
    health = tiered.health()
    assert not health["ok"] and health["write_failed"] and "put 'cas/ab/ef' failed" in health["error"]
    assert str(tmp_path / "store") in health["fix"] and health["since"] is not None
    (status,) = tiered.tiers(probe=True)
    assert not status["ok"] and "its last write failed" in status["error"]
    assert "put 'cas/ab/ef' failed" in status["error"] and "writable" in status["error"]
    fs_store.put("cas/ab/ef", b"x")  # writes work again
    assert tiered.health()["ok"] and not tiered.health()["write_failed"]
    assert tiered.tiers(probe=True)[0]["ok"]
