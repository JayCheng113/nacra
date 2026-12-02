"""Loopback ports and slot indexes for adapters (approved integration item I1)."""

from __future__ import annotations

import socket
import time
from pathlib import Path

import pytest

from nacra.core.adapter_rpc import AdapterDescription, PrepareParams
from nacra.core.config import WorkerConfig
from nacra.core.errors import InvalidRequest
from nacra.worker.ports import LoopbackPorts, default_lock_dir


def free_range(n: int) -> range:
    """``n`` consecutive ports on 127.0.0.1 that nothing listens on now (best effort)."""
    for start in range(42000, 60000, 97):
        candidates = range(start, start + n)
        if all(LoopbackPorts([p]).acquire(1) for p in candidates):
            return candidates
    pytest.skip("no free loopback port range")


def test_the_pool_hands_out_distinct_free_ports_and_takes_them_back() -> None:
    pool = LoopbackPorts(free_range(6))
    first = pool.acquire(2)
    second = pool.acquire(3)
    assert first is not None and second is not None and not set(first) & set(second)
    assert pool.acquire(2) is None  # one left
    pool.release(first)
    third = pool.acquire(2)
    assert third is not None and len(third) == 2 and not set(third) & set(second)


def test_a_port_something_else_listens_on_is_skipped() -> None:
    ports = free_range(3)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", ports[0]))
        busy.listen()
        got = LoopbackPorts(ports).acquire(2)
    assert got is not None and ports[0] not in got


def test_loopback_ports_config_is_a_checked_range() -> None:
    assert WorkerConfig(loopback_ports="7800-7802").loopback_port_range() == range(7800, 7803)
    assert WorkerConfig().loopback_port_range() is None
    for bad in ("80-90", "9000-8000", "x-y", "7000-70000"):
        with pytest.raises(ValueError):
            WorkerConfig(loopback_ports=bad)


def test_slot_and_ports_are_left_out_unless_the_adapter_asked() -> None:
    """A strict adapter built on an older library refuses unknown keys: an adapter that asks for no
    ports gets PrepareParams without them, and its describe answer stays as before."""
    assert "ports" not in AdapterDescription(name="x", version="1").model_dump()
    fields = PrepareParams.model_fields
    assert fields["slot"].default is None and fields["ports"].default_factory is list


def _settled(lock_dir: Path, ports) -> None:  # type: ignore[no-untyped-def]
    """Lock files left by an earlier run (old, so past the fresh-file grace): a pool no longer
    dates back the files it creates (round 11 review)."""
    import os

    for port in ports:
        path = lock_dir / f"port-{port}.lock"
        path.touch(mode=0o600)
        os.utime(path, times=(0, 0))


def test_two_pools_sharing_a_lock_dir_never_hand_out_one_port(tmp_path) -> None:
    """Round 8 review: two worker processes on one host with overlapping ranges each checked only
    their own holds and a bind probe, which passes for both until an adapter binds the port, so two
    live trials could get one port. A pool with a lock dir claims each port it hands out with an
    flock there (held across processes) until it is released."""
    ports = range(7800, 7803)
    always = lambda _port: True  # noqa: E731 - nothing listens: only the claims decide
    _settled(tmp_path, ports)
    first = LoopbackPorts(ports, is_free=always, lock_dir=tmp_path)
    second = LoopbackPorts(ports, is_free=always, lock_dir=tmp_path)
    a = first.acquire(2)
    b = second.acquire(1)
    assert a is not None and b is not None and not set(a) & set(b)
    assert second.acquire(1) is None  # the third port is second's, the other two first's
    first.release(a)
    c = second.acquire(2)
    assert c is not None and set(c) == set(a)


def test_a_failed_acquire_drops_the_claims_it_took(tmp_path) -> None:
    ports = range(7900, 7903)
    always = lambda _port: True  # noqa: E731
    _settled(tmp_path, ports)
    first = LoopbackPorts(ports, is_free=always, lock_dir=tmp_path)
    second = LoopbackPorts(ports, is_free=always, lock_dir=tmp_path)
    held = first.acquire(1)
    assert held is not None
    assert second.acquire(3) is None  # only two are free of claims
    assert first.acquire(2) is not None  # second kept none of the two it tried


def test_the_default_lock_dir_is_private(tmp_path, monkeypatch) -> None:
    import os
    import stat

    from nacra.worker import ports as ports_mod
    from nacra.worker.ports import default_lock_dir

    monkeypatch.setattr(ports_mod, "LOCK_DIR_BASE", tmp_path)
    path = default_lock_dir()
    assert path is not None and path.parent == tmp_path
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    os.chmod(path, 0o777)
    with pytest.raises(InvalidRequest, match="not a private directory"):  # others could write there
        default_lock_dir()


def test_the_default_lock_dir_does_not_follow_tmpdir(tmp_path, monkeypatch) -> None:
    """Round 9 (C04): the lock dir was under tempfile.gettempdir(), so two workers of one user
    started with different TMPDIR values claimed ports in different dirs and handed one port to two
    live trials. The default is now the OS /tmp, whatever TMPDIR says."""
    import os
    import tempfile

    from nacra.worker import ports as ports_mod
    from nacra.worker.ports import default_lock_dir

    base = tmp_path / "os-tmp"
    base.mkdir()
    monkeypatch.setattr(ports_mod, "LOCK_DIR_BASE", base)
    dirs = []
    for sub in ("tmp1", "tmp2"):
        (tmp_path / sub).mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / sub))
        monkeypatch.setenv("TMPDIR", str(tmp_path / sub))
        dirs.append(default_lock_dir())
    assert dirs[0] is not None and dirs[0] == dirs[1] == base / f"nacra-loopback-ports-{os.getuid()}"


def test_the_real_default_lock_dir_is_under_the_os_tmp() -> None:
    from nacra.worker import ports as ports_mod

    assert str(ports_mod.LOCK_DIR_BASE) == "/tmp"


def test_worker_loopback_lock_dir_overrides_the_default(tmp_path) -> None:
    import stat

    from nacra.worker.ports import default_lock_dir

    cfg = WorkerConfig(loopback_ports="7800-7802", loopback_lock_dir=tmp_path / "locks")
    path = default_lock_dir(cfg.loopback_lock_dir)
    assert path == tmp_path / "locks"
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert WorkerConfig().loopback_lock_dir is None


def test_the_worker_claims_ports_in_its_configured_lock_dir(tmp_path) -> None:
    from nacra.core.config import NacraConfig
    from nacra.worker.loop import Worker

    cfg = NacraConfig.model_validate(
        {
            "home": str(tmp_path / "home"),
            "worker": {
                "loopback_ports": "7800-7802",
                "loopback_lock_dir": str(tmp_path / "locks"),
                "work_dir": str(tmp_path / "work"),
            },
        }
    )
    worker = Worker.from_config(cfg, api=None, scrubber=None, bundler=None)  # type: ignore[arg-type]
    assert worker.ports is not None and worker.ports.lock_dir == tmp_path / "locks"
    assert worker.ports.span == "7800-7802"


def test_the_census_separates_own_holds_other_workers_and_other_programs(tmp_path) -> None:
    """Round 9 (C22): a port flocked by another pool is claimed elsewhere, a listening port in use."""
    ports = free_range(4)
    _settled(tmp_path, ports)
    mine = LoopbackPorts(ports, lock_dir=tmp_path)
    theirs = LoopbackPorts(ports, lock_dir=tmp_path)
    held = mine.acquire(1)
    claimed = theirs.acquire(1)
    assert held is not None and claimed is not None
    rest = [p for p in ports if p not in held + claimed]
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", rest[0]))
        busy.listen()
        census = mine.census()
        assert mine.acquire(2) is None and theirs.held() == set(claimed)  # the census took no claim
    assert (census.free, census.held_here, census.claimed_elsewhere, census.in_use) == (1, 1, 1, 1)
    theirs.release(claimed)
    assert mine.census().claimed_elsewhere == 0


def test_an_unusable_lock_dir_stops_the_worker_instead_of_failing_open(tmp_path, monkeypatch) -> None:
    """Round 9 review (C04): a lock dir another local user created first, or one that could not be
    created, only logged a warning, and the worker fell back to the bind check alone, so two worker
    processes with overlapping ranges could hand one port to two live trials. Such a worker now
    does not start (InvalidRequest naming worker.loopback_lock_dir and the fix)."""
    import os

    from nacra.core.config import NacraConfig
    from nacra.worker import ports as ports_mod
    from nacra.worker.loop import Worker
    from nacra.worker.ports import default_lock_dir

    squatted = tmp_path / "squatted"
    squatted.mkdir(mode=0o755)
    os.chmod(squatted, 0o755)  # readable by others, as a directory another user made would be
    with pytest.raises(InvalidRequest) as caught:
        default_lock_dir(squatted)
    assert caught.value.details["field"] == "worker.loopback_lock_dir"
    (tmp_path / "file").write_text("")
    with pytest.raises(InvalidRequest, match="cannot create"):
        default_lock_dir(tmp_path / "file" / "locks")
    target = tmp_path / "real"
    target.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(target)
    with pytest.raises(InvalidRequest, match="not a private directory"):
        default_lock_dir(tmp_path / "link")
    monkeypatch.setattr(ports_mod, "LOCK_DIR_BASE", tmp_path / "base")
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / f"nacra-loopback-ports-{os.getuid()}").mkdir(mode=0o777)
    os.chmod(tmp_path / "base" / f"nacra-loopback-ports-{os.getuid()}", 0o777)
    cfg = NacraConfig.model_validate(
        {
            "home": str(tmp_path / "home"),
            "worker": {"loopback_ports": "7800-7802", "work_dir": str(tmp_path / "work")},
        }
    )
    with pytest.raises(InvalidRequest, match="not a private directory"):
        Worker.from_config(cfg, api=None, scrubber=None, bundler=None)  # type: ignore[arg-type]
    cfg = NacraConfig.model_validate(
        {"home": str(tmp_path / "home"), "worker": {"work_dir": str(tmp_path / "work")}}
    )
    assert Worker.from_config(cfg, api=None, scrubber=None, bundler=None).ports is None  # type: ignore[arg-type]


def test_a_relative_lock_dir_is_refused(tmp_path) -> None:
    """Round 9 review (C04): a relative worker.loopback_lock_dir was used as given, so workers started
    from different directories claimed ports in different dirs."""
    from pydantic import ValidationError

    from nacra.worker.ports import default_lock_dir

    with pytest.raises(ValidationError, match="absolute"):
        WorkerConfig(loopback_ports="7800-7802", loopback_lock_dir="locks")
    assert WorkerConfig(loopback_lock_dir="~/locks").loopback_lock_dir.is_absolute()  # type: ignore[union-attr]
    with pytest.raises(InvalidRequest, match="not an absolute path"):
        default_lock_dir(Path("locks"))


def test_a_removed_lock_dir_is_created_again(tmp_path, caplog) -> None:
    """Round 10 review: a tmp cleaner removing the lock dir under a running worker made every port's
    lock file fail to open (ENOENT), so every trial asking for ports was released host-local until
    the worker restarted. The dir is now created again, owner-only."""
    import shutil
    import stat
    import time

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    _settled(lock_dir, range(47000, 47003))
    pool = LoopbackPorts(range(47000, 47003), is_free=lambda _: True, lock_dir=lock_dir, fresh_grace_s=0.3)
    first = pool.acquire(2)
    assert first is not None
    pool.release(first)
    shutil.rmtree(lock_dir)
    with caplog.at_level("WARNING", logger="nacra.worker.ports"):
        assert pool.acquire(2) is None  # round 11 (C02): new lock files wait out the grace first
        census = pool.census()
        assert (census.lock_settling, census.free, census.soon_free) == (3, 0, 3)
        time.sleep(0.35)
        again = pool.acquire(2)
    assert again is not None and len(again) == 2
    assert stat.S_IMODE(lock_dir.stat().st_mode) == 0o700
    assert "created it again" in caplog.text and "cannot be opened" not in caplog.text
    assert pool.census().lock_unusable == 0


def test_running_out_of_descriptors_is_a_transient_shortage(tmp_path, monkeypatch, caplog) -> None:
    """EMFILE opening a lock file skips the port this time, without the "remove or fix it" warning
    or counting it as a lock file that cannot be used; the next acquire works."""
    import errno
    import os

    from nacra.worker import ports as ports_mod

    _settled(tmp_path, range(47010, 47012))
    pool = LoopbackPorts(range(47010, 47012), is_free=lambda _: True, lock_dir=tmp_path)
    real_open = os.open

    def no_fds(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(ports_mod.os, "open", no_fds)
    with caplog.at_level("WARNING", logger="nacra.worker.ports"):
        assert pool.acquire(1) is None
        census = pool.census()
    # round 11 (C10): the census counted such a port free, so the detail of a shortage was wrong
    assert (census.lock_unusable, census.lock_open_failed, census.free) == (0, 2, 0)
    assert "lock file not openable now 2" in census.describe()
    assert "cannot open the lock file" in caplog.text and "remove or fix" not in caplog.text
    monkeypatch.setattr(ports_mod.os, "open", real_open)
    assert pool.acquire(1) is not None


def test_a_symlinked_lock_file_is_still_unusable(tmp_path) -> None:
    target = tmp_path / "elsewhere"
    target.write_text("")
    (tmp_path / "port-47020.lock").symlink_to(target)
    pool = LoopbackPorts([47020], is_free=lambda _: True, lock_dir=tmp_path)
    assert pool.acquire(1) is None
    assert pool.census().lock_unusable == 1


# ------------------------------------------------------------------ round 11: C02 and C10


def _pools(lock_dir: Path, ports: list[int], **kw: float) -> tuple[LoopbackPorts, LoopbackPorts]:
    always = lambda _port: True  # noqa: E731 - nothing listens: only the claims decide
    kw = {"revalidate_s": 60.0, "fresh_grace_s": 0.3, **kw}  # revalidated by hand unless asked
    _settled(lock_dir, ports)
    return (
        LoopbackPorts(ports, is_free=always, lock_dir=lock_dir, **kw),
        LoopbackPorts(ports, is_free=always, lock_dir=lock_dir, **kw),
    )


def _inode(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_dev, st.st_ino


def _fd_inode(pool: LoopbackPorts, port: int) -> tuple[int, int]:
    import os

    st = os.fstat(pool._claims[port])
    return st.st_dev, st.st_ino


@pytest.mark.parametrize("removed", ["lock dir", "lock file"])
def test_a_removed_lock_of_a_held_port_does_not_let_another_worker_claim_it(
    tmp_path, caplog, removed
) -> None:
    """Round 11 (C02): worker A holds port P; a tmp cleaner removes the lock dir (or only P's lock
    file); worker B created the file again and its flock on the new inode succeeded while A's sat on
    the unlinked one, so two live attempts held P. B now leaves a just-created lock file alone for
    the grace, and A, re-checking its claims, claims the file at the path again."""
    import shutil
    import time

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47100
    a, b = _pools(lock_dir, [port])
    assert a.acquire(1) == [port]
    assert b.acquire(1) is None
    path = lock_dir / f"port-{port}.lock"
    if removed == "lock dir":
        shutil.rmtree(lock_dir)
    else:
        path.unlink()
    with caplog.at_level("WARNING", logger="nacra.worker.ports"):
        assert b.acquire(1) is None  # the new file is fresh: not handed out yet
        assert b.census().lock_settling == 1
        a.revalidate()
    assert _inode(path) == _fd_inode(a, port)  # A's claim is on the file at the path again
    assert caplog.text.count(f"of port {port}, which this worker holds, was removed") == 1
    time.sleep(0.35)
    assert b.acquire(1) is None  # past the grace: A's claim decides
    assert b.census().claimed_elsewhere == 1
    a.release([port])
    time.sleep(0.35)  # A's re-created file is fresh too
    assert b.acquire(1) == [port]
    b.release([port])


def test_a_holder_claims_its_removed_lock_file_again_by_itself(tmp_path) -> None:
    """Round 11 (C02): the re-check runs every revalidate_s while claims are held, not only on
    acquire or census, so a worker whose trials hold ports and asks for none still re-claims."""
    import time

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47110
    a, _ = _pools(lock_dir, [port], revalidate_s=0.05)
    assert a.acquire(1) == [port]
    path = lock_dir / f"port-{port}.lock"
    path.unlink()
    deadline = time.monotonic() + 5
    while not (path.exists() and _inode(path) == _fd_inode(a, port)):
        assert time.monotonic() < deadline, "the holder never claimed the file again"
        time.sleep(0.02)
    a.release([port])


def test_a_holder_that_cannot_claim_its_port_again_logs_an_error(tmp_path, caplog) -> None:
    """When another process got the re-created file first (no grace configured there), the holder
    says so once, as an ERROR naming the port, instead of keeping quiet on an unlinked inode."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47120
    a, b = _pools(lock_dir, [port])
    b._fresh_grace_s = 0.0  # a claimer without the grace, as before round 11
    assert a.acquire(1) == [port]
    (lock_dir / f"port-{port}.lock").unlink()
    assert b.acquire(1) == [port]
    with caplog.at_level("WARNING", logger="nacra.worker.ports"):
        a.revalidate()
        a.revalidate()
    assert caplog.text.count(f"cannot claim port {port} again") == 1
    assert "ERROR" in caplog.text
    b.release([port])
    a.revalidate()  # the file is free now: A claims it again
    assert _inode(lock_dir / f"port-{port}.lock") == _fd_inode(a, port)
    a.release([port])


def test_a_lock_file_replaced_between_open_and_flock_is_not_a_claim(tmp_path, monkeypatch) -> None:
    """Round 11 (C02): the claim counts only when the locked descriptor is the file at the path."""
    import os

    from nacra.worker import ports as ports_mod

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47130
    pool, _ = _pools(lock_dir, [port])
    path = lock_dir / f"port-{port}.lock"
    real_flock = ports_mod.fcntl.flock

    def replacing_flock(fd, op):  # type: ignore[no-untyped-def]
        path.unlink()
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        return real_flock(fd, op)

    monkeypatch.setattr(ports_mod.fcntl, "flock", replacing_flock)
    assert pool.acquire(1) is None
    monkeypatch.setattr(ports_mod.fcntl, "flock", real_flock)


def test_a_new_pool_creates_its_missing_lock_files_and_waits_out_their_grace(tmp_path) -> None:
    """The files a starting pool creates start their grace then; they are not dated back (round 11
    review), so a first claim waits it out like any other new lock file."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    pool = LoopbackPorts([47140, 47141], is_free=lambda _: True, lock_dir=lock_dir, fresh_grace_s=0.3)
    assert sorted(p.name for p in lock_dir.iterdir()) == ["port-47140.lock", "port-47141.lock"]
    assert (lock_dir / "port-47140.lock").stat().st_mtime > time.time() - 60
    assert pool.acquire(2) is None and pool.census().lock_settling == 2
    time.sleep(0.4)
    assert pool.acquire(2) == [47140, 47141]


@pytest.mark.parametrize("removed", ["file", "dir"])
def test_a_pool_started_after_a_held_lock_file_was_removed_does_not_get_that_port(tmp_path, removed) -> None:
    """Round 11 review: a tmp cleaner removes the lock file (or the whole lock dir) of a port worker A
    holds, and worker B starts before A re-checks its claims. B's constructor re-creates the file;
    dated back, it skipped the grace and B got the port A still uses. Now B waits, A claims the new
    file again first, and B never gets the port."""
    import shutil

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47160
    always = lambda _port: True  # noqa: E731
    _settled(lock_dir, [port])
    holder = LoopbackPorts([port], is_free=always, lock_dir=lock_dir, revalidate_s=60.0, fresh_grace_s=0.5)
    assert holder.acquire(1) == [port]
    if removed == "file":
        (lock_dir / f"port-{port}.lock").unlink()
    else:
        shutil.rmtree(lock_dir)
    newcomer = LoopbackPorts(
        [port], is_free=always, lock_dir=default_lock_dir(lock_dir), revalidate_s=60.0, fresh_grace_s=0.5
    )
    assert newcomer.acquire(1) is None  # the re-created file waits out its grace
    holder.revalidate()  # the holder's next check, within its grace
    assert holder.held() == {port} and _fd_inode(holder, port) == _inode(lock_dir / f"port-{port}.lock")
    time.sleep(0.6)
    assert newcomer.acquire(1) is None  # past the grace: the holder's flock keeps it
    assert newcomer.census().claimed_elsewhere == 1


def test_a_lock_path_that_is_a_directory_is_unusable(tmp_path, caplog) -> None:
    """Round 11 (C10): EISDIR was a transient shortage, so the port was skipped forever without the
    "remove or fix it" warning and the census counted it free."""
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    port = 47150
    (lock_dir / f"port-{port}.lock").mkdir()
    pool, _ = _pools(lock_dir, [port])
    with caplog.at_level("WARNING", logger="nacra.worker.ports"):
        assert pool.acquire(1) is None
        assert pool.acquire(1) is None
    assert caplog.text.count(f"not handing out port {port}") == 1 and "remove or fix" in caplog.text
    census = pool.census()
    assert (census.lock_unusable, census.free) == (1, 0)
