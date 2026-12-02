from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from nacra.core.interfaces import HostProbe
from nacra.core.models import DiskKind
from nacra.worker.facts import LocalHostProbe, host_name, normalize_arch


def _no_runtimes(_: str) -> None:
    return None


def test_probe_this_host(tmp_path):
    probe = LocalHostProbe("probe-host", which=_no_runtimes, fsync_rounds=4, write_bytes=1 << 16)
    assert isinstance(probe, HostProbe)
    facts = probe.probe(tmp_path / "work", samples=2, labels={"profile": "dev"})
    assert facts.host == "probe-host"
    assert facts.os in ("linux", "darwin")
    assert facts.arch == normalize_arch(platform.machine())
    assert facts.cpu_count >= 1 and facts.mem_bytes > 0
    assert facts.work_disk.path == str((tmp_path / "work").resolve())
    assert facts.work_disk.fsync_p99_ms is not None and facts.work_disk.fsync_p99_ms >= 0
    assert facts.work_disk.seq_write_mb_s is not None and facts.work_disk.seq_write_mb_s > 0
    assert facts.work_disk.free_bytes and facts.work_disk.total_bytes
    assert facts.container_runtimes == [] and facts.emulated is False
    assert facts.probe_samples == 2 and facts.labels == {"profile": "dev"}
    assert not list((tmp_path / "work").iterdir())  # the probe file is gone
    assert facts.digest() == facts.model_copy().digest()


def _fake_root(tmp_path: Path, work: Path, *, rotational: str, fstype: str = "ext4") -> Path:
    """A fake /proc + /sys tree describing the device that really holds ``work``."""
    root = tmp_path / "root"
    st = os.stat(work)
    major, minor = os.major(st.st_dev), os.minor(st.st_dev)
    (root / "proc" / "self").mkdir(parents=True)
    (root / "proc" / "self" / "mountinfo").write_text(
        f"1 0 {major}:{minor} / / rw - ext4 /dev/sdz rw\n"
        f"2 1 {major}:{minor} / {work.resolve()} rw - {fstype} /dev/sdz1 rw\n"
    )
    disk = root / "sys" / "devices" / "virtual" / "block" / "sdz"
    (disk / "queue").mkdir(parents=True)
    (disk / "queue" / "rotational").write_text(rotational + "\n")
    (disk / "sdz1").mkdir()
    (root / "sys" / "dev" / "block").mkdir(parents=True)
    (root / "sys" / "dev" / "block" / f"{major}:{minor}").symlink_to(disk / "sdz1")
    (root / "sys" / "class" / "block").mkdir(parents=True)
    (root / "sys" / "class" / "block" / "sdz1").symlink_to(disk / "sdz1")
    (root / "sys" / "fs" / "cgroup").mkdir(parents=True)
    (root / "sys" / "fs" / "cgroup" / "cgroup.controllers").write_text("cpu memory\n")
    (root / "sys" / "fs" / "cgroup" / "cpu.max").write_text("150000 100000\n")
    return root


def test_rotational_partition_reports_hdd_and_cgroup_limits(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    root = _fake_root(tmp_path, work, rotational="1")
    facts = LocalHostProbe("h1", root=root, which=_no_runtimes, fsync_rounds=1, write_bytes=0).probe(
        work, samples=1
    )
    assert facts.work_disk.kind is DiskKind.HDD and facts.work_disk.rotational is True
    assert facts.cgroup_version == 2
    assert facts.cpu_count <= 2  # 1.5 CPUs of quota round up to 2
    assert facts.work_disk.seq_write_mb_s is None  # write test disabled


def test_ssd_and_network_filesystems(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    root = _fake_root(tmp_path, work, rotational="0")
    probe = LocalHostProbe("h1", root=root, which=_no_runtimes, fsync_rounds=1, write_bytes=0)
    assert probe.probe(work, samples=1).work_disk.kind is DiskKind.SSD
    nfs_root = tmp_path / "nfs"
    nfs_root.mkdir()
    (nfs_root / "proc" / "self").mkdir(parents=True)
    (nfs_root / "proc" / "self" / "mountinfo").write_text(
        f"2 1 0:52 / {work.resolve()} rw - nfs4 server:/export rw\n"
    )
    facts = LocalHostProbe("h1", root=nfs_root, which=_no_runtimes, fsync_rounds=1, write_bytes=0).probe(work)
    assert facts.work_disk.kind is DiskKind.NETWORK and facts.work_disk.rotational is None
    assert facts.cgroup_version is None


def test_unknown_disk_without_sysfs(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    facts = LocalHostProbe("h1", root=empty, which=_no_runtimes, fsync_rounds=1, write_bytes=0).probe(
        tmp_path
    )
    assert facts.work_disk.kind is DiskKind.UNKNOWN


def test_container_runtimes_that_answer(tmp_path):
    calls = []

    def which(name):
        return f"/usr/bin/{name}" if name in ("docker", "podman") else None

    def runner(argv, **_):
        calls.append(argv)
        if argv[0].endswith("docker"):
            return subprocess.CompletedProcess(argv, 0, stdout="aarch64\n", stderr="")
        return subprocess.CompletedProcess(argv, 125, stdout="", stderr="cannot connect")

    probe = LocalHostProbe("h1", which=which, runner=runner, fsync_rounds=1, write_bytes=0)
    facts = probe.probe(tmp_path)
    assert facts.container_runtimes == ["docker"]  # podman is installed but not answering
    assert facts.container_arch == "aarch64"
    assert facts.emulated is (normalize_arch(platform.machine()) != "aarch64")
    assert ["/usr/bin/docker", "info", "--format", "{{.Architecture}}"] in calls
    unverified = LocalHostProbe(
        "h1", which=which, runner=runner, verify_runtimes=False, fsync_rounds=1, write_bytes=0
    )
    assert unverified.probe(tmp_path).container_runtimes == ["docker", "podman"]


def test_names_and_arches():
    assert host_name("my host.example") == "my-host.example"
    assert host_name("-weird-") == "weird"
    assert host_name("_x")[0].isalnum()
    assert normalize_arch("AMD64") == "x86_64" and normalize_arch("arm64") == "aarch64"
    assert normalize_arch("riscv64") == "riscv64"
