"""Host facts probe (:class:`LocalHostProbe`, implements ``HostProbe``).

Measures what user placement policies read as ``host.facts``: OS, architecture, kernel, usable CPU
count (affinity and cgroup quota), CPU model, memory, the work disk (rotational flag, network
filesystem, fsync p99 latency, sequential write rate, free and total bytes), container runtimes
that answer, the runtimes' native architecture, emulation, and the cgroup version. Nothing here
decides anything: the facts are reported and the user's policies decide.

Disk kind: a network filesystem (NFS, SMB, 9p, sshfs, ...) is ``network``; otherwise the block
device's ``queue/rotational`` flag (Linux sysfs; partitions and device-mapper resolve to their
device) or ``SolidState`` from ``diskutil`` (macOS) gives ``hdd`` or ``ssd``; anything else is
``unknown``. Timings are repeated ``samples`` times and the median of the per-sample values is
reported, so one noisy sample does not flip a fact.
"""

from __future__ import annotations

import contextlib
import math
import os
import platform
import plistlib
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from nacra import __version__
from nacra.core.clock import Clock, SystemClock
from nacra.core.models import DiskFacts, DiskKind, HostFacts

__all__ = ["NETWORK_FS_TYPES", "LocalHostProbe", "host_name", "normalize_arch"]

NETWORK_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "smbfs",
        "9p",
        "v9fs",
        "fuse.sshfs",
        "sshfs",
        "ceph",
        "fuse.ceph",
        "glusterfs",
        "fuse.glusterfs",
        "lustre",
        "gpfs",
        "beegfs",
        "afs",
        "davfs",
        "fuse.rclone",
        "fuse.s3fs",
        "drvfs",
    }
)
_ARCH_ALIASES = {
    "amd64": "x86_64",
    "x64": "x86_64",
    "x86-64": "x86_64",
    "arm64": "aarch64",
    "armv8": "aarch64",
}
_NAME_BAD = re.compile(r"[^A-Za-z0-9._-]+")

Runner = Callable[..., subprocess.CompletedProcess[str]]
Which = Callable[[str], str | None]


def normalize_arch(arch: str) -> str:
    """``amd64``/``x64`` -> ``x86_64``, ``arm64`` -> ``aarch64``; others lowercased."""
    a = arch.strip().lower()
    return _ARCH_ALIASES.get(a, a)


def host_name(name: str | None = None) -> str:
    """A valid Nacra name for this host (``name`` or the hostname, with bad characters replaced)."""
    raw = name or socket.gethostname() or "host"
    cleaned = _NAME_BAD.sub("-", raw).strip("-.") or "host"
    if not cleaned[0].isalnum():
        cleaned = "h" + cleaned
    return cleaned[:128]


def _median(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _p99(values: Sequence[float]) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(0.99 * len(ordered)) - 1)
    return ordered[idx]


class LocalHostProbe:
    """Implements :class:`~nacra.core.interfaces.HostProbe` for Linux, macOS and WSL2 hosts."""

    def __init__(
        self,
        name: str | None = None,
        *,
        root: Path = Path("/"),
        runtimes: Sequence[str] = ("docker", "podman"),
        verify_runtimes: bool = True,
        which: Which = shutil.which,
        runner: Runner = subprocess.run,
        clock: Clock | None = None,
        fsync_rounds: int = 16,
        write_bytes: int = 8 << 20,
        command_timeout_s: float = 10.0,
    ) -> None:
        self.name = host_name(name)
        self.root = root
        self.runtimes = tuple(runtimes)
        self.verify_runtimes = verify_runtimes
        self._which = which
        self._run = runner
        self._clock = clock or SystemClock()
        self.fsync_rounds = fsync_rounds
        self.write_bytes = write_bytes
        self.command_timeout_s = command_timeout_s

    # ------------------------------------------------------------------------------- helpers
    def _path(self, absolute: str) -> Path:
        return self.root / absolute.lstrip("/")

    def _read(self, absolute: str) -> str | None:
        try:
            return self._path(absolute).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def _cmd(self, argv: list[str]) -> str | None:
        try:
            res = self._run(argv, capture_output=True, text=True, timeout=self.command_timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return res.stdout if res.returncode == 0 else None

    # ---------------------------------------------------------------------------------- probe
    def probe(
        self, work_dir: Path, *, samples: int = 3, labels: Mapping[str, str] | None = None
    ) -> HostFacts:
        samples = max(1, samples)
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        os_name = sys.platform if sys.platform in ("linux", "darwin") else platform.system().lower()
        if os_name.startswith("win"):
            os_name = "windows"
        arch = normalize_arch(platform.machine() or "unknown")
        runtimes, container_arch = self._container_runtimes()
        return HostFacts(
            host=self.name,
            os=os_name,
            arch=arch,
            kernel=platform.release() or None,
            cpu_count=self._cpu_count(),
            cpu_model=self._cpu_model(),
            mem_bytes=self._mem_bytes(),
            work_disk=self._disk(work_dir, samples),
            container_runtimes=runtimes,
            container_arch=container_arch,
            emulated=self._emulated(arch, container_arch),
            cgroup_version=self._cgroup_version(),
            nacra_version=__version__,
            probe_samples=samples,
            probed_at=self._clock.now(),
            labels=dict(labels or {}),
        )

    # ------------------------------------------------------------------------------------ cpu
    def _cpu_count(self) -> int:
        count: int | None = None
        if hasattr(os, "process_cpu_count"):
            count = os.process_cpu_count()
        if count is None and hasattr(os, "sched_getaffinity"):
            with contextlib.suppress(OSError):
                count = len(os.sched_getaffinity(0))
        count = count or os.cpu_count() or 1
        quota = self._cgroup_cpu_limit()
        if quota is not None:
            count = min(count, quota)
        return max(1, count)

    def _cgroup_cpu_limit(self) -> int | None:
        """CPUs allowed by a cgroup v2 ``cpu.max`` quota (``None`` when unlimited or absent)."""
        text = self._read("/sys/fs/cgroup/cpu.max")
        if not text:
            return None
        parts = text.split()
        if len(parts) != 2 or parts[0] == "max":
            return None
        try:
            quota, period = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        if quota <= 0 or period <= 0:
            return None
        return max(1, math.ceil(quota / period))

    def _cpu_model(self) -> str | None:
        info = self._read("/proc/cpuinfo")
        if info:
            for line in info.splitlines():
                key, _, value = line.partition(":")
                if key.strip() in ("model name", "Model", "Hardware", "cpu model") and value.strip():
                    return value.strip()[:200]
        if sys.platform == "darwin":
            out = self._cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
            if out and out.strip():
                return out.strip()[:200]
        proc = platform.processor()
        return proc[:200] if proc else None

    # --------------------------------------------------------------------------------- memory
    def _mem_bytes(self) -> int:
        info = self._read("/proc/meminfo")
        if info:
            m = re.search(r"^MemTotal:\s+(\d+)\s*kB", info, re.MULTILINE)
            if m:
                return int(m.group(1)) * 1024
        if sys.platform == "darwin":
            out = self._cmd(["sysctl", "-n", "hw.memsize"])
            if out and out.strip().isdigit():
                return int(out.strip())
        with contextlib.suppress(ValueError, OSError, AttributeError):
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        return 0

    # --------------------------------------------------------------------------------- cgroup
    def _cgroup_version(self) -> int | None:
        if self._path("/sys/fs/cgroup/cgroup.controllers").exists():
            return 2
        if self._path("/sys/fs/cgroup/memory").is_dir() or self._path("/sys/fs/cgroup/cpu").is_dir():
            return 1
        return None

    # ----------------------------------------------------------------------------- containers
    def _container_runtimes(self) -> tuple[list[str], str | None]:
        found: list[str] = []
        archs: list[str] = []
        for rt in self.runtimes:
            exe = self._which(rt)
            if not exe:
                continue
            if not self.verify_runtimes:
                found.append(rt)
                continue
            fmt = "{{.Host.Arch}}" if rt == "podman" else "{{.Architecture}}"
            out = self._cmd([exe, "info", "--format", fmt])
            if out is None:
                continue  # installed but not answering (daemon down, no permission)
            found.append(rt)
            if out.strip():
                archs.append(normalize_arch(out.strip()))
        return found, (archs[0] if archs else None)

    def _emulated(self, arch: str, container_arch: str | None) -> bool:
        if sys.platform == "darwin":
            out = self._cmd(["sysctl", "-n", "sysctl.proc_translated"])
            if out and out.strip() == "1":
                return True  # this process runs under Rosetta
        return container_arch is not None and container_arch != arch

    # ----------------------------------------------------------------------------------- disk
    def _mount_for(self, path: Path) -> tuple[str, str, str] | None:
        """(mount point, fs type, source) of the mount holding ``path`` (Linux mountinfo)."""
        info = self._read("/proc/self/mountinfo")
        if not info:
            return None
        target = str(path.resolve())
        best: tuple[str, str, str] | None = None
        for line in info.splitlines():
            left, sep, right = line.partition(" - ")
            if not sep:
                continue
            fields, rfields = left.split(), right.split()
            if len(fields) < 5 or len(rfields) < 2:
                continue
            mount_point = fields[4].replace("\\040", " ")
            inside = target == mount_point or target.startswith(mount_point.rstrip("/") + "/")
            if inside and (best is None or len(mount_point) >= len(best[0])):
                best = (mount_point, rfields[0], rfields[1])
        return best

    def _sys_block_dir(self, path: Path, source: str | None) -> Path | None:
        """The sysfs directory of the block device behind ``path`` (whole disk preferred)."""
        st = os.stat(path)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        candidates: list[Path] = []
        if major != 0:
            candidates.append(self._path(f"/sys/dev/block/{major}:{minor}"))
        if source and source.startswith("/dev/"):
            name = Path(os.path.realpath(source)).name if self.root == Path("/") else Path(source).name
            candidates.append(self._path(f"/sys/class/block/{name}"))
        for cand in candidates:
            if not cand.exists():
                continue
            real = Path(os.path.realpath(cand))
            for d in (real, real.parent):
                if (d / "queue" / "rotational").exists():
                    return d
        return None

    def _rotational_linux(self, work_dir: Path) -> tuple[DiskKind, bool | None]:
        mount = self._mount_for(work_dir)
        fstype = mount[1] if mount else None
        if fstype and fstype.lower() in NETWORK_FS_TYPES:
            return DiskKind.NETWORK, None
        try:
            block = self._sys_block_dir(work_dir, mount[2] if mount else None)
        except OSError:
            block = None
        if block is None:
            return DiskKind.UNKNOWN, None
        flag = (block / "queue" / "rotational").read_text().strip()
        if flag == "1":
            return DiskKind.HDD, True
        if flag == "0":
            return DiskKind.SSD, False
        return DiskKind.UNKNOWN, None

    def _rotational_darwin(self, work_dir: Path) -> tuple[DiskKind, bool | None]:
        out = self._cmd(["diskutil", "info", "-plist", str(work_dir)])
        if not out:
            return DiskKind.UNKNOWN, None
        try:
            info = plistlib.loads(out.encode("utf-8"))
        except (plistlib.InvalidFileException, ValueError):
            return DiskKind.UNKNOWN, None
        solid = info.get("SolidState")
        if solid is True:
            return DiskKind.SSD, False
        if solid is False:
            return DiskKind.HDD, True
        return DiskKind.UNKNOWN, None

    def _timings(self, work_dir: Path, samples: int) -> tuple[float | None, float | None]:
        fsync_p99: list[float] = []
        write_rates: list[float] = []
        probe = work_dir / f".nacra-probe-{os.getpid()}"
        block = os.urandom(4096)
        try:
            for _ in range(samples):
                latencies = []
                with open(probe, "wb", buffering=0) as fh:
                    for _ in range(max(1, self.fsync_rounds)):
                        fh.write(block)
                        t0 = time.perf_counter()
                        os.fsync(fh.fileno())
                        latencies.append((time.perf_counter() - t0) * 1000)
                fsync_p99.append(_p99(latencies))
                if self.write_bytes > 0:
                    chunk = os.urandom(min(1 << 20, self.write_bytes))
                    t0 = time.perf_counter()
                    with open(probe, "wb", buffering=0) as fh:
                        written = 0
                        while written < self.write_bytes:
                            fh.write(chunk)
                            written += len(chunk)
                        os.fsync(fh.fileno())
                    elapsed = time.perf_counter() - t0
                    if elapsed > 0:
                        write_rates.append(written / elapsed / 1e6)
        except OSError:
            return (_median(fsync_p99), _median(write_rates))
        finally:
            with contextlib.suppress(OSError):
                probe.unlink()
        return _median(fsync_p99), _median(write_rates)

    def _disk(self, work_dir: Path, samples: int) -> DiskFacts:
        if sys.platform == "darwin":
            kind, rotational = self._rotational_darwin(work_dir)
        else:
            kind, rotational = self._rotational_linux(work_dir)
        fsync_p99, write_rate = self._timings(work_dir, samples)
        free = total = None
        with contextlib.suppress(OSError):
            usage = shutil.disk_usage(work_dir)
            free, total = usage.free, usage.total
        return DiskFacts(
            path=str(work_dir.resolve()),
            kind=kind,
            rotational=rotational,
            fsync_p99_ms=fsync_p99,
            seq_write_mb_s=write_rate,
            free_bytes=free,
            total_bytes=total,
        )
