"""nacrad's memory: giving freed memory back to the system, an opt-in arena cap, and opt-in heap
diagnostics.

nacrad serves requests on many threads (up to 256 at once), and glibc's allocator gives each
thread that allocates its own arena (up to eight per CPU). Memory that requests, SQLite and DuckDB
free stays in those arenas for reuse, so a long-running nacrad's resident memory grows with how many
requests ran at once. Under a steady load it kept growing linearly: a soak localised the growth to
resident memory in glibc's per-thread arenas (fragmentation: free chunks pinned between live ones,
from the churn of large transient buffers such as trial pages, event pages and plans), while the
Python heap, the garbage collector's objects and SQLite's allocator stayed flat.
:func:`malloc_trim` asks glibc to return the free pages of every arena; the daemon's sweeper calls it
every :data:`TRIM_EVERY_S`, which gives little of that back. Capping the arenas
(``MALLOC_ARENA_MAX=2`` in nacrad's environment, or :func:`set_arena_max`, which the daemon calls at
start when ``server.malloc_arena_max`` is set) cut the slope to a third in round 7's soak (9.2 to 3.0
MB a minute), at 14 more points of CPU, without stopping it. nacrad changes no allocator setting
unless asked (a default cap is an owner decision still open). On other C libraries all of these are
no-ops.

:class:`MemoryDiagnostics` (off by default; ``NACRA_DEBUG_MEMORY=<seconds>`` in nacrad's
environment, :data:`DEBUG_MEMORY_ENV`) traces Python allocations with :mod:`tracemalloc` and logs,
every that many seconds, the allocation sites that grew most since the last report, next to the
process's resident memory, glibc's arenas, SQLite's own allocator, the garbage collector and the
daemon's database pools, so a soak can tell which part grows.
"""

from __future__ import annotations

import ctypes
import gc
import linecache
import logging
import math
import os
import re
import threading
import time
import tracemalloc
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "DEBUG_MEMORY_ENV",
    "DEBUG_MEMORY_FRAMES_ENV",
    "TOP_SITES",
    "TRACE_FRAMES",
    "TRACE_FRAMES_MAX",
    "TRIM_EVERY_S",
    "MemoryDiagnostics",
    "arena_resident",
    "debug_memory_frames",
    "debug_memory_interval",
    "malloc_totals",
    "malloc_trim",
    "process_memory",
    "set_arena_max",
    "sqlite_memory",
]

TRIM_EVERY_S = 60.0
"""How often the daemon's sweeper returns free allocator memory to the system."""

DEBUG_MEMORY_ENV = "NACRA_DEBUG_MEMORY"
"""nacrad's environment variable that turns :class:`MemoryDiagnostics` on: the seconds between two
reports (unset, empty or 0: off)."""

DEBUG_MEMORY_FRAMES_ENV = "NACRA_DEBUG_MEMORY_FRAMES"
"""nacrad's environment variable for the frames :mod:`tracemalloc` keeps per allocation while the
diagnostics run (default :data:`TRACE_FRAMES`)."""

TRACE_FRAMES = 1
"""Frames :mod:`tracemalloc` keeps per allocation by default: enough for the growth table (the sites
that grow), at the lowest cost. Call chains need more (:data:`DEBUG_MEMORY_FRAMES_ENV`), which costs
much more: in round 6's soak 25 frames made nacrad about 17 times slower, with report pauses of
23-50 s, against about half the commits and report pauses of 2-5 s at 1 frame in round 7's (README,
Sizing notes)."""

TRACE_FRAMES_MAX = 100
"""The most frames :data:`DEBUG_MEMORY_FRAMES_ENV` may ask for (more is cut to this)."""

TOP_SITES = 20
"""Allocation sites each report lists (those that grew most since the previous report)."""

_TRACEBACKS = 3  # of the sites that grew most, how many get their most common call chain
_TRACEBACK_FRAMES = 8

log = logging.getLogger("nacra.control")

_lock = threading.Lock()
_trim: Any = None  # glibc's malloc_trim, once looked up
_loaded = False
_MB = float(1 << 20)


def _function() -> Any:
    global _trim, _loaded
    with _lock:
        if not _loaded:
            _loaded = True
            try:
                libc = ctypes.CDLL("libc.so.6")  # glibc's soname (no find_library: it runs ldconfig)
                trim = libc.malloc_trim
            except (OSError, AttributeError):  # not glibc
                trim = None
            if trim is not None:
                trim.argtypes = [ctypes.c_size_t]
                trim.restype = ctypes.c_int
            _trim = trim
        return _trim


def malloc_trim() -> bool | None:
    """Return the free memory of glibc's arenas to the system (``malloc_trim(0)``): ``True`` if some
    was released, ``False`` if none, ``None`` where there is no glibc. Never raises."""
    trim = _function()
    if trim is None:
        return None
    try:
        return bool(trim(0))
    except Exception:  # pragma: no cover - a C library that misbehaves
        log.debug("malloc_trim failed", exc_info=True)
        return None


_M_ARENA_MAX = -8  # mallopt's parameter for the arena cap (glibc's malloc.h)
_ARENA_TUNABLE = "glibc.malloc.arena_max"
_mallopt: Any = None
_mallopt_loaded = False


def _mallopt_function() -> Any:
    """glibc's ``mallopt``, looked up once (``None`` on other C libraries)."""
    global _mallopt, _mallopt_loaded
    with _lock:
        if not _mallopt_loaded:
            _mallopt_loaded = True
            try:
                function = ctypes.CDLL("libc.so.6").mallopt
            except (OSError, AttributeError):  # not glibc
                function = None
            if function is not None:
                function.argtypes = [ctypes.c_int, ctypes.c_int]
                function.restype = ctypes.c_int
            _mallopt = function
        return _mallopt


_UINT64_MAX = 2**64 - 1
_SIZE_MAX = 2 ** (ctypes.sizeof(ctypes.c_size_t) * 8) - 1


def _glibc_number(text: str) -> int | None:
    """``text`` read as glibc reads a numeric tunable (``_dl_strtoul`` in ``elf/dl-misc.c``; current
    glibc ignores a value that is not all number, as checked with glibc 2.43): leading spaces or
    tabs, an optional
    ``+`` or ``-``, then decimal, ``0x``/``0X`` hex or ``0``-prefixed octal digits up to the end of
    the value. ``None`` when glibc ignores it (anything after the digits, such as a trailing space
    or newline, ``08``, no digits, or a number that overflows 64 bits). A ``-`` gives the 64-bit
    negation, as in C (``-1`` is ``2**64 - 1``)."""
    i, n = 0, len(text)
    while i < n and text[i] in " \t":
        i += 1
    negative = i < n and text[i] == "-"
    if i < n and text[i] in "+-":
        i += 1
    if i >= n or not "0" <= text[i] <= "9":
        return None
    base, digits = 10, "0123456789"
    if text[i] == "0":
        if i + 1 < n and text[i + 1] in "xX":
            base, digits = 16, "0123456789abcdefABCDEF"
            i += 2
        else:
            base, digits = 8, "01234567"
    result = 0
    while i < n and text[i] in digits:
        digit = int(text[i], 16)
        if result >= (_UINT64_MAX - digit) // base:  # glibc stops here: the value is invalid
            return None
        result = result * base + digit
        i += 1
    if i != n:
        return None
    return (-result) % 2**64 if negative else result


def _positive(text: str) -> bool:
    """Whether glibc takes ``text`` as an arena cap (:func:`_glibc_number`, from 1 up to
    ``SIZE_MAX``). A negative number wraps to a cap near ``2**64`` arenas, which caps nothing, so it
    does not count."""
    value = _glibc_number(text)
    return value is not None and 1 <= value <= _SIZE_MAX and not text.lstrip(" \t").startswith("-")


def _environment_arena_cap(env: Mapping[str, str]) -> tuple[bool, list[str]]:
    """Whether the environment caps glibc's arenas (``MALLOC_ARENA_MAX``, or the
    ``glibc.malloc.arena_max`` tunable in ``GLIBC_TUNABLES``, set to a number glibc takes:
    :func:`_positive`), and the settings it has that cap nothing (set but empty, ``0``, negative,
    overflowing or not a number as glibc reads it: glibc applies no cap)."""
    capped, unusable = False, []
    if "MALLOC_ARENA_MAX" in env:
        if _positive(env["MALLOC_ARENA_MAX"]):
            capped = True
        else:
            unusable.append(f"MALLOC_ARENA_MAX={env['MALLOC_ARENA_MAX']!r}")
    for item in env.get("GLIBC_TUNABLES", "").split(":"):
        name, _, value = item.partition("=")
        if name.strip() == _ARENA_TUNABLE:
            if _positive(value):
                capped = True
            else:
                unusable.append(f"GLIBC_TUNABLES {_ARENA_TUNABLE}={value!r}")
    return capped, unusable


def set_arena_max(arenas: int, environ: Mapping[str, str] | None = None) -> str:
    """Cap glibc malloc's arenas at ``arenas`` (``mallopt(M_ARENA_MAX)``), what
    ``server.malloc_arena_max`` asks for; the daemon calls it at start, before it starts its threads.
    Returns what happened: ``"set"``; ``"environment"`` when ``MALLOC_ARENA_MAX`` (or the
    ``glibc.malloc.arena_max`` tunable) in the environment is a positive number, which glibc applied
    when the process started and which wins (one that is empty, ``0`` or not a number caps nothing,
    so the setting is applied, with a warning naming it); ``"unsupported"`` without glibc's
    ``mallopt`` or when ``mallopt`` refuses the value (its warning says which). Logs one line either
    way; never raises."""
    env = os.environ if environ is None else environ
    capped, unusable = _environment_arena_cap(env)
    if capped:
        log.info("server.malloc_arena_max=%d not applied: the environment's arena cap is used", arenas)
        return "environment"
    if unusable:
        log.warning(
            "%s in nacrad's environment caps no arenas (glibc takes only a whole number from 1: decimal, "
            "0x hex or 0-prefixed octal, with nothing after it); "
            "server.malloc_arena_max=%d is applied instead",
            " and ".join(unusable),
            arenas,
        )
    function = _mallopt_function()
    if function is None:
        log.warning("server.malloc_arena_max=%d ignored: this C library has no glibc mallopt", arenas)
        return "unsupported"
    ok = False
    try:
        ok = bool(function(_M_ARENA_MAX, int(arenas)))
    except Exception:  # pragma: no cover - a C library that misbehaves
        log.debug("mallopt failed", exc_info=True)
    if not ok:
        log.warning(
            "server.malloc_arena_max=%d ignored: glibc's mallopt refused M_ARENA_MAX=%d", arenas, arenas
        )
        return "unsupported"
    log.info("glibc malloc arenas capped at %d (server.malloc_arena_max)", arenas)
    return "set"


# ------------------------------------------------------------------------------ measurements

_STATUS_KEYS = {"VmRSS": "rss_mb", "VmHWM": "hwm_mb", "RssAnon": "anon_mb", "RssFile": "file_mb"}


def process_memory() -> dict[str, float]:
    """This process's resident memory from ``/proc/self/status`` (Linux; empty elsewhere), in MB:
    ``rss_mb``, its high-water mark ``hwm_mb``, anonymous ``anon_mb`` and file-backed ``file_mb``,
    and the number of ``threads``."""
    out: dict[str, float] = {}
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                name, _, value = line.partition(":")
                if name == "Threads":
                    out["threads"] = int(value.split()[0])
                elif name in _STATUS_KEYS:
                    out[_STATUS_KEYS[name]] = round(int(value.split()[0]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return out


_MALLOC_TOTAL = re.compile(r'<(total|system) type="(\w+)"(?: count="\d+")? size="(\d+)"/>')


def malloc_totals() -> dict[str, float] | None:
    """glibc malloc's totals over all its arenas, from ``malloc_info`` (``None`` on other C
    libraries), in MB: ``system_mb`` (the address space the arenas mapped, resident or not),
    ``free_held_mb`` (the part of it in free chunks, what ``MALLOC_ARENA_MAX`` and
    :func:`malloc_trim` act on; after a trim most of it is no longer resident), ``mmapped_mb`` (large
    allocations outside the arenas) and the number of ``arenas``. These are address-space figures
    that can exceed resident memory; :func:`arena_resident` gives the resident part."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        open_memstream, malloc_info, fclose, free = (
            libc.open_memstream,
            libc.malloc_info,
            libc.fclose,
            libc.free,
        )
    except (OSError, AttributeError):
        return None
    buf, size = ctypes.c_char_p(), ctypes.c_size_t()
    open_memstream.restype = ctypes.c_void_p
    stream = open_memstream(ctypes.byref(buf), ctypes.byref(size))
    if not stream:
        return None
    try:
        malloc_info(0, ctypes.c_void_p(stream))
    finally:
        fclose(ctypes.c_void_p(stream))
    text = ctypes.string_at(buf, size.value).decode("ascii", "replace")
    free(buf)
    tail = text[text.rfind("</heap>") :]  # the totals over every arena follow the last heap
    totals = {(tag, kind): int(size) for tag, kind, size in _MALLOC_TOTAL.findall(tail)}
    free_held = totals.get(("total", "fast"), 0) + totals.get(("total", "rest"), 0)
    return {
        "system_mb": round(totals.get(("system", "current"), 0) / _MB, 1),
        "free_held_mb": round(free_held / _MB, 1),
        "mmapped_mb": round(totals.get(("total", "mmap"), 0) / _MB, 1),
        "arenas": text.count("<heap nr="),
    }


_ARENA_HEAP_BYTES = 64 << 20  # glibc's HEAP_MAX_SIZE on 64-bit: a thread arena's heaps are this aligned
_SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S{4}) \S+ \S+ \d+ *(.*)$")


def arena_resident(smaps: str | None = None) -> dict[str, float] | None:
    """The resident memory of glibc's arenas, from ``/proc/self/smaps`` (or the ``smaps`` text given;
    ``None`` where it cannot be read), in MB: ``arena_heaps_mb``, the resident size of the thread
    arenas' heaps (anonymous writable mappings that start on a 64 MiB boundary and are at most
    64 MiB, as glibc lays them out; an estimate, since another anonymous mapping can start on such
    a boundary too), their number ``arena_heaps``, and ``main_heap_mb``, the resident size of
    ``[heap]`` (the main arena). Unlike :func:`malloc_totals` this is memory the process holds, the
    figure that tracks the growth of a long-running nacrad."""
    if smaps is None:
        try:
            with open("/proc/self/smaps", encoding="utf-8", errors="replace") as f:
                smaps = f.read()
        except OSError:
            return None
    heaps_kb = main_kb = count = 0
    kind: str | None = None
    for line in smaps.splitlines():
        header = _SMAPS_HEADER.match(line)
        if header is not None:
            start, end, perms, name = header.groups()
            low, size = int(start, 16), int(end, 16) - int(start, 16)
            if name.strip() == "[heap]":
                kind = "main"
            elif not name.strip() and perms.startswith("rw") and low % _ARENA_HEAP_BYTES == 0:
                kind = "arena" if size <= _ARENA_HEAP_BYTES else None
            else:
                kind = None
            continue
        if kind is not None and line.startswith("Rss:"):
            try:
                rss_kb = int(line.split()[1])
            except (IndexError, ValueError):
                continue
            if kind == "main":
                main_kb += rss_kb
            else:
                heaps_kb += rss_kb
                count += 1
            kind = None
    return {
        "arena_heaps_mb": round(heaps_kb / 1024, 1),
        "arena_heaps": count,
        "main_heap_mb": round(main_kb / 1024, 1),
    }


_sqlite_functions: tuple[Any, Any] | None = None
_sqlite_looked_up = False


def _sqlite_library() -> tuple[Any, Any] | None:
    """``sqlite3_memory_used`` and ``sqlite3_memory_highwater`` of the SQLite library this process
    uses, when the interpreter exports them or it is a shared library already loaded (``None`` when
    SQLite is linked into the interpreter without exporting them: loading a library only for this
    would measure another copy)."""
    global _sqlite_functions, _sqlite_looked_up
    with _lock:
        if _sqlite_looked_up:
            return _sqlite_functions
        _sqlite_looked_up = True
        candidates: list[str | None] = [None]  # the interpreter itself
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
                paths = {line.split()[-1] for line in f if "libsqlite3" in line}
            candidates += sorted(p for p in paths if p.startswith("/"))
        except OSError:
            pass
        for candidate in candidates:
            try:
                lib = ctypes.CDLL(candidate)
                used, highwater = lib.sqlite3_memory_used, lib.sqlite3_memory_highwater
            except (OSError, AttributeError):
                continue
            used.restype = ctypes.c_int64
            highwater.restype = ctypes.c_int64
            highwater.argtypes = [ctypes.c_int]
            _sqlite_functions = (used, highwater)
            break
        return _sqlite_functions


def sqlite_memory() -> dict[str, float] | None:
    """What SQLite's own allocator holds now and at most since the process started, in MB (the page
    caches of every connection included), or ``None`` when its library cannot be reached."""
    functions = _sqlite_library()
    if functions is None:
        return None
    used, highwater = functions
    try:
        return {"used_mb": round(used() / _MB, 1), "highwater_mb": round(highwater(0) / _MB, 1)}
    except Exception:  # pragma: no cover - a library that misbehaves
        return None


def debug_memory_interval(environ: Mapping[str, str] | None = None) -> float | None:
    """The seconds between two memory reports that :data:`DEBUG_MEMORY_ENV` asks for, or ``None``
    when it is unset, empty or 0 (off, the default). A value that is not a positive number is
    logged and ignored."""
    raw = (os.environ if environ is None else environ).get(DEBUG_MEMORY_ENV, "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        log.warning("%s=%r is not a number of seconds; memory diagnostics stay off", DEBUG_MEMORY_ENV, raw)
        return None
    return seconds or None


def debug_memory_frames(environ: Mapping[str, str] | None = None) -> int:
    """The frames per allocation that :data:`DEBUG_MEMORY_FRAMES_ENV` asks for: :data:`TRACE_FRAMES`
    when it is unset or empty, at most :data:`TRACE_FRAMES_MAX`. A value that is not a whole number
    of at least 1 is logged and ignored."""
    raw = (os.environ if environ is None else environ).get(DEBUG_MEMORY_FRAMES_ENV, "").strip()
    if not raw:
        return TRACE_FRAMES
    try:
        frames = int(raw)
    except ValueError:
        frames = 0
    if frames < 1:
        log.warning(
            "%s=%r is not a whole number of frames (1 or more); tracing keeps %d",
            DEBUG_MEMORY_FRAMES_ENV,
            raw,
            TRACE_FRAMES,
        )
        return TRACE_FRAMES
    return min(frames, TRACE_FRAMES_MAX)


# ------------------------------------------------------------------------------ diagnostics

_IGNORED = (
    tracemalloc.Filter(False, tracemalloc.__file__),
    tracemalloc.Filter(False, linecache.__file__),
    tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
    tracemalloc.Filter(False, "<frozen importlib._bootstrap_external>"),
    tracemalloc.Filter(False, "<unknown>"),
)


def _total(snapshot: tracemalloc.Snapshot) -> int:
    return sum(stat.size for stat in snapshot.statistics("filename"))


def _signed_mb(size: float) -> str:
    return f"{size / _MB:+.1f} MB" if abs(size) >= 100 * 1024 else f"{size / 1024:+.1f} KiB"


class MemoryDiagnostics:
    """Opt-in heap diagnostics: :mod:`tracemalloc` with ``frames`` frames per allocation, and a
    report every ``interval_s`` seconds (:meth:`run`; :meth:`report` makes one now).

    Each report logs one summary line (resident memory and its high-water mark, what
    :mod:`tracemalloc` traced since tracing began and is still live, which is not the whole Python
    heap when tracing starts after the process did, and how it changed since the previous report and
    since the start,
    garbage-collector counts and objects, glibc's arenas, SQLite's allocator where it can be read,
    and what ``extra`` returns, such as the daemon's database read pool), then the ``top``
    allocation sites that grew most since the previous report (size and blocks), then, when more
    than one frame is traced, the most common call chain of the first few of them. The cost is real,
    which is why it is off by default: tracing makes every Python allocation slower and keeps
    ``frames`` frames per live allocation, and each report takes a snapshot of every trace and
    compares it with the previous one while holding the interpreter lock, which pauses nacrad (2-5 s
    at 1 frame in round 7's soak, tracing from once the app is built; 23-50 s at 25 frames in round
    6's, tracing from the interpreter's start). The default of one
    frame (:data:`TRACE_FRAMES`) finds the sites that grow at the lowest cost. A heap that was
    already being traced is used as it is and left traced by :meth:`stop`."""

    def __init__(
        self,
        interval_s: float,
        *,
        extra: Callable[[], Mapping[str, Any]] | None = None,
        frames: int = TRACE_FRAMES,
        top: int = TOP_SITES,
        logger: logging.Logger | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not interval_s > 0:
            raise ValueError("the report interval must be a positive number of seconds")
        self.interval_s = float(interval_s)
        self.frames = max(1, int(frames))
        self.top = max(1, int(top))
        self._extra = extra
        self._log = logger or log
        self._monotonic = monotonic
        self._started_tracing = False
        self._last: tracemalloc.Snapshot | None = None
        self._first_total = self._last_total = 0
        self._start_at = 0.0
        self.reports = 0

    def start(self) -> None:
        """Start tracing (unless it already runs) and take the snapshot the first report compares
        with."""
        if not tracemalloc.is_tracing():
            tracemalloc.start(self.frames)
            self._started_tracing = True
        self._start_at = self._monotonic()
        self._last = self._snapshot()
        self._first_total = self._last_total = _total(self._last)
        frames = tracemalloc.get_traceback_limit()
        cost = (
            "at 1 frame a soak saw about half the commits, report pauses of 2-5 s and RSS rising "
            "22-28 MB a minute for the traces"
            if frames <= 1
            else f"more than 1 frame costs much more ({DEBUG_MEMORY_FRAMES_ENV}): at 25 a soak ran about 17 "
            "times slower, with report pauses of 23-50 s and RSS rising 120-130 MB a minute for the "
            "traces, so keep such a run short"
        )
        self._log.warning(
            "memory diagnostics on (%s=%g): tracemalloc keeps %d frame%s per allocation, and a report "
            "every %g s lists the %d allocation sites that grew most; tracing slows nacrad down (%s), "
            "so turn it off again after the soak",
            DEBUG_MEMORY_ENV,
            self.interval_s,
            frames,
            "" if frames == 1 else "s",
            self.interval_s,
            self.top,
            cost,
        )

    def stop(self) -> None:
        """Stop tracing if :meth:`start` started it, and drop the snapshot."""
        self._last = None
        if self._started_tracing:
            tracemalloc.stop()
            self._started_tracing = False

    def run(self, stop: threading.Event) -> None:
        """Report every :attr:`interval_s` until ``stop`` is set (the daemon's memory thread). A
        report that fails is logged; the next one is tried."""
        while not stop.wait(self.interval_s):
            try:
                self.report()
            except Exception:
                self._log.exception("memory report failed")

    @staticmethod
    def _snapshot() -> tracemalloc.Snapshot:
        return tracemalloc.take_snapshot().filter_traces(_IGNORED)

    def report(self) -> str:
        """Log one report now and return its text."""
        if self._last is None:
            self.start()
        assert self._last is not None
        snapshot = self._snapshot()
        total = _total(snapshot)
        self.reports += 1
        lines = [self._summary(snapshot, total)]
        growth = [s for s in snapshot.compare_to(self._last, "lineno") if s.size_diff > 0][: self.top]
        if growth:
            lines.append(f"top {len(growth)} allocation sites by growth since the last report:")
            for stat in growth:
                frame = stat.traceback[0]
                code = linecache.getline(frame.filename, frame.lineno).strip()
                lines.append(
                    f"  {_signed_mb(stat.size_diff)} ({stat.count_diff:+d} blocks; "
                    f"{stat.size / _MB:.1f} MB in {stat.count} now) {frame.filename}:{frame.lineno}"
                    + (f": {code}" if code else "")
                )
            chains_of = growth[:_TRACEBACKS] if tracemalloc.get_traceback_limit() > 1 else []
            for stat in chains_of:  # one traced frame has no call chain to show
                frame = stat.traceback[0]
                site = snapshot.filter_traces([tracemalloc.Filter(True, frame.filename, frame.lineno)])
                chains = site.statistics("traceback")
                if chains:
                    lines.append(
                        f"  most common call chain of {frame.filename}:{frame.lineno} (innermost last):"
                    )
                    lines += [f"    {line}" for line in chains[0].traceback.format(limit=_TRACEBACK_FRAMES)]
        else:
            lines.append("no allocation site grew since the last report")
        self._last, self._last_total = snapshot, total
        text = "\n".join(lines)
        self._log.warning("%s", text)
        return text

    def _summary(self, snapshot: tracemalloc.Snapshot, total: int) -> str:
        traced, peak = tracemalloc.get_traced_memory()
        parts = [
            f"memory report {self.reports} (every {self.interval_s:g} s, "
            f"{self._monotonic() - self._start_at:.0f} s since start)"
        ]
        proc = process_memory()
        if proc:
            figures = [
                f"{key.removesuffix('_mb')} {value:g} MB" for key, value in proc.items() if key != "threads"
            ]
            parts.append("process " + ", ".join([*figures, f"threads {proc.get('threads', 0):g}"]))
        parts.append(
            f"traced since tracing began {total / _MB:.1f} MB in {len(snapshot.traces)} blocks "
            f"({_signed_mb(total - self._last_total)} since the last report, "
            f"{_signed_mb(total - self._first_total)} since start; tracemalloc {traced / _MB:.1f} MB, "
            f"peak {peak / _MB:.1f})"
        )
        collections = "/".join(str(generation["collections"]) for generation in gc.get_stats())
        parts.append(
            f"gc counts {gc.get_count()}, collections {collections}, objects {len(gc.get_objects())}"
        )
        malloc = malloc_totals()
        if malloc is not None:
            text = (
                f"glibc {malloc['arenas']:g} arenas: {malloc['system_mb']:g} MB address space "
                f"({malloc['free_held_mb']:g} MB of it free chunks), mmapped {malloc['mmapped_mb']:g} MB"
            )
            resident = arena_resident()
            if resident is not None:
                text += (
                    f"; resident: arena heaps {resident['arena_heaps_mb']:g} MB in "
                    f"{resident['arena_heaps']:g} mappings, main heap {resident['main_heap_mb']:g} MB"
                )
            parts.append(text)
        sqlite = sqlite_memory()
        parts.append(
            f"sqlite allocator {sqlite['used_mb']:g} MB (high-water {sqlite['highwater_mb']:g} MB)"
            if sqlite is not None
            else "sqlite allocator not readable here (SQLite is linked into the interpreter)"
        )
        if self._extra is not None:
            try:
                extra = dict(self._extra())
            except Exception as exc:  # the daemon's own figures are a bonus, never the reason it fails
                extra = {"extra": f"failed ({type(exc).__name__})"}
            parts += [f"{key} {value}" for key, value in extra.items()]
        return "; ".join(parts)
