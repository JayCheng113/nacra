"""nacrad's opt-in memory diagnostics (nacra.control.memory): their settings and report text."""

from __future__ import annotations

import logging
import tracemalloc

import pytest

from nacra.control import memory
from nacra.control.memory import (
    DEBUG_MEMORY_FRAMES_ENV,
    TRACE_FRAMES,
    TRACE_FRAMES_MAX,
    MemoryDiagnostics,
    debug_memory_frames,
)

_KEEP: list[str] = []


def _allocate() -> None:
    _KEEP.extend("y" * 2000 + str(i) for i in range(2000))  # about 4 MB from this line


@pytest.fixture
def untraced() -> None:
    if tracemalloc.is_tracing():  # pragma: no cover - a run under -X tracemalloc
        pytest.skip("tracemalloc already traces this process")


def test_frames_default_to_one_and_follow_the_setting(untraced: None, caplog) -> None:
    """r6-soak-1 / R6 C10: tracing keeps 1 frame per allocation unless NACRA_DEBUG_MEMORY_FRAMES asks
    for more (25 frames made nacrad about 17 times slower in a soak); a report at 1 frame lists
    the sites that grew without call chains, and the start warning gives the cost."""
    assert TRACE_FRAMES == 1
    assert debug_memory_frames({}) == 1 and debug_memory_frames({DEBUG_MEMORY_FRAMES_ENV: " "}) == 1
    assert debug_memory_frames({DEBUG_MEMORY_FRAMES_ENV: "25"}) == 25
    assert debug_memory_frames({DEBUG_MEMORY_FRAMES_ENV: "100000"}) == TRACE_FRAMES_MAX
    for bad in ("many", "0", "-3", "2.5"):
        assert debug_memory_frames({DEBUG_MEMORY_FRAMES_ENV: bad}) == 1
    assert sum("is not a whole number of frames" in r.getMessage() for r in caplog.records) == 4
    caplog.clear()
    clock = [0.0]
    diagnostics = MemoryDiagnostics(60, top=3, monotonic=lambda: clock[0])
    assert diagnostics.frames == 1
    with caplog.at_level(logging.WARNING, logger="nacra.control"):
        diagnostics.start()
    try:
        assert tracemalloc.get_traceback_limit() == 1
        _allocate()
        clock[0] += 60
        text = diagnostics.report()
    finally:
        diagnostics.stop()
        _KEEP.clear()
    on = next(r.getMessage() for r in caplog.records if "memory diagnostics on" in r.getMessage())
    assert "keeps 1 frame per allocation" in on and "pauses of 2-5 s" in on and "12-14 s" not in on
    assert "test_memory.py:" in text and "most common call chain" not in text
    caplog.clear()
    deep = MemoryDiagnostics(60, frames=4, top=3, monotonic=lambda: clock[0])
    with caplog.at_level(logging.WARNING, logger="nacra.control"):
        deep.start()
    try:
        assert tracemalloc.get_traceback_limit() == 4
        _allocate()
        text = deep.report()
    finally:
        deep.stop()
        _KEEP.clear()
    on = next(r.getMessage() for r in caplog.records if "memory diagnostics on" in r.getMessage())
    assert "keeps 4 frames" in on and "17 times slower" in on and DEBUG_MEMORY_FRAMES_ENV in on
    assert "most common call chain" in text
    assert memory.DEBUG_MEMORY_FRAMES_ENV == "NACRA_DEBUG_MEMORY_FRAMES"


_SMAPS = """\
55d0c8a00000-55d0caa00000 rw-p 00000000 00:00 0                          [heap]
Size:              32768 kB
Rss:               31744 kB
7f3c00000000-7f3c02a00000 rw-p 00000000 00:00 0
Size:              43008 kB
Rss:               40960 kB
7f3c02a00000-7f3c04000000 ---p 00000000 00:00 0
Size:              22528 kB
Rss:                   0 kB
7f3c08000000-7f3c0c000000 rw-p 00000000 00:00 0
Size:              65536 kB
Rss:               20480 kB
7f3c0c100000-7f3c0c900000 rw-p 00000000 00:00 0
Size:               8192 kB
Rss:                8192 kB
7f3c10000000-7f3c18000000 rw-p 00000000 00:00 0
Size:             131072 kB
Rss:              131072 kB
7f3c20000000-7f3c20100000 r--p 00000000 08:01 1234                       /usr/lib/libc.so.6
Size:               1024 kB
Rss:                1024 kB
"""


def test_report_labels_malloc_figures_as_address_space_and_adds_resident_arenas(
    untraced: None, monkeypatch
) -> None:
    """r6-soak-4 / R6 C32: malloc_info's totals are address space (they exceeded resident memory in a
    soak: '128 arenas took 1270 MB' next to rss 1074 MB), so the report labels them so, and adds the
    resident size of the arenas from smaps (64 MiB-aligned anonymous heaps plus [heap]), the figure
    that tracks the growth."""
    from nacra.control.memory import arena_resident

    resident = arena_resident(_SMAPS)
    # two aligned heaps (40 + 20 MiB resident); not the reserved rest, a thread stack, a 128 MiB
    # mapping (larger than a heap) or a file
    assert resident == {"arena_heaps_mb": 60.0, "arena_heaps": 2, "main_heap_mb": 31.0}
    assert arena_resident("") == {"arena_heaps_mb": 0.0, "arena_heaps": 0, "main_heap_mb": 0.0}
    monkeypatch.setattr(
        memory,
        "malloc_totals",
        lambda: {"system_mb": 1270.0, "free_held_mb": 1095.0, "mmapped_mb": 3.0, "arenas": 128},
    )
    monkeypatch.setattr(memory, "arena_resident", lambda: resident)
    diagnostics = MemoryDiagnostics(60, top=1)
    diagnostics.start()
    try:
        summary = diagnostics.report().splitlines()[0]
    finally:
        diagnostics.stop()
    assert "took" not in summary
    assert "glibc 128 arenas: 1270 MB address space (1095 MB of it free chunks), mmapped 3 MB" in summary
    assert "resident: arena heaps 60 MB in 2 mappings, main heap 31 MB" in summary
    monkeypatch.setattr(memory, "arena_resident", lambda: None)  # no smaps: left out
    diagnostics = MemoryDiagnostics(60, top=1)
    diagnostics.start()
    try:
        summary = diagnostics.report().splitlines()[0]
    finally:
        diagnostics.stop()
    assert "address space" in summary and "resident: arena heaps" not in summary


def test_set_arena_max_says_whether_glibc_lacks_mallopt_or_refused_the_value(monkeypatch, caplog) -> None:
    """Round-6 merge (G2 follow-up): the warning of an ignored server.malloc_arena_max tells a C
    library without glibc's mallopt from a mallopt that refused the value (it returned 0)."""
    monkeypatch.setattr(memory, "_mallopt_function", lambda: lambda param, value: 0)
    with caplog.at_level(logging.WARNING, logger="nacra.control"):
        assert memory.set_arena_max(2, {}) == "unsupported"
    (refused,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "ignored" in refused and "mallopt refused M_ARENA_MAX=2" in refused and "no glibc" not in refused
    monkeypatch.setattr(memory, "_mallopt_function", lambda: None)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nacra.control"):
        assert memory.set_arena_max(2, {}) == "unsupported"
    (missing,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "this C library has no glibc mallopt" in missing


def test_an_empty_or_zero_arena_env_does_not_block_the_config_cap(monkeypatch, caplog) -> None:
    """r7-soak-3 / R7 C21: only a positive MALLOC_ARENA_MAX (or glibc.malloc.arena_max tunable),
    read as glibc reads it (R8 C16: checked against glibc 2.43, which takes '+2', '0x2' and octal
    '010' and ignores '2 ', '08' and a number that overflows), counts as the environment's cap;
    glibc applies none for an empty, 0 or non-numeric value (a
    systemd unit's `Environment=MALLOC_ARENA_MAX=`), so server.malloc_arena_max is applied, with a
    warning naming the unusable variable, instead of a log line saying the environment's cap holds."""
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        memory, "_mallopt_function", lambda: lambda param, value: calls.append((param, value)) or 1
    )
    for env in (
        {"MALLOC_ARENA_MAX": ""},
        {"MALLOC_ARENA_MAX": "0"},
        {"MALLOC_ARENA_MAX": " x "},
        {"MALLOC_ARENA_MAX": " 2\n"},  # R8 C16: glibc ignores a value with anything after the number
        {"MALLOC_ARENA_MAX": "2 "},
        {"MALLOC_ARENA_MAX": "08"},  # octal digits only after a leading 0
        {"MALLOC_ARENA_MAX": "-1"},  # wraps to a cap near 2**64 arenas: none
        {"MALLOC_ARENA_MAX": "99999999999999999999"},  # overflows: ld.so ignores it
        {"GLIBC_TUNABLES": "glibc.malloc.arena_max=0"},
        {"GLIBC_TUNABLES": "glibc.malloc.arena_max=18446744073709551615"},
        {"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=4096:glibc.malloc.arena_max="},
    ):
        caplog.clear()
        calls.clear()
        with caplog.at_level(logging.INFO, logger="nacra.control"):
            assert memory.set_arena_max(2, env) == "set", env
        assert calls == [(-8, 2)], env
        warning = next(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
        assert "caps no arenas" in warning and "server.malloc_arena_max=2 is applied" in warning
        assert not any("environment's arena cap is used" in r.getMessage() for r in caplog.records)
    calls.clear()
    for env in (
        {"MALLOC_ARENA_MAX": "4"},
        {"MALLOC_ARENA_MAX": " 2"},
        {"MALLOC_ARENA_MAX": "+2"},  # R8 C16: glibc reads a sign, hex and octal as strtoul does
        {"MALLOC_ARENA_MAX": "0x2"},
        {"MALLOC_ARENA_MAX": "010"},
        {"GLIBC_TUNABLES": "glibc.malloc.arena_max=0X2"},
        {"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=4096:glibc.malloc.arena_max=4"},
        {"MALLOC_ARENA_MAX": "", "GLIBC_TUNABLES": "glibc.malloc.arena_max=3"},
    ):
        assert memory.set_arena_max(2, env) == "environment", env
    assert calls == []  # a positive cap in the environment wins: mallopt is not called


def test_report_names_the_traced_total_since_tracing_began(untraced: None, caplog) -> None:
    """r7-soak-4 / R7 C22: tracing starts once the app is built, so the traced total counts only what
    was allocated and is still live since then (7.4-8.4 MB in round 7's soak, against 42-48 MB from
    the interpreter's start in round 6); the report says so instead of 'python heap', and the start
    warning gives round 7's report pauses at one frame (2-5 s), not round 6's 12-14 s."""
    diagnostics = MemoryDiagnostics(60, top=1)
    with caplog.at_level(logging.WARNING, logger="nacra.control"):
        diagnostics.start()
    try:
        _allocate()
        summary = diagnostics.report().splitlines()[0]
    finally:
        diagnostics.stop()
        _KEEP.clear()
    assert "python heap" not in summary
    assert "traced since tracing began " in summary and " MB in " in summary and "since start" in summary
    on = next(r.getMessage() for r in caplog.records if "memory diagnostics on" in r.getMessage())
    assert "report pauses of 2-5 s" in on and "12-14 s" not in on
