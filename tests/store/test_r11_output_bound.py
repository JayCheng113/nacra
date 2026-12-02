"""Round 11 (C03): the scrubber and the bundle builder read no file past the size the output bound
checked; a file that grew (a writer the trial left behind) ends them with ``OutputChanged``."""

from __future__ import annotations

import gzip
import io
import os
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.interfaces import OutputChanged
from nacra.store import builder as builder_mod
from nacra.store.builder import SeekableBundleBuilder
from nacra.store.scrub import CanaryScrubber

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
MakeTrialDir = Callable[..., Path]


def _sizes(root: Path) -> dict[str, int]:
    return {
        p.relative_to(root).as_posix(): p.stat().st_size
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink()
    }


def _grower(path: Path, times: int, step: int = 65536) -> tuple[Callable[[], bool], dict[str, int]]:
    """A ``should_stop`` (asked after every chunk read) that appends ``step`` bytes to ``path`` the
    first ``times`` calls: a writer still running while the scan reads."""
    state = {"calls": 0}

    def should_stop() -> bool:
        state["calls"] += 1
        if state["calls"] <= times:
            with path.open("ab") as f:
                f.write(b"b" * step)
        return False

    return should_stop, state


@pytest.mark.parametrize("given", [True, False], ids=["sizes", "walk-size"])
def test_a_file_growing_during_the_scrub_is_not_read_past_its_size(tmp_path: Path, given: bool) -> None:
    spool = tmp_path / "spool"
    (spool / "output").mkdir(parents=True)
    late = spool / "output" / "late.bin"
    late.write_bytes(b"a" * 8192)
    sizes = _sizes(spool) if given else None
    should_stop, state = _grower(late, 40)
    with pytest.raises(OutputChanged) as err:
        CanaryScrubber(chunk_size=4096, scan_compressed=False).scan(
            spool, [], should_stop=should_stop, sizes=sizes
        )
    assert err.value.path == "output/late.bin"
    assert state["calls"] <= 4  # 8 KiB in 4 KiB chunks, then a one-byte probe: never the 2.5 MiB


def test_the_scrub_refuses_a_file_not_in_sizes_or_of_another_size(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    (spool / "output").mkdir(parents=True)
    (spool / "output" / "a.txt").write_bytes(b"a" * 10)
    sizes = _sizes(spool)
    (spool / "output" / "b.txt").write_bytes(b"new")
    with pytest.raises(OutputChanged, match="not in the checked output"):
        CanaryScrubber().scan(spool, [], sizes=sizes)
    (spool / "output" / "b.txt").unlink()
    (spool / "output" / "a.txt").write_bytes(b"a" * 20)
    with pytest.raises(OutputChanged, match="20 bytes, 10 when checked"):
        CanaryScrubber().scan(spool, [], sizes=sizes)


def test_the_scrub_of_unchanged_output_with_sizes_still_scans_archives(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    (spool / "output").mkdir(parents=True)
    secret = b"sk-ant-api03-" + b"Q" * 90 + b"AA"
    (spool / "output" / "log.gz").write_bytes(gzip.compress(b"x " + secret))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("inner.txt", b"y " + secret)
    (spool / "output" / "log.zip").write_bytes(buf.getvalue())
    report = CanaryScrubber().scan(spool, [], sizes=_sizes(spool))
    assert {f.path for f in report.findings} >= {"output/log.gz!gzip", "output/log.zip!inner.txt"}


def _build(src: Path, out: Path, **kw: object):
    return SeekableBundleBuilder(level=3).build(TRIAL, src, out, created_at=T0, **kw)  # type: ignore[arg-type]


def test_a_cas_member_growing_while_it_is_digested_ends_the_build(
    make_trial_dir: MakeTrialDir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_trial_dir(big=4 << 20)
    big = src / "output" / "big.bin"
    monkeypatch.setattr(builder_mod, "_COPY_BUFSIZE", 1 << 16)
    should_stop, state = _grower(big, 1000)
    with pytest.raises(OutputChanged) as err:
        _build(src, tmp_path / "out", cas_threshold=1 << 20, should_stop=should_stop, sizes=_sizes(src))
    assert err.value.path == "output/big.bin"
    assert state["calls"] <= (4 << 20) // (1 << 16) + 70  # members before it, then its stamped size


def test_the_build_refuses_a_member_that_changed_after_the_check(
    make_trial_dir: MakeTrialDir, tmp_path: Path
) -> None:
    src = make_trial_dir()
    sizes = _sizes(src)
    with (src / "output" / "answer.txt").open("ab") as f:
        f.write(b"more")
    with pytest.raises(OutputChanged, match=r"output/answer\.txt"):
        _build(src, tmp_path / "out", sizes=sizes)
    os.truncate(src / "output" / "answer.txt", sizes["output/answer.txt"])
    (src / "output" / "late.txt").write_bytes(b"x")
    with pytest.raises(OutputChanged, match="not in the checked output"):
        _build(src, tmp_path / "out", sizes=sizes)
    (src / "output" / "late.txt").unlink()
    assert _build(src, tmp_path / "out", sizes=sizes).index.entries
