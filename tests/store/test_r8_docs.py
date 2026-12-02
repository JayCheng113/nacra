"""Round 8 G6: INTERFACES section 8 states what the store and the scrubber do (docs match behaviour)."""

from __future__ import annotations

from pathlib import Path

from nacra.core.config import OUTPUT_MAX_BYTES
from nacra.store.reader import _ENTRY_OVERHEAD
from nacra.store.seekable import MAX_FRAME_SIZE, MIN_FRAME_SIZE

ROOT = Path(__file__).resolve().parents[2]


def _section(number: int) -> str:
    text = (ROOT / "docs" / "INTERFACES.md").read_text(encoding="utf-8")
    start = text.index(f"\n## {number}. ")
    end = text.index(f"\n## {number + 1}. ", start)
    return " ".join(text[start:end].split())


def test_section_8_names_utf16_and_percent_encoding_among_token_pattern_misses() -> None:
    """R8-ST-7 (C35): the scrubber paragraph said only canaries miss re-encoded echoes."""
    store = _section(8)
    misses = store[store.index("Token patterns search the bytes as written") :][:700]
    assert "UTF-16" in misses and "percent-encoded" in misses
    assert "inject such keys as account credentials" in misses


def test_section_8_states_the_round_8_store_bounds() -> None:
    store = _section(8)
    assert MIN_FRAME_SIZE == 64 << 10 and MAX_FRAME_SIZE == 16 << 20
    assert "from 64 KiB to 16 MiB" in store and "reason: bundle_invalid" in store
    assert f"plus {_ENTRY_OVERHEAD} bytes of bookkeeping" in store
    assert "Read-ahead degrades to exact reads" in store
    assert "`files` parts of 2000 rows" in store and "The probe checks a lower bound" in store
    worker = _section(7)
    assert OUTPUT_MAX_BYTES == 16 << 30 and "`worker.output_max_bytes` (default 16 GiB" in worker
