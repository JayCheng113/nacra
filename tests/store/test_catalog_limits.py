"""Round 8 C14: the query-memory-limit probe at start uses parts sized like real ones."""

from __future__ import annotations

from pathlib import Path

import pytest

from nacra.core.errors import InvalidRequest
from nacra.store import catalog as catalog_mod
from nacra.store.catalog import _PROBE_VALUES, TABLES, ParquetCatalog


def _write_files_parts(root: Path, parts: int, rows: int) -> None:
    """``parts`` parts of the ``files`` table with ``rows`` rows each (a bundle of ``rows`` members)."""
    catalog = ParquetCatalog(root)
    spec = TABLES["files"]
    row = {c: _PROBE_VALUES[t] for c, t in [*spec.columns, *spec.hidden]}
    for n in range(parts):
        members = [{**row, "trial_id": f"tr_real{n:04d}", "path": f"output/f{i:06d}"} for i in range(rows)]
        catalog._write_part(spec, members, n + 1)
    catalog.close()


def test_a_limit_too_small_for_1500_row_files_parts_is_refused_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8-ST-5: 22MB passed the probe of 64-row parts, then a files table of 1500-row parts (bundles
    of 1500 files) could neither compact nor answer a count. The probe's files parts now hold at
    least 2000 rows, so 22MB is refused when the catalog opens, naming the part size it probed."""
    monkeypatch.setattr(catalog_mod, "_PROBED", set())  # a new process
    with pytest.raises(InvalidRequest) as refused:
        ParquetCatalog(tmp_path / "fresh", memory_limit="22MB")
    assert "files parts of 2000 rows" in refused.value.message
    assert refused.value.details["field"] == "limits.query_memory_limit"


def test_the_probe_sizes_its_parts_like_the_catalogs_typical_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog whose files parts are larger than the floor is probed with parts of their typical
    size (the median of its parts but the largest, which may be a compaction's merged part)."""
    root = tmp_path / "catalog"
    _write_files_parts(root, 4, 3000)
    monkeypatch.setattr(catalog_mod, "_PROBED", set())
    probed: list[dict[str, int]] = []
    real = ParquetCatalog._run_probe

    def run_probe(self: ParquetCatalog, probe: Path, rows) -> None:
        probed.append(dict(rows))
        real(self, probe, rows)

    monkeypatch.setattr(ParquetCatalog, "_run_probe", run_probe)
    ParquetCatalog(root, max_parts=3).close()
    assert probed == [{"trials": 64, "files": 3000}]
    with pytest.raises(InvalidRequest, match="files parts of 3000 rows"):
        ParquetCatalog(root, memory_limit="8MB", max_parts=3)
