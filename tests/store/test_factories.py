from __future__ import annotations

from pathlib import Path

import pytest

from nacra.core.config import NacraConfig, load_config
from nacra.core.errors import InvalidRequest, NotFound
from nacra.core.interfaces import BlobStore, BundleBuilder, BundleReader, Catalog, Scrubber
from nacra.store import (
    create_bundle_builder,
    create_scrubber,
    open_blob_store,
    open_bundle_reader,
    open_catalog,
)


def test_factories_build_protocol_implementations(config: NacraConfig) -> None:
    blobs = open_blob_store(config, env={})
    assert isinstance(blobs, BlobStore)
    assert Path(config.home / "store").is_dir()
    assert isinstance(open_bundle_reader(config, blobs), BundleReader)
    catalog = open_catalog(config)
    assert isinstance(catalog, Catalog)
    assert catalog.root == config.catalog_dir
    assert catalog.max_rows_cap == config.limits.query_max_rows
    assert isinstance(create_bundle_builder(config), BundleBuilder)
    assert create_bundle_builder(config).level == config.store.zstd_level
    assert isinstance(create_scrubber(config), Scrubber)


def test_the_catalog_query_memory_limit_is_configurable(config: NacraConfig) -> None:
    """r4-soak-2 / C11: DuckDB's memory_limit of catalog queries is limits.query_memory_limit, 1GB
    unless set; DuckDB's sizes and shares are accepted, anything else is refused when loaded."""
    from pydantic import ValidationError

    assert config.limits.query_memory_limit == "1GB"
    assert open_catalog(config).memory_limit == "1GB"
    smaller = _write_config(config, "limits: {query_memory_limit: 512MB}\n")
    catalog = open_catalog(smaller)
    assert catalog.memory_limit == "512MB"
    assert catalog.query("select 1 as one").rows == [[1]]
    for good in ("2GiB", "1.5 gb", "25%"):
        assert _write_config(config, f"limits: {{query_memory_limit: '{good}'}}\n").limits.query_memory_limit
    for bad in ("lots", "1 GX", "-1GB", ""):
        with pytest.raises((ValidationError, InvalidRequest, ValueError)):
            _write_config(config, f"limits: {{query_memory_limit: '{bad}'}}\n")


def test_a_memory_limit_no_query_runs_under_is_refused_when_the_catalog_opens(config: NacraConfig) -> None:
    """R5 review: the config accepts any positive size, and under 10KB DuckDB runs no statement at
    all, so every catalog query failed while the config loaded fine. Opening the catalog runs one
    query under the limit and refuses one that leaves no room, naming the setting and the fix."""
    for tiny in ("10KB", "256KB"):
        with pytest.raises(InvalidRequest) as refused:
            open_catalog(_write_config(config, f"limits: {{query_memory_limit: {tiny}}}\n"))
    err = refused.value
    assert "limits.query_memory_limit '256KB' is too small" in err.message and "Out of Memory" in err.message
    assert (
        err.details["field"] == "limits.query_memory_limit"
        and "raise limits.query_memory_limit" in (err.details["fix"])
    )


def test_a_query_over_the_memory_limit_names_the_limit_not_the_sql(config: NacraConfig) -> None:
    """A query that needs more than the limit is `unavailable` (reason memory_limit) with a fix that
    names limits.query_memory_limit, not an `invalid` 'check the SQL'. (256MB: the open probe refuses
    a limit too small to compact a fragmented catalog of 2000-row files parts, about 100MB and under.)"""
    from nacra.core.errors import Unavailable

    catalog = open_catalog(_write_config(config, "limits: {query_memory_limit: 256MB}\n"))
    with pytest.raises(Unavailable) as refused:
        catalog.query("SELECT list(x) AS xs FROM range(100000000) t(x)")
    err = refused.value
    assert err.details["reason"] == "memory_limit" and err.details["memory_limit"] == "256MB"
    assert "limits.query_memory_limit" in err.details["fix"]
    assert catalog.query("select 1 as one").rows == [[1]]  # the catalog still answers


def _write_config(config: NacraConfig, text: str) -> NacraConfig:
    (config.home / "config.yaml").write_text(text)
    return load_config(config.home, env={})


def _scan(config: NacraConfig, tmp_path: Path, name: str, content: bytes) -> set[str]:
    root = tmp_path / name
    (root / "output").mkdir(parents=True)
    (root / "output" / "out.txt").write_bytes(content)
    return {f.rule for f in create_scrubber(config).scan(root, []).findings}


PEM = (
    b"-----BEGIN OPENSSH PRIVATE KEY-----\n"
    b"b3BlbnNzaC1rZXktdjFAKEAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
    b"-----END OPENSSH PRIVATE KEY-----\n"
)


def test_scrub_patterns_are_configurable(config: NacraConfig, tmp_path: Path) -> None:
    assert _scan(config, tmp_path, "default", PEM) == set()
    extended = _write_config(config, "worker:\n  scrub:\n    patterns: extended\n")
    assert _scan(extended, tmp_path, "extended", PEM) == {"regex:private-key"}


def test_scrub_extra_and_allow(config: NacraConfig, tmp_path: Path) -> None:
    cfg = _write_config(
        config,
        "worker:\n  scrub:\n    extra:\n      - {name: internal-token, regex: 'itk_[0-9a-f]{32}'}\n"
        "    allow: ['^sk-test-']\n",
    )
    assert _scan(cfg, tmp_path, "extra", b"itk_" + b"0a" * 16) == {"regex:internal-token"}
    fp = b"OPENAI_API_KEY=sk-test-" + b"a1" * 20
    assert _scan(config, tmp_path, "fp-default", fp) == {"regex:openai-key"}
    assert _scan(cfg, tmp_path, "fp-allowed", fp) == set()


def test_scrub_config_rejects_bad_regexes(config: NacraConfig) -> None:
    with pytest.raises(InvalidRequest, match="regular expression"):
        _write_config(config, "worker:\n  scrub:\n    allow: ['(unclosed']\n")
    with pytest.raises(InvalidRequest):
        _write_config(config, "worker:\n  scrub:\n    patterns: everything\n")


def test_tiers_read_fallback_and_status(config: NacraConfig, tmp_path: Path, caplog) -> None:
    import logging

    from nacra.store.blobstore import OpenDalBlobStore

    old_root = tmp_path / "old-store"
    cfg = _write_config(
        config,
        "store:\n  tiers:\n"
        "    - {name: fresh, scheme: fs, role: hot, options: {root: fresh-store}}\n"
        f"    - {{name: old, scheme: fs, role: warm, options: {{root: '{old_root}'}}}}\n"
        "    - {name: gone, scheme: s3, role: warm, options: {bucket: b, region: r, "
        "endpoint: 'http://127.0.0.1:9', access_key_id_env: NACRA_TEST_MISSING_VAR}}\n"
        "    - {name: archive, scheme: fs, role: cold, options: {root: cold-store}}\n",
    )
    # a bundle written before the hot tier changed lives only in the old tier
    OpenDalBlobStore("old", "fs", {"root": str(old_root)}).put("bundles/tr_x/a1/index.json", b"{}")
    with caplog.at_level(logging.ERROR, logger="nacra.store"):
        store = open_blob_store(cfg, env={}, probe=False)
    assert "gone" in caplog.text  # a tier that cannot open is logged, not fatal
    assert store.get("bundles/tr_x/a1/index.json") == b"{}"
    assert store.exists("bundles/tr_x/a1/index.json")
    assert list(store.list("bundles/")) == ["bundles/tr_x/a1/index.json"]
    store.put("cas/blake3/00/11/x", b"new")
    assert (config.home / "fresh-store" / "cas/blake3/00/11/x").read_bytes() == b"new"  # writes go hot
    status = {t["name"]: t for t in store.tiers()}
    assert status["fresh"]["hot"] and status["fresh"]["ok"] and status["old"]["ok"]
    assert not status["gone"]["ok"] and "NACRA_TEST_MISSING_VAR" in status["gone"]["error"]
    assert status["archive"]["role"] == "cold"
    with pytest.raises(NotFound):
        store.get("bundles/tr_y/a1/index.json")
