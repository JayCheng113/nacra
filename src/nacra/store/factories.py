"""Factories the control plane, the worker and the CLI use to build the store components.

``nacra.control.wiring`` looks these up by name on the ``nacra.store`` package, so modules never
import each other's internals.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from nacra.core.bundle import BundleRef
from nacra.core.config import NacraConfig
from nacra.core.interfaces import BlobStore
from nacra.store.blobstore import TieredBlobStore, open_tiered
from nacra.store.builder import SeekableBundleBuilder
from nacra.store.catalog import ParquetCatalog
from nacra.store.reader import StoreBundleReader
from nacra.store.scrub import PATTERN_SETS, CanaryScrubber, TokenPattern

__all__ = [
    "create_bundle_builder",
    "create_scrubber",
    "open_blob_store",
    "open_bundle_reader",
    "open_catalog",
]


def open_blob_store(
    cfg: NacraConfig, *, env: Mapping[str, str] | None = None, probe: bool = True
) -> TieredBlobStore:
    """Every configured tier (``<home>/store`` on the filesystem unless ``store.tiers`` says
    otherwise): writes go to the first hot tier, reads fall back to the other hot and warm tiers.
    With ``probe``, each tier is probed once in the background and the outcome logged."""
    store = open_tiered(cfg, env=env)
    if probe:
        store.probe_in_background()
    return store


def open_bundle_reader(
    cfg: NacraConfig,
    blobs: BlobStore,
    *,
    committed_attempt: Callable[[str], int | None] | None = None,
    committed_ref: Callable[[str], BundleRef | None] | None = None,
) -> StoreBundleReader:
    """Reader over ``blobs``; ``committed_attempt`` / ``committed_ref`` resolve a trial's committed
    attempt and bundle ref (the ref also lets the reader check each loaded index's digest)."""
    return StoreBundleReader(blobs, committed_attempt=committed_attempt, committed_ref=committed_ref)


def open_catalog(cfg: NacraConfig) -> ParquetCatalog:
    """The Parquet catalog under ``<home>/catalog`` with the configured query caps and DuckDB
    memory limit (``limits.query_memory_limit``)."""
    return ParquetCatalog(
        cfg.catalog_dir,
        max_rows_cap=cfg.limits.query_max_rows,
        timeout_cap_s=cfg.limits.query_timeout_s,
        memory_limit=cfg.limits.query_memory_limit,
    )


def create_bundle_builder(cfg: NacraConfig) -> SeekableBundleBuilder:
    """Bundle builder at the configured zstd level (thresholds are passed per build)."""
    return SeekableBundleBuilder(level=cfg.store.zstd_level)


def create_scrubber(cfg: NacraConfig) -> CanaryScrubber:
    """The scrubber configured by ``worker.scrub``: the ``default`` or ``extended`` token patterns,
    plus the user's ``extra`` patterns, minus matches of the ``allow`` expressions."""
    scrub = cfg.worker.scrub
    patterns = [
        *PATTERN_SETS[scrub.patterns],
        *(TokenPattern(p.name, p.regex, max_len=p.max_len) for p in scrub.extra),
    ]
    return CanaryScrubber(patterns=patterns, allow=scrub.allow)
