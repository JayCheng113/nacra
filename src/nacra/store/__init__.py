"""Rollout store: seekable bundles, CAS, OpenDAL blob backends, secret scrubber, Parquet/DuckDB catalog.

Owner: store. Implements ``BlobStore``, ``BundleBuilder``, ``BundleReader``, ``Scrubber`` and ``Catalog`` from
:mod:`nacra.core.interfaces`, using the format in :mod:`nacra.core.bundle`.

* :class:`OpenDalBlobStore`: ``BlobStore`` on one OpenDAL tier (fs, s3, ...); :func:`open_stores`,
  :func:`hot_store` and :func:`open_tier` build them from ``config.yaml`` (see
  :mod:`nacra.store.blobstore` for tier configuration, including cold tiers).
  :class:`TieredBlobStore` (:func:`open_tiered`) puts every tier behind one ``BlobStore``: writes to
  the first hot tier, reads falling back to the other hot and warm tiers.
* :class:`SeekableBundleBuilder`: ``BundleBuilder``; trial dir -> ``bundle.tar.zst`` + ``index.json`` +
  ``result.json`` (+ ``trajectory.json``) and CAS files, returned as a :class:`LocalBundle`.
* :class:`StoreBundleReader`: ``BundleReader``; index, range reads of one member, digest verification.
  :func:`rollout_chunk` wraps a read as an untrusted ``RolloutChunk``.
* :class:`CanaryScrubber`: ``Scrubber``; exact canaries (raw, JSON-escaped, base64, hex, case) +
  token regexes.
* :class:`ParquetCatalog`: ``Catalog``; Parquet tables and read-only, capped DuckDB queries.
* :mod:`nacra.store.upload`: upload -> verify -> commit -> prune helpers.
* Factories for wiring (looked up by name by ``nacra.control.wiring``): :func:`open_blob_store`,
  :func:`open_bundle_reader`, :func:`open_catalog`, :func:`create_bundle_builder`,
  :func:`create_scrubber`.
"""

from nacra.store.blobstore import (
    COLD_TIER_SCHEMES,
    OpenDalBlobStore,
    TieredBlobStore,
    hot_store,
    open_stores,
    open_tier,
    open_tiered,
    resolve_tier_options,
)
from nacra.store.builder import LocalBundle, SeekableBundleBuilder
from nacra.store.catalog import TABLES, ParquetCatalog
from nacra.store.factories import (
    create_bundle_builder,
    create_scrubber,
    open_blob_store,
    open_bundle_reader,
    open_catalog,
)
from nacra.store.reader import StoreBundleReader, hash_object, rollout_chunk
from nacra.store.scrub import (
    DEFAULT_PATTERNS,
    EXTENDED_PATTERNS,
    CanaryScrubber,
    TokenPattern,
    canary_forms,
)
from nacra.store.upload import (
    DEFAULT_UPLOAD_TTL_S,
    PushSummary,
    accept_upload,
    object_key,
    plan_upload_targets,
    prune_spool,
    push_bundle,
)

__all__ = [
    "COLD_TIER_SCHEMES",
    "DEFAULT_PATTERNS",
    "DEFAULT_UPLOAD_TTL_S",
    "EXTENDED_PATTERNS",
    "TABLES",
    "CanaryScrubber",
    "LocalBundle",
    "OpenDalBlobStore",
    "ParquetCatalog",
    "PushSummary",
    "SeekableBundleBuilder",
    "StoreBundleReader",
    "TieredBlobStore",
    "TokenPattern",
    "accept_upload",
    "canary_forms",
    "create_bundle_builder",
    "create_scrubber",
    "hash_object",
    "hot_store",
    "object_key",
    "open_blob_store",
    "open_bundle_reader",
    "open_catalog",
    "open_stores",
    "open_tier",
    "open_tiered",
    "plan_upload_targets",
    "prune_spool",
    "push_bundle",
    "resolve_tier_options",
    "rollout_chunk",
]
