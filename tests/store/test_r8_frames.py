"""Round 8 C08: a lower bound on the frame size, and frame-cache accounting that holds for any size."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import nacra.store.builder as builder_mod
from nacra.core.config import StoreConfig
from nacra.core.errors import Conflict, InvalidRequest
from nacra.store.blobstore import OpenDalBlobStore
from nacra.store.builder import SeekableBundleBuilder
from nacra.store.reader import _ENTRY_OVERHEAD, StoreBundleReader, _FrameCache
from nacra.store.seekable import MIN_FRAME_SIZE
from nacra.store.upload import object_key

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
T0 = datetime(2026, 1, 2, tzinfo=UTC)


def test_store_frame_size_below_the_bound_fails_at_load() -> None:
    with pytest.raises(ValidationError):
        StoreConfig.model_validate({"frame_size": 1})
    with pytest.raises(ValidationError):
        StoreConfig.model_validate({"frame_size": MIN_FRAME_SIZE - 1})
    assert StoreConfig.model_validate({"frame_size": MIN_FRAME_SIZE}).frame_size == MIN_FRAME_SIZE


def test_the_builder_refuses_a_frame_size_below_the_bound(
    make_trial_dir: Callable[..., Path], tmp_path: Path
) -> None:
    with pytest.raises(InvalidRequest, match="smaller than the 65536") as refused:
        SeekableBundleBuilder().build(TRIAL, make_trial_dir(), tmp_path / "out", created_at=T0, frame_size=8)
    assert "store.frame_size" in refused.value.details["fix"]


def test_a_commit_refuses_a_tiny_frame_size_but_a_committed_bundle_still_verifies(
    make_trial_dir: Callable[..., Path],
    tmp_path: Path,
    mem_store: OpenDalBlobStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that builds with 8-byte frames (a bundle built by hand, or before the bound) is refused
    at commit (bundle_invalid, with a fix); a bundle already committed that way keeps verifying."""
    monkeypatch.setattr(builder_mod, "MIN_FRAME_SIZE", 1)
    built = SeekableBundleBuilder(level=1).build(
        TRIAL,
        make_trial_dir(files={"output/log.txt": os.urandom(200)}),
        tmp_path / "out",
        created_at=T0,
        frame_size=8,
    )
    for obj in built.upload_objects():
        mem_store.put_file(object_key(TRIAL, 1, obj), built.local_path(obj.kind, obj.digest))
    with pytest.raises(Conflict) as refused:
        StoreBundleReader(mem_store).verify(built.ref())
    details = refused.value.details
    assert details["reason"] == "bundle_invalid"
    assert details["current"] == 8 and details["expected"] == MIN_FRAME_SIZE
    assert "store.frame_size" in details["fix"]
    committed = StoreBundleReader(mem_store, committed_ref=lambda trial: built.ref())
    committed.verify(built.ref())  # `store verify` of a bundle committed before the bound
    assert committed.read(TRIAL, "output/answer.txt") == b"42\n"


def test_the_frame_cache_charges_a_per_entry_overhead() -> None:
    cache = _FrameCache(1 << 20)
    for i in range(1 << 20):
        cache.put(("k", i), b"x")
    assert len(cache._frames) <= (1 << 20) // (1 + _ENTRY_OVERHEAD)
    assert cache._bytes <= cache.max_bytes
    cache.drop()
    assert cache._bytes == 0 and not cache._frames
