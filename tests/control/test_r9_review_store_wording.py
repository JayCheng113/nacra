"""Round 9 review (C07/C35): ``store verify`` of a stored release bundle (``Trial.history``) words a
mismatch as a stored object that changed, not as a failed upload, and reports a lost object as
missing, like the committed bundle."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from control_fakes import ALICE, Env, spec
from test_r9_store_release_bundles import _release
from test_store_issues_r2 import _store_env

from nacra.core.bundle import result_key
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig

pytestmark = pytest.mark.usefixtures("small_frames")


@pytest.fixture
def store_env(config: NacraConfig, clock: FakeClock, tmp_path: Path) -> Iterator[Env]:
    environment = _store_env(config, clock, tmp_path)
    yield environment
    environment.plane.close()


def test_a_changed_release_bundle_is_worded_as_stored(store_env: Env, tmp_path: Path) -> None:
    env = store_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    trial, key = _release(env, host, tmp_path)
    owner = env.api(ALICE)
    good = env.blobs.get(key)
    env.blobs.put(key, good[:-1] + bytes([good[-1] ^ 0xFF]))
    (failure,) = owner.store_verify(trial=trial.id).failed
    assert "bundle no longer matches the digest recorded for attempt 1 of this trial" in failure.error
    assert "uploaded" not in failure.error
    env.blobs.put(key, good)
    assert owner.store_verify(trial=trial.id).ok == 1
    env.blobs.delete(result_key(trial.id, 1))
    (lost,) = owner.store_verify(trial=trial.id).failed
    assert lost.reason == "missing" and "is missing from the store" in lost.error
    assert "was not uploaded" not in lost.error
