"""Fixtures of the control-plane tests (fakes live in ``control_fakes``)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from control_fakes import ALICE, Env, make_env

from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.models import Role


@pytest.fixture
def env(config: NacraConfig, clock: FakeClock) -> Iterator[Env]:
    """A started control plane with fake components; users alice (all roles), bob, carol, vic."""
    environment = make_env(config, clock)
    environment.plane.bootstrap("alice")
    for user, roles in (
        ("bob", [Role.CONTROLLER, Role.AUDITOR, Role.VIEWER]),
        ("carol", [Role.OWNER]),
        ("vic", [Role.VIEWER]),
    ):
        environment.api(ALICE).user_create(user, roles, environment.op("user.create"))
    yield environment
    environment.plane.close()
