"""Round 9 (C32): a worker that stops cleanly reports its host offline at once (``worker_offline``),
so ``host_forget`` works without waiting ``leases.host_offline_s``."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, WORKER, Env, spec

from nacra.core.api import FEATURES
from nacra.core.errors import Conflict, Forbidden
from nacra.core.events import EventKind
from nacra.core.models import HostState


def test_a_host_reported_offline_is_offline_at_once_and_can_be_forgotten(env: Env) -> None:
    assert "worker-offline" in FEATURES
    host = env.host("w9")
    with pytest.raises(Conflict):  # before: active until host_offline_s passed
        env.api(ALICE).host_forget(host, env.op("host.forget"))
    done = env.api(WORKER).worker_offline(host, env.op("host.offline"))
    assert done.result.state is HostState.OFFLINE
    (event,) = env.plane.events.read(0, [EventKind.HOST_OFFLINE])
    assert event.subject == host and event.data["reported"] is True
    forgotten = env.api(ALICE).host_forget(host, env.op("host.forget"))
    assert forgotten.result.id == host


def test_a_host_that_holds_a_trial_is_not_reported_offline(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assert env.lease(host) is not None
    with pytest.raises(Conflict) as caught:
        env.api(WORKER).worker_offline(host, env.op("host.offline"))
    assert "still holds 1 trial(s)" in caught.value.message
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE


def test_a_host_reported_offline_comes_back_on_its_next_call(env: Env) -> None:
    host = env.host()
    env.api(WORKER).worker_offline(host, env.op("host.offline"))
    assert env.lease(host) is None
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE


def test_only_workers_of_the_hosts_user_report_it_offline(env: Env) -> None:
    host = env.host()
    with pytest.raises(Forbidden):
        env.api(ALICE).worker_offline(host, env.op("host.offline"))  # a worker route
