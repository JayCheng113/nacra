"""Hosts that stop calling go offline (not schedulable, flagged in brief) and come back when they call."""

from __future__ import annotations

import contextlib
import socket
import sqlite3
import time
from datetime import timedelta

import pytest
from control_fakes import ALICE, WORKER, Env, FakePolicyEngine, FakeTaskStore, host_facts, spec

from nacra.control import plane as plane_module
from nacra.control.client import HttpControlClient
from nacra.control.daemon import Daemon
from nacra.control.plane import Components
from nacra.core.api import PlacementRequest
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.errors import Unavailable
from nacra.core.events import EventKind
from nacra.core.models import HostState, Role


def _offline_after(env: Env) -> float:
    return env.plane.config.leases.host_offline_after_s


def test_a_silent_host_goes_offline_and_comes_back_when_it_polls(env: Env) -> None:
    assert _offline_after(env) == 2 * env.plane.config.leases.trial_ttl_s  # the default
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    env.clock.advance(_offline_after(env) - 1)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE  # not yet
    env.clock.advance(env.plane.config.leases.heartbeat_s)  # the sweeper checks every heartbeat_s
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE
    (event,) = env.plane.events.read(0, [EventKind.HOST_OFFLINE])
    assert event.subject == host and event.principal.role.value == "system"
    assert event.data["last_seen"] is not None and event.data["offline_after_s"] == _offline_after(env)

    explanation = env.api(ALICE).explain_placement(
        request=PlacementRequest(task="t1", arm="model-a", campaign="camp")
    )
    (placement,) = explanation.hosts
    assert not placement.eligible and placement.violated == ["core.host.state"]
    assert placement.state is HostState.OFFLINE and placement.last_seen is not None
    assert "offline (last seen" in placement.reasons[0]
    assert explanation.would_choose is None
    items = [a for a in env.api(ALICE).brief().attention if a.kind == "host"]
    assert items and items[0].subject == host and "offline" in items[0].summary

    env.plane.sweep()  # marking is idempotent
    assert len(env.plane.events.read(0, [EventKind.HOST_OFFLINE])) == 1
    assignment = env.lease(host)  # the worker polls again: online, and it gets work
    assert assignment is not None
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    (online,) = env.plane.events.read(0, [EventKind.HOST_ONLINE])
    assert online.principal.host == host
    assert not [a for a in env.api(ALICE).brief().attention if a.kind == "host"]


def test_heartbeats_and_facts_keep_a_host_online(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    for _ in range(4):
        env.clock.advance(env.plane.config.leases.heartbeat_s * 3)
        env.api(WORKER).heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch)
        env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    env.clock.advance(_offline_after(env) + 1)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE
    env.api(WORKER).report_facts(host, host_facts())
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE


def test_a_drained_host_that_goes_silent_is_shown_offline(env: Env) -> None:
    """Liveness does not depend on the order of drain and death: a host drained and then silent is
    `offline (drained)` like one that went silent and was then drained."""
    host = env.host()
    env.api(ALICE).host_drain(host, env.op("host.drain"))
    env.clock.advance(_offline_after(env) - 1)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.DRAINING  # not yet
    env.clock.advance(env.plane.config.leases.heartbeat_s)
    env.plane.sweep()
    current = env.plane.repo.require_host(host)
    assert current.state is HostState.OFFLINE and current.drained
    (event,) = env.plane.events.read(0, [EventKind.HOST_OFFLINE])
    assert event.data["drained"] is True
    items = [a for a in env.api(ALICE).brief().attention if a.kind == "host"]
    assert items and "offline" in items[0].summary
    env.api(WORKER).report_facts(host, host_facts())  # its worker calls again: still drained
    current = env.plane.repo.require_host(host)
    assert current.state is HostState.DRAINING and current.drained
    assert env.api(ALICE).host_resume(host, env.op("host.resume")).result.state is HostState.ACTIVE
    env.plane.projector.rebuild(env.plane.db)
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE


def test_a_control_plane_restart_counts_as_contact(env: Env) -> None:
    host = env.host()
    env.clock.advance(_offline_after(env) * 10)  # nacrad was down for a long time
    env.plane.start()
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE  # its worker gets a chance
    env.clock.advance(_offline_after(env) + 1)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE


@pytest.mark.parametrize("grace", [True, False])
def test_a_control_plane_freeze_does_not_take_hosts_offline(env: Env, grace: bool) -> None:
    """nacrad is frozen for longer than host_offline_after_s: at resume its first sweep must not mark
    the hosts offline that could not call meanwhile (whether or not leases get a grace)."""
    env.plane.config.leases.restart_grace = grace
    mono = [1000.0]
    env.plane.monotonic = lambda: mono[0]  # type: ignore[method-assign]
    host = env.host()
    env.plane.note_alive()
    frozen = _offline_after(env) + 5
    env.clock.advance(frozen)
    mono[0] += frozen
    env.plane.sweep()  # the first call after the freeze
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    assert env.plane.events.read(0, [EventKind.HOST_OFFLINE]) == []
    # a host that really stopped calling still goes offline once the plane ran that long
    for _ in range(int(_offline_after(env) + env.plane.config.leases.heartbeat_s) + 1):
        env.clock.advance(1)
        mono[0] += 1
        env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE


@pytest.mark.parametrize(("freeze_s", "grace"), [(15.0, True), (15.0, False), (60.0, True)])
def test_recurring_freezes_do_not_keep_a_dead_host_active(env: Env, freeze_s: float, grace: bool) -> None:
    """nacrad runs for a tick, then is frozen for ``freeze_s``, again and again: the frozen time is
    not silence, but the running time adds up, so a host that stopped calling still goes offline
    after host_offline_after_s of running time (not never, and not much earlier either), while a
    host that calls after every freeze stays online and the freezes are not kept for it."""
    env.plane.config.leases.restart_grace = grace
    mono = [1000.0]
    env.plane.monotonic = lambda: mono[0]  # type: ignore[method-assign]
    dead = env.host("dead")
    live = env.host("live")
    env.plane.note_alive()
    after, tick = _offline_after(env), plane_module.ALIVE_TICK_S
    running = 0.0
    while env.plane.repo.require_host(dead).state is HostState.ACTIVE and running < 3 * after:
        env.clock.advance(tick)  # it runs for a tick, then freezes before the next call ...
        mono[0] += tick
        running += tick
        env.clock.advance(freeze_s)  # ... and the sweep after the freeze sees the whole gap
        mono[0] += freeze_s
        env.plane.sweep()
        env.api(WORKER).report_facts(live, host_facts("live"))
    assert env.plane.repo.require_host(dead).state is HostState.OFFLINE
    assert after - tick <= running <= after + 2 * tick
    assert env.plane.repo.require_host(live).state is HostState.ACTIVE
    env.clock.advance(tick)
    mono[0] += tick
    env.plane.sweep()
    assert len(env.plane._freezes) <= 1  # only the freezes after the live host's last call


class _FullDisk:
    """The write connection of a database whose disk is full: every commit fails as SQLite's would."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        if sql == "COMMIT":
            raise sqlite3.OperationalError("database or disk is full")
        return self.conn.execute(sql, *args)

    def __getattr__(self, name: str) -> object:
        return getattr(self.conn, name)


def test_a_write_outage_longer_than_host_offline_is_not_host_silence(env: Env) -> None:
    """R5-CH-3: while the database refused writes the hosts kept calling, but no contact could be
    recorded: once writes work again, the first writes are no host.offline events, while a host
    that really stopped calling still goes offline after that much time it could have been heard."""
    host = env.host()
    db = env.plane.db
    full = _FullDisk(db._conn)
    db._conn = full  # type: ignore[assignment]
    try:
        for _ in range(int(_offline_after(env) // 15) + 2):  # 180 s, longer than host_offline_s
            env.clock.advance(15)
            with pytest.raises(Unavailable):
                env.api(WORKER).report_facts(host, host_facts())
            with contextlib.suppress(Unavailable):
                env.plane.sweep()
        assert db.write_failure is not None
    finally:
        db._conn = full.conn  # type: ignore[assignment]
    env.clock.advance(env.plane.config.leases.heartbeat_s)
    env.plane.sweep()  # writes work again: the sweep checks hosts before anything commits
    assert env.plane.events.read(0, [EventKind.HOST_OFFLINE]) == []
    env.api(WORKER).report_facts(host, host_facts())  # the host's next call commits
    assert db.write_failure is None and db.write_outage is not None and db.write_outage[1] is not None
    env.clock.advance(env.plane.config.leases.heartbeat_s)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    assert env.plane.events.read(0, [EventKind.HOST_OFFLINE]) == []
    env.clock.advance(_offline_after(env))  # silent for that long once it could be heard
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE


def test_freezes_and_refused_writes_that_overlap_are_not_silence_once(env: Env) -> None:
    t0 = env.clock.now()

    def at(s: float):  # type: ignore[no-untyped-def]
        return t0 + timedelta(seconds=s)

    env.plane._freezes.append((at(10), at(40)))
    env.plane.db._write_outages = ((at(30), at(60)), (at(100), None))  # the second one goes on
    assert env.plane.unheard_since(t0, at(120)) == 50 + 20
    assert env.plane.unheard_since(at(50), at(120)) == 10 + 20
    assert env.plane.unheard_since(at(70), at(90)) == 0


def test_the_daemon_sweeper_marks_silent_hosts_offline(config: NacraConfig) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cfg = config.model_copy(
        update={
            "server": config.server.model_copy(update={"port": port}),
            "leases": config.leases.model_copy(update={"host_offline_s": 0.5}),
        }
    )
    components = Components(tasks=FakeTaskStore(FakeClock()), policy=FakePolicyEngine())
    daemon = Daemon(cfg, components, sweep_interval_s=0.05, mounts={})
    token = daemon.plane.bootstrap("alice").token
    daemon.start_background()
    try:
        with HttpControlClient(daemon.url, token) as owner:
            worker_token = owner.token_create(Role.WORKER, "token.create:w").result.token
        with HttpControlClient(daemon.url, worker_token) as worker:
            host = worker.register_host(host_facts("h1"), "host.register:h1").result
            deadline = time.monotonic() + 10
            while daemon.plane.repo.require_host(host.id).state is HostState.ACTIVE:
                assert time.monotonic() < deadline, "the sweeper never marked the host offline"
                time.sleep(0.05)
            assert daemon.plane.repo.require_host(host.id).state is HostState.OFFLINE
            assert worker.lease_trial(host.id, timeout_s=0) is None  # it polls again
            assert daemon.plane.repo.require_host(host.id).state is HostState.ACTIVE
    finally:
        daemon.shutdown()


def test_draining_or_resuming_an_offline_host_keeps_it_offline(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    env.clock.advance(_offline_after(env) + env.plane.config.leases.heartbeat_s)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE
    drained = env.api(ALICE).host_drain(host, env.op("host.drain")).result
    assert drained.state is HostState.OFFLINE and drained.drained  # still offline, and drained
    items = [a for a in env.api(ALICE).brief().attention if a.kind == "host"]
    assert items and "offline" in items[0].summary and "draining" not in items[0].summary
    resumed = env.api(ALICE).host_resume(host, env.op("host.resume")).result
    assert resumed.state is HostState.OFFLINE and not resumed.drained  # not seen lately: offline
    explanation = env.api(ALICE).explain_placement(
        request=PlacementRequest(task="t1", arm="model-a", campaign="camp")
    )
    assert explanation.would_choose is None and explanation.hosts[0].state is HostState.OFFLINE
    assert env.lease(host) is not None  # its worker calls: active again, and it gets work
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE


def test_a_drained_host_that_comes_back_online_stays_drained(env: Env) -> None:
    host = env.host()
    env.clock.advance(_offline_after(env) + env.plane.config.leases.heartbeat_s)
    env.plane.sweep()
    env.api(ALICE).host_drain(host, env.op("host.drain"))
    env.api(WORKER).report_facts(host, host_facts())  # its worker calls again
    current = env.plane.repo.require_host(host)
    assert current.state is HostState.DRAINING and current.drained
    (online,) = env.plane.events.read(0, [EventKind.HOST_ONLINE])
    assert online.data["drained"] is True
    # a drained host that stopped calling is not active on resume either
    env.clock.advance(_offline_after(env) + 1)
    assert env.api(ALICE).host_resume(host, env.op("host.resume")).result.state is HostState.OFFLINE
    # and the projection replays to the same states
    before = env.plane.repo.require_host(host)
    env.plane.projector.rebuild(env.plane.db)
    after = env.plane.repo.require_host(host)
    assert (after.state, after.drained) == (before.state, before.drained)
