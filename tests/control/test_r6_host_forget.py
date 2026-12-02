"""Round 6 (C40): `host forget` drops an offline host whose worker is gone for good from host list
and brief; a host that is not offline, or that still holds a trial, is refused, and the worker's
next registration creates the host again."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, BOB, WORKER, Env, host_facts, spec

from nacra.core.errors import Conflict, OpIdReused, PolicyDenied
from nacra.core.events import EventKind
from nacra.core.ids import make_op_id
from nacra.core.models import HostState


def _offline(env: Env, host: str) -> None:
    env.clock.advance(env.plane.config.leases.host_offline_after_s + env.plane.config.leases.heartbeat_s)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE


def _host_items(env: Env) -> list[str]:
    return [a.summary for a in env.api(ALICE).brief().attention if a.kind == "host"]


def test_an_offline_host_without_leases_can_be_forgotten_and_leaves_brief(env: Env) -> None:
    op = make_op_id("host.register", "w2", host_facts("w2").digest())
    host = env.api(WORKER).register_host(host_facts("w2"), op).result.id
    _offline(env, host)
    (item,) = _host_items(env)
    assert "host w2 is offline" in item and "nacra host forget w2" in item

    forgotten = env.api(ALICE).host_forget(host, env.op("host.forget"))
    assert forgotten.result.id == host and forgotten.result.name == "w2"
    (event,) = env.plane.events.read(0, [EventKind.HOST_FORGOTTEN])
    assert event.subject == host and event.data["name"] == "w2" and event.data["registered_by"] == "alice"
    assert env.plane.repo.host(host) is None and env.api(ALICE).host_list() == []
    assert _host_items(env) == []

    # the worker comes back: its recorded registration no longer holds, the next key registers anew
    with pytest.raises(OpIdReused) as caught:
        env.api(WORKER).register_host(host_facts("w2"), op)
    assert caught.value.details["stale"] and caught.value.details["stale_result_id"] == host
    again = env.api(WORKER).register_host(host_facts("w2"), make_op_id("host.register", "x", "after", host))
    assert again.result.id != host and again.result.name == "w2"
    assert [h.name for h in env.api(ALICE).host_list()] == ["w2"]


def test_a_host_with_active_leases_cannot_be_forgotten(env: Env) -> None:
    env.task("t1")
    host = env.host()
    with pytest.raises(Conflict) as caught:  # a live host: drain it instead
        env.api(ALICE).host_forget(host, env.op("host.forget"))
    assert (
        "is active, not offline" in caught.value.message
        and "nacra host drain" in caught.value.details["fix"]
    )
    env.apply(spec(k=1))
    env.clock.advance(env.plane.config.leases.host_offline_after_s - 10)
    assert env.lease(host) is not None  # a trial leased just now, on a host that then goes silent
    with env.plane.db.tx() as conn:  # its last contact long ago: it goes offline at the next sweep
        conn.execute("UPDATE host_seen SET last_seen = '2026-01-01T00:00:00.000000Z' WHERE host = ?", (host,))
    env.clock.advance(20)
    env.plane.sweep()
    assert env.plane.repo.require_host(host).state is HostState.OFFLINE
    with pytest.raises(Conflict) as caught:
        env.api(ALICE).host_forget(host, env.op("host.forget"))
    assert (
        "still holds 1 trial(s)" in caught.value.message
        and "leases.trial_ttl_s" in caught.value.details["fix"]
    )
    assert env.plane.repo.host(host) is not None


def test_only_its_user_or_a_human_owner_forgets_a_host(env: Env) -> None:
    host = env.host()
    _offline(env, host)
    with pytest.raises(PolicyDenied) as caught:
        env.api(BOB).host_forget(host, env.op("host.forget"))
    assert caught.value.rule == "core.host.owner"


def test_a_worker_registers_again_after_its_host_was_forgotten() -> None:
    """The worker's registration follows the stale chain: the same key on every restart."""
    from nacra.worker.loop import Worker

    calls: list[str] = []

    class Api:
        def register_host(self, facts, op_id, slots, labels, accepts):  # type: ignore[no-untyped-def]
            calls.append(op_id)
            if len(calls) == 1:
                raise OpIdReused(
                    op_id, "forgotten", stale="forgotten", stale_result_id="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
                )
            return type("M", (), {"result": type("H", (), {"id": "h_new", "registered_by": None})()})()

    class Probe:
        def probe(self, work_dir, samples, labels):  # type: ignore[no-untyped-def]
            return host_facts("w2")

    worker = Worker.__new__(Worker)
    worker.api = Api()  # type: ignore[assignment]
    worker.probe = Probe()  # type: ignore[assignment]
    worker.work_dir = None  # type: ignore[assignment]
    worker.options = type("O", (), {"probe_samples": 1, "labels": {}, "accept_from": (), "slots": 1})()  # type: ignore[assignment]
    worker._advertise = lambda facts: facts  # type: ignore[method-assign]
    worker.broker = object()  # type: ignore[assignment]
    assert worker.register().id == "h_new"
    digest = host_facts("w2").digest()
    assert calls == [
        make_op_id("host.register", "w2", digest),
        make_op_id("host.register", "w2", digest, "after", "h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"),
    ]


def test_host_forgotten_events_carry_no_principal_text_and_are_trusted_on_mcp(env: Env) -> None:
    """Round-6 merge (G6 follow-up): host.forgotten holds the host's id and name, its last contact
    and the registering user's id, like host.offline, so events_wait does not mark it untrusted."""
    from nacra.mcp.shaping import TRUSTED_EVENT_KINDS, event_view

    host = env.api(WORKER).register_host(host_facts("w3"), env.op("host.register")).result.id
    _offline(env, host)
    env.api(ALICE).host_forget(host, env.op("host.forget"))
    (event,) = env.plane.events.read(0, [EventKind.HOST_FORGOTTEN])
    assert set(event.data) == {"host", "name", "last_seen", "registered_by"}
    assert EventKind.HOST_FORGOTTEN.value in TRUSTED_EVENT_KINDS
    assert event_view(event).untrusted is False
