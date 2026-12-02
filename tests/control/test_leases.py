"""Fenced leases: epochs, conflicts, renewals, stale pairs, expiry and restart grace."""

from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest
from control_fakes import WORKER, Env, spec

from nacra.control import plane as plane_module
from nacra.control.db import WRITE_OUTAGES_KEPT, Database
from nacra.control.leases import OUTAGES_KEPT, Outage, SqliteLeaseManager, resource_for
from nacra.control.plane import ControlPlane
from nacra.core.clock import FakeClock
from nacra.core.errors import CampaignControlled, Conflict, InvalidRequest, LeaseLost, Unavailable
from nacra.core.interfaces import LeaseManager
from nacra.core.models import LeaseKind, Principal, Role

A = Principal(user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", harness="x")
B = Principal(user="bob", role=Role.CONTROLLER)


@pytest.fixture
def leases(tmp_path, clock: FakeClock) -> SqliteLeaseManager:
    return SqliteLeaseManager(Database(tmp_path / "l.db"), clock)


def test_implements_protocol(leases: SqliteLeaseManager) -> None:
    assert isinstance(leases, LeaseManager)


def test_resource_names() -> None:
    assert resource_for(LeaseKind.CONTROLLER, "c") == "campaign:c"
    assert resource_for(LeaseKind.ACCOUNT, "acc", 2) == "account:acc#2"
    assert resource_for(LeaseKind.TASK_EDIT, "t") == "task:t"


def test_acquire_conflicts_while_held(leases: SqliteLeaseManager) -> None:
    lease = leases.acquire(LeaseKind.CONTROLLER, "campaign:c", A, 300)
    assert lease.epoch == 1 and lease.holder == A
    with pytest.raises(CampaignControlled) as err:
        leases.acquire(LeaseKind.CONTROLLER, "campaign:c", B, 300)
    assert err.value.details["holder"] == A.label
    leases.acquire(LeaseKind.WORK_ITEM, "work:w1", A, 60)
    with pytest.raises(Conflict):
        leases.acquire(LeaseKind.WORK_ITEM, "work:w1", B, 60)
    with pytest.raises(InvalidRequest):
        leases.acquire(LeaseKind.TRIAL, "campaign:c", A, 60)


def test_epoch_increases_on_every_grant(leases: SqliteLeaseManager, clock: FakeClock) -> None:
    first = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    leases.release(first.id, first.epoch)
    second = leases.acquire(LeaseKind.TRIAL, "trial:t", B, 75)
    clock.advance(80)
    third = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)  # the expired grant is replaced
    assert (first.epoch, second.epoch, third.epoch) == (1, 2, 3)
    with pytest.raises(LeaseLost) as err:
        leases.check(second.id, second.epoch)
    assert err.value.details["current_epoch"] == 3


def test_renew_extends_and_stale_epoch_is_refused(leases: SqliteLeaseManager, clock: FakeClock) -> None:
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    clock.advance(60)
    renewed = leases.renew(lease.id, lease.epoch)
    assert renewed.expires_at > lease.expires_at
    clock.advance(60)  # 120 s after acquire, 60 s after renew: still live
    assert leases.check(lease.id, lease.epoch).id == lease.id
    with pytest.raises(LeaseLost):
        leases.renew(lease.id, lease.epoch + 1)
    clock.advance(16)
    with pytest.raises(LeaseLost, match="expired"):
        leases.renew(lease.id, lease.epoch)


def test_release_and_expire_due(leases: SqliteLeaseManager, clock: FakeClock) -> None:
    a = leases.acquire(LeaseKind.TRIAL, "trial:a", A, 10)
    b = leases.acquire(LeaseKind.TRIAL, "trial:b", A, 100)
    leases.release(a.id, a.epoch)
    with pytest.raises(LeaseLost):
        leases.release(a.id, a.epoch)
    clock.advance(200)
    assert [lease.id for lease in leases.expire_due(clock.now())] == [b.id]
    assert leases.expire_due(clock.now()) == []
    assert leases.state(b.id) == "expired"


def test_held_by_and_active_show_holders(leases: SqliteLeaseManager) -> None:
    leases.acquire(LeaseKind.CONTROLLER, "campaign:c", A, 300)
    leases.acquire(LeaseKind.WORK_ITEM, "work:w", B, 300)
    assert [lease.resource for lease in leases.held_by("alice")] == ["campaign:c"]
    assert leases.held_by("alice", "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D") == []
    assert {lease.holder.user for lease in leases.active()} == {"alice", "bob"}
    assert [lease.kind for lease in leases.active([LeaseKind.WORK_ITEM])] == [LeaseKind.WORK_ITEM]


def test_restart_grace_extends_every_active_lease(leases: SqliteLeaseManager, clock: FakeClock) -> None:
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    clock.advance(3600)  # the daemon was down for an hour
    assert leases.grant_restart_grace(clock.now()) == 1
    assert leases.expire_due(clock.now()) == []
    renewed = leases.renew(lease.id, lease.epoch)  # the worker's next heartbeat still counts
    assert renewed.epoch == 1
    clock.advance(76)
    assert [x.id for x in leases.expire_due(clock.now())] == [lease.id]


def test_restart_grace_moves_a_long_lease_only_by_the_outage(
    leases: SqliteLeaseManager, clock: FakeClock
) -> None:
    """R6-NC-7: under frequent restarts a task-edit lease (1 h) whose holder is gone used to get a
    whole TTL again from every restart, so it never lapsed. A lease longer than a trial lease now
    expires later only by each outage (at most one TTL from the restart); trial leases still get
    one TTL from the restart, already expired ones included (C18)."""
    edit = leases.acquire(LeaseKind.TASK_EDIT, "task:t", A, 3600)
    controller = leases.acquire(LeaseKind.CONTROLLER, "campaign:c", A, 300)
    trial = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    for _ in range(3):  # nacrad runs for 100 s, then is down for 10 s
        clock.advance(100)
        leases.record_alive(clock.now())  # its sweeper's liveness tick
        clock.advance(10)
        assert leases.grant_restart_grace(clock.now(), trial_ttl_s=75) == 3
        assert leases.restart_outage_s() == 10
    assert leases.get(edit.id).expires_at == edit.expires_at + timedelta(seconds=30)
    assert leases.get(trial.id).expires_at == clock.now() + timedelta(seconds=75)
    assert leases.get(controller.id).expires_at <= clock.now()  # 300 s of running time: due
    assert controller.id in [x.id for x in leases.expire_due(clock.now())]
    left = leases.get(edit.id).expires_at - clock.now()
    clock.advance(7200)  # down for two hours: the long lease keeps the time it had left
    leases.grant_restart_grace(clock.now(), trial_ttl_s=75)
    assert leases.get(edit.id).expires_at - clock.now() == left


def test_a_renewal_after_a_gap_keeps_the_renewal_before_the_first_gap(
    leases: SqliteLeaseManager, clock: FakeClock
) -> None:
    """R5-CH-1: a renewal more than a TTL after the previous one (the lease lived on through restart
    grace) records that previous renewal; on-time renewals within a TTL of the gap's end keep it,
    and so does a gap that follows the renewal that ended it directly (a restart loop). R6-CH-3: a
    gap after an on-time renewal since is a gap of its own (the lease's holder renewed on time
    after the first one, so that one did not fence it)."""
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    acquired = lease.renewed_at
    clock.advance(60)
    on_time = leases.renew(lease.id, lease.epoch)
    assert leases.renewal_before_gap(on_time) == on_time.renewed_at  # no gap: its last renewal
    clock.advance(70)
    leases.grant_restart_grace(clock.now())
    clock.advance(10)  # 80 s after the last renewal
    after_gap = leases.renew(lease.id, lease.epoch)
    assert leases.renewal_before_gap(after_gap) == on_time.renewed_at
    clock.advance(70)
    leases.grant_restart_grace(clock.now())
    clock.advance(10)
    again = leases.renew(lease.id, lease.epoch)  # a second gap right after the first: one gap
    assert leases.renewal_before_gap(again) == on_time.renewed_at != acquired
    clock.advance(15)
    between = leases.renew(lease.id, lease.epoch)  # on time after the gap
    assert leases.renewal_before_gap(between) == on_time.renewed_at
    clock.advance(70)
    leases.grant_restart_grace(clock.now())
    clock.advance(10)
    later = leases.renew(lease.id, lease.epoch)  # a gap after that on-time renewal: its own
    assert leases.renewal_before_gap(later) == between.renewed_at
    other = leases.acquire(LeaseKind.TRIAL, "trial:u", A, 75)  # a new lease starts without one
    assert leases.renewal_before_gap(other) == other.renewed_at


def test_the_gap_renewal_is_judged_only_while_the_release_follows_the_gap_within_the_slack(
    leases: SqliteLeaseManager, clock: FakeClock
) -> None:
    """R6-CH-3: a fenced release that follows the renewal which ended a gap within the fence
    slack is judged on the renewal before the gap (its heartbeat got through first, R5-CH-1); one
    that comes later is judged on the lease's latest renewal, whatever gap it survived."""
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    clock.advance(80)
    leases.grant_restart_grace(clock.now())
    clock.advance(1)
    ended = leases.renew(lease.id, lease.epoch)  # ends the gap
    clock.advance(10)
    assert leases.renewal_before_gap(ended, clock.now(), 30) == lease.renewed_at
    clock.advance(15)
    latest = leases.renew(lease.id, lease.epoch)
    clock.advance(6)  # 31 s after the gap ended
    assert leases.renewal_before_gap(latest, clock.now(), 30) == latest.renewed_at
    assert leases.renewal_before_gap(latest) == lease.renewed_at  # without a release time: the gap


def test_a_gap_a_ttl_of_on_time_renewals_ago_is_forgotten_and_a_later_gap_replaces_it(
    leases: SqliteLeaseManager, clock: FakeClock
) -> None:
    """R5 review: the gap record was written once per lease and kept for good, so a fenced release
    long after a gap the worker survived was judged on the renewal before that old gap."""
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    before_first = lease.renewed_at
    clock.advance(80)
    leases.grant_restart_grace(clock.now())
    clock.advance(1)
    ended = leases.renew(lease.id, lease.epoch)  # ends the first gap
    assert leases.renewal_before_gap(ended) == before_first
    clock.advance(60)
    within = leases.renew(lease.id, lease.epoch)  # on time, within a TTL of the gap's end: kept
    assert leases.renewal_before_gap(within) == before_first
    clock.advance(30)
    later = leases.renew(lease.id, lease.epoch)  # on time, more than a TTL after it: forgotten
    assert leases.renewal_before_gap(later) == later.renewed_at
    for _ in range(40):  # ten minutes of on-time renewals
        clock.advance(15)
        last = leases.renew(lease.id, lease.epoch)
    assert leases.renewal_before_gap(last) == last.renewed_at
    clock.advance(91)  # the worker went silent, then an outage kept the lease alive
    leases.grant_restart_grace(clock.now())
    second = leases.renew(lease.id, lease.epoch)  # ends a second gap: its own renewal counts
    assert leases.renewal_before_gap(second) == last.renewed_at


def test_a_release_without_a_renewal_after_the_gap_is_judged_on_the_last_renewal(
    leases: SqliteLeaseManager, clock: FakeClock
) -> None:
    """A recorded gap a TTL of on-time renewals old does not apply to a lease that went silent since
    (no renewal ended the new silence before the release came)."""
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    clock.advance(80)
    leases.grant_restart_grace(clock.now())
    clock.advance(1)
    leases.renew(lease.id, lease.epoch)
    for _ in range(10):
        clock.advance(15)
        last = leases.renew(lease.id, lease.epoch)
    clock.advance(90)
    leases.grant_restart_grace(clock.now())
    current = leases.get(lease.id)
    assert current is not None and leases.renewal_before_gap(current) == last.renewed_at


def test_an_older_database_gets_the_lease_gap_column(tmp_path, clock: FakeClock) -> None:
    path = tmp_path / "old.db"
    Database(path).close()
    with sqlite3.connect(path) as conn:  # a database created before the column existed
        conn.execute("ALTER TABLE leases DROP COLUMN gap_renewed_at")
        conn.execute("ALTER TABLE leases DROP COLUMN gap_ended_at")
    db = Database(path)
    assert {"gap_renewed_at", "gap_ended_at"} <= {str(r[1]) for r in db.query("PRAGMA table_info(leases)")}
    leases = SqliteLeaseManager(db, clock)
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    assert leases.renewal_before_gap(lease) == lease.renewed_at


def test_outage_after_judges_every_recent_outage(leases: SqliteLeaseManager, clock: FakeClock) -> None:
    """R5-CH-2: the outage that fenced a lease is found though later ones were recorded since."""
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    clock.advance(40)
    leases.extend_for_pause(35, clock.now())  # a freeze from 5 s after the renewal
    clock.advance(60)
    leases.extend_for_pause(30, clock.now())  # a later one, 70 s after the renewal
    first, second = leases.outages
    assert leases.outage_after(lease.renewed_at, 30) == first
    assert leases.outage_after(first.end + timedelta(seconds=1), 30) == second  # renewed in between
    assert leases.outage_after(clock.now() + timedelta(seconds=1), 30) is None  # renewed since both
    for _ in range(OUTAGES_KEPT + 5):  # the history is bounded
        clock.advance(20)
        leases.extend_for_pause(11, clock.now())
    assert len(leases.outages) == OUTAGES_KEPT


def test_the_database_keeps_a_short_history_of_refused_writes(tmp_path, clock: FakeClock) -> None:
    db = Database(tmp_path / "w.db", clock=clock)
    leases = SqliteLeaseManager(db, clock)
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t", A, 75)
    full = sqlite3.OperationalError("database or disk is full")
    windows = []
    for _ in range(2):
        clock.advance(10)
        start = clock.now()
        db._write_failed(full)
        clock.advance(30)
        db._write_ok()
        windows.append((start, clock.now()))
    assert db.write_outages == tuple(windows) and db.write_outage == windows[-1]
    assert leases.outage_after(lease.renewed_at, 30) == Outage("writes", *windows[0])
    for _ in range(WRITE_OUTAGES_KEPT + 3):
        clock.advance(1)
        db._write_failed(full)
        db._write_ok()
    assert len(db.write_outages) == WRITE_OUTAGES_KEPT


def test_a_lease_that_expires_while_writes_fail_is_unavailable_not_lost(tmp_path, clock: FakeClock) -> None:
    """R6-CH-1: while the database refuses writes no renewal can be written, so a lease past its
    expiry only because of that is answered ``unavailable`` (the error a write gets: the worker
    keeps its result and retries), not a definitive ``LeaseLost``; once writes work again it is
    compensated and renews. A lease already due when writes began failing is still lost."""
    db = Database(tmp_path / "w.db", clock=clock)
    leases = SqliteLeaseManager(db, clock)
    lease = leases.acquire(LeaseKind.TRIAL, "trial:t1", WORKER, 20)
    dead = leases.acquire(LeaseKind.TRIAL, "trial:t2", WORKER, 3)
    clock.advance(4)
    leases.renew(lease.id, lease.epoch)  # the last renewal before the outage; t2's lease is due
    clock.advance(1)
    db._write_failed(sqlite3.OperationalError("database or disk is full"))  # writes fail from here
    clock.advance(25)  # still failing: the lease is past expires_at only because nothing was written
    for call in (leases.check, leases.renew):  # renew is the heartbeat's path (it checks first)
        with pytest.raises(Unavailable) as err:
            call(lease.id, lease.epoch)
        assert (err.value.details["component"], err.value.details["reason"]) == ("database", "disk")
    with pytest.raises(LeaseLost, match="expired"):  # due before writes failed: not the outage's
        leases.check(dead.id, dead.epoch)
    db._write_ok()  # writes work again: compensated by the 25 s they failed, then checked
    assert leases.check(lease.id, lease.epoch).expires_at > clock.now()
    renewed = leases.renew(lease.id, lease.epoch)
    assert renewed.expires_at == clock.now() + timedelta(seconds=20)
    with pytest.raises(LeaseLost, match="expired"):  # the compensation did not revive it either
        leases.check(dead.id, dead.epoch)


# ------------------------------------------------------------------ a frozen control plane


class _Monotonic:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_a_sweeper_gap_longer_than_the_ttl_grants_restart_grace(env: Env) -> None:
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    frozen = env.lease(host)
    assert frozen is not None
    env.plane.note_alive()  # the daemon's watchdog ticks
    ttl = env.plane.config.leases.trial_ttl_s
    # SIGSTOP for longer than the TTL: neither the clock of the leases nor the watchdog moved on
    env.clock.advance(ttl + 30)
    mono.t += ttl + 30
    # at SIGCONT the worker's queued heartbeat runs first; its sweep must not expire the lease
    env.api(WORKER).heartbeat(frozen.trial.id, frozen.lease.id, frozen.lease.epoch)
    trial = env.plane.repo.require_trial(frozen.trial.id)
    assert trial.state.value == "leased" and trial.attempt == 1
    # a lease whose worker really went away still expires, one TTL later
    for _ in range(int(ttl) + 2):
        env.clock.advance(1)
        mono.t += 1
        env.plane.note_alive()
    env.plane.sweep()
    assert env.plane.repo.require_trial(frozen.trial.id).state.value == "queued"


def test_repeated_short_freezes_never_keep_a_dead_workers_lease_alive(env: Env) -> None:
    """Each freeze extends the leases by its own length, not by a whole TTL: stalls of a few
    seconds that recur within one TTL (swap, VM steal, a debugger) still let a dead worker's lease
    expire, one TTL of running time after its last heartbeat."""
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    dead = env.lease(host)
    assert dead is not None
    ttl = env.plane.config.leases.trial_ttl_s
    env.plane.note_alive()
    running = 0.0  # seconds the control plane ran since the lease was granted
    while running < 2 * ttl:  # the worker never calls again
        for _ in range(int(ttl * 0.6)):  # nacrad runs normally for a while ...
            env.clock.advance(1)
            mono.t += 1
            running += 1
            env.plane.note_alive()
        env.clock.advance(12)  # ... then does not run for 12 s
        mono.t += 12
        env.plane.sweep()
    assert env.plane.repo.require_trial(dead.trial.id).state.value == "queued"


def test_a_freeze_extends_each_lease_by_its_length(env: Env) -> None:
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    before = env.plane.leases.check(assignment.lease.id, assignment.lease.epoch).expires_at
    env.plane.note_alive()
    env.clock.advance(20)
    mono.t += 20
    assert env.plane.note_alive() >= 1  # a 20 s gap: not a fresh TTL, and not the whole gap either
    after = env.plane.leases.check(assignment.lease.id, assignment.lease.epoch).expires_at
    # the process may have run for up to one tick after the call before the gap: 19 s more
    assert (after - before).total_seconds() == pytest.approx(20 - plane_module.ALIVE_TICK_S)


@pytest.mark.parametrize("freeze_s", [15.0, 9.5, 9.0])
def test_recurring_freezes_do_not_keep_a_dead_lease_alive(env: Env, freeze_s: float) -> None:
    """nacrad runs for one tick, then is frozen for ``freeze_s``, again and again (the gap its
    watchdog sees is the freeze plus that tick): a dead worker's lease still expires within one TTL
    of running time (plus a tick), and a freeze longer than the detection threshold is made up for,
    so it does not expire much earlier either."""
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    dead = env.lease(host)
    assert dead is not None
    tick = plane_module.ALIVE_TICK_S
    ttl = env.plane.config.leases.trial_ttl_s
    env.plane.note_alive()
    running = 0.0
    while env.plane.leases.state(dead.lease.id) == "active" and running < 3 * ttl:
        env.clock.advance(tick)  # it runs for a tick but freezes before the next call ...
        mono.t += tick
        running += tick
        env.clock.advance(freeze_s)  # ... and the call after the freeze sees the whole gap
        mono.t += freeze_s
        env.plane.sweep()
    assert env.plane.leases.state(dead.lease.id) != "active"
    assert running <= ttl + tick
    if freeze_s + tick > plane_module.PAUSE_DETECT_S:  # detected: the frozen time did not count
        assert running >= ttl - tick


def test_time_passing_while_the_process_runs_expires_leases_as_before(env: Env) -> None:
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    ttl = env.plane.config.leases.trial_ttl_s
    for _ in range(int(ttl) + 2):  # the watchdog kept ticking: no freeze, no grace
        env.clock.advance(1)
        mono.t += 1
        env.plane.note_alive()
    env.plane.sweep()
    assert env.plane.repo.require_trial(assignment.trial.id).state.value == "queued"


def test_a_suspended_machine_counts_as_a_freeze_too(env: Env) -> None:
    """The monotonic clock stops while a machine sleeps: the wall clock's jump shows the gap."""
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    env.plane.note_alive()
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 60)  # asleep: only the wall clock moved
    env.api(WORKER).heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch)
    assert env.plane.repo.require_trial(assignment.trial.id).state.value == "leased"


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


def test_a_freeze_whose_extension_fails_to_commit_is_applied_once_writes_work(env: Env) -> None:
    """R7-CH-1: nacrad is frozen for longer than the TTL and its database refuses writes at the
    thaw, so the freeze's extension cannot commit. It used to be lost (the watchdog had moved on and
    the write gap began at the thaw, after the lease was due), and a live worker's lease was then
    expired as lease_lost, counted. The extension stays owed: meanwhile the worker's heartbeat is
    answered unavailable, and once writes work again the lease expires later by the freeze and the
    outage together, before anything expires."""
    mono = _Monotonic()
    env.plane.monotonic = mono  # type: ignore[method-assign]
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=2))
    assignment = env.lease(host)
    assert assignment is not None
    trial_id, lease = assignment.trial.id, assignment.lease
    env.plane.note_alive()
    env.clock.advance(2)
    mono.t += 2
    env.api(WORKER).heartbeat(trial_id, lease.id, lease.epoch)  # the last renewal before the freeze
    before = env.plane.leases.get(lease.id).expires_at
    ttl = env.plane.config.leases.trial_ttl_s
    frozen_for = ttl + 25
    env.clock.advance(frozen_for)  # SIGSTOP for longer than the TTL
    mono.t += frozen_for
    thaw = env.clock.now()
    db = env.plane.db
    full = _FullDisk(db._conn)
    db._conn = full  # type: ignore[assignment]
    try:
        with pytest.raises(Unavailable):  # the thaw's sweep: neither the extension nor an expiry commits
            env.plane.sweep()
        assert db.write_failure is not None and db.write_failure.since == thaw
        assert db.write_gap is not None and db.write_gap[0] < before  # owed from the freeze's start
        for _ in range(4):  # 20 s of refused writes, the watchdog ticking
            env.clock.advance(5)
            mono.t += 5
            with pytest.raises(Unavailable) as err:  # never lease_lost: the lease was live at the freeze
                env.api(WORKER).heartbeat(trial_id, lease.id, lease.epoch)
            assert err.value.details["reason"] == "disk"
    finally:
        db._conn = full.conn  # type: ignore[assignment]
    env.clock.advance(1)
    mono.t += 1
    recovered = env.clock.now()
    env.plane.sweep()  # writes work again: the freeze and the outage are made up for, then expiry
    assert db.write_failure is None and db.write_gap is None
    trial = env.plane.repo.require_trial(trial_id)
    assert trial.state.value == "leased" and trial.history == []
    after = env.plane.leases.get(lease.id).expires_at
    freeze = timedelta(seconds=frozen_for - plane_module.ALIVE_TICK_S)
    assert after - before == freeze + (recovered - thaw)
    renewed = env.api(WORKER).heartbeat(trial_id, lease.id, lease.epoch)
    assert renewed.expires_at == env.clock.now() + timedelta(seconds=ttl)
    assert ("freeze", thaw) in [(o.kind, o.end) for o in env.plane.leases.outages]


def test_a_transaction_owed_from_earlier_dates_the_write_gap_from_then(tmp_path, clock: FakeClock) -> None:
    """The write gap of a failed transaction that owed leases time from earlier (a freeze's
    extension) begins then; an earlier gap still owed keeps its own start, and a transaction that
    commits owes nothing."""
    db = Database(tmp_path / "w.db", clock=clock)
    full = _FullDisk(db._conn)
    earlier = clock.now()
    clock.advance(30)
    with db.tx(owed_from=earlier) as conn:  # commits: nothing is owed
        conn.execute("INSERT INTO meta(key, value) VALUES ('k', 'v')")
    assert db.write_gap is None
    db._conn = full  # type: ignore[assignment]
    try:
        with pytest.raises(Unavailable), db.tx(owed_from=earlier) as conn:
            conn.execute("UPDATE meta SET value = 'w' WHERE key = 'k'")
        assert db.write_failure is not None and db.write_failure.since == clock.now()
        assert db.write_gap == (earlier, None)
        assert db.write_outage == (clock.now(), None)  # the refused writes themselves began at the failure
        clock.advance(5)
        with pytest.raises(Unavailable), db.tx(), db.tx(owed_from=earlier - timedelta(seconds=10)) as conn:
            conn.execute("UPDATE meta SET value = 'x' WHERE key = 'k'")  # nested: the outer commit fails
        assert db.write_gap == (earlier - timedelta(seconds=10), None)
        with pytest.raises(Unavailable), db.tx(owed_from=clock.now()) as conn:  # later: no change
            conn.execute("UPDATE meta SET value = 'y' WHERE key = 'k'")
        assert db.write_gap == (earlier - timedelta(seconds=10), None)
    finally:
        db._conn = full.conn  # type: ignore[assignment]
    db.close()


# ------------------------------------------------------------------ restart grace in a crash loop


def _crash_loop_plane(env: Env) -> None:
    """The control plane again, with a 4 s heartbeat (its liveness tick), 20 s trial leases and 40 s
    controller leases (longer than a trial lease: restart grace credits them the outage only)."""
    config = env.plane.config
    leases = {"heartbeat_s": 4.0, "trial_ttl_s": 20.0, "controller_ttl_s": 40.0}
    config = config.model_copy(update={"leases": config.leases.model_copy(update=leases)})
    env.plane.close()
    env.plane = ControlPlane(config, env.plane.components, clock=env.clock)
    env.plane.start()


def _restarted(env: Env, down_s: float, *, clean: bool = False) -> dict:
    if clean:
        env.plane.record_stopped()  # Daemon.shutdown
    env.plane.close()  # otherwise killed (kill -9): no clean stop recorded
    env.clock.advance(down_s)
    env.plane = ControlPlane(env.plane.config, env.plane.components, clock=env.clock)
    env.plane.start()
    assert env.plane.started_event is not None
    return dict(env.plane.started_event.data)


def test_restart_grace_in_a_crash_loop_lapses_a_long_lease_within_one_ttl_of_running_time(env: Env) -> None:
    """R7-CH-2: on an idle control plane in a crash loop (4 s up, 3 s down) its liveness tick is
    written once per run, about a second after the start, so the time since it (the restart's
    outage as the database shows it) also holds most of the run. Crediting all of it gave a dead
    holder's long lease back most of the running time, and it outlived its TTL of running time.
    Each restart now credits only what the plane can not have run: the outage less one heartbeat
    interval after the tick (system.started credited_s), so the lease lapses within one TTL."""
    _crash_loop_plane(env)
    env.control("camp")  # a controller lease of 40 s whose holder then goes away
    lease = env.plane.leases.current("campaign:camp")
    assert lease is not None
    running, starts = 0.0, []
    for _ in range(10):
        for _ in range(4):  # up 4 s, its sweeper running every second
            env.clock.advance(1)
            running += 1
            env.plane.sweep()
            if env.plane.leases.state(lease.id) != "active":
                break
        if env.plane.leases.state(lease.id) != "active":
            break
        starts.append(_restarted(env, 3))
    assert env.plane.leases.state(lease.id) == "expired"
    assert running <= lease.ttl_s + env.plane.config.leases.heartbeat_s
    assert "controller.expired" in env.events(["controller."])
    for data in starts:
        # the outage counts from the run's last tick (a second after its start, but the first run's
        # at 4 s), and the plane can have run until a heartbeat interval after it: never more than
        # the 3 s it was down is credited
        assert data["outage_s"] in (3, 6)
        assert data["credited_s"] == max(0, data["outage_s"] - 4) <= 3


def test_a_clean_stop_gives_long_leases_the_whole_outage(env: Env) -> None:
    """A clean stop (Daemon.shutdown) records itself as the last liveness tick: the restart knows
    when the plane stopped and credits leases longer than a trial lease the whole outage."""
    _crash_loop_plane(env)
    env.control("camp")
    lease = env.plane.leases.current("campaign:camp")
    assert lease is not None
    env.clock.advance(3)
    env.plane.sweep()
    data = _restarted(env, 30, clean=True)
    assert data["outage_s"] == data["credited_s"] == 30
    assert env.plane.leases.get(lease.id).expires_at == lease.expires_at + timedelta(seconds=30)
    env.clock.advance(2)
    data = _restarted(env, 30)  # then killed: the stop marker is older than the restart's start
    assert data["outage_s"] == 32 and data["credited_s"] == 32 - env.plane.config.leases.heartbeat_s


def test_a_lease_due_before_writes_failed_is_lost_during_the_outage(env: Env) -> None:
    """R8-CH-1: while writes fail, a call under a lease that was already due when they began failing
    answers lease_lost (INTERFACES section 4), not the sweep's unavailable: the sweep cannot expire
    the due lease, so the lease is judged read-only. A lease live when writes began failing still
    gets unavailable, before and after its expiry, and an op_id with a recorded result is not judged."""
    from nacra.core.models import Classification, ClassKind

    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2, max_attempts=2))
    a, b = env.lease(host), env.lease(host)
    assert a is not None and b is not None
    ttl = env.plane.config.leases.trial_ttl_s
    env.clock.advance(ttl / 2)
    env.api(WORKER).heartbeat(b.trial.id, b.lease.id, b.lease.epoch)  # only b's worker is alive
    env.clock.advance(ttl / 2 + 1)  # a is due; the sweeper has not expired it yet
    busy = Classification(kind=ClassKind.INFRA, reason="account-busy", retryable=True)
    db = env.plane.db
    full = _FullDisk(db._conn)
    db._conn = full  # type: ignore[assignment]
    try:
        with pytest.raises(LeaseLost, match="expired"):
            env.api(WORKER).heartbeat(a.trial.id, a.lease.id, a.lease.epoch)
        assert db.write_failure is not None  # the sweep's expiry of a failed
        with pytest.raises(LeaseLost, match="expired"):  # an op_id write under the lease too
            env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, busy, env.op())
        with pytest.raises(Unavailable) as err:  # b was live when writes began failing
            env.api(WORKER).heartbeat(b.trial.id, b.lease.id, b.lease.epoch)
        assert err.value.details["reason"] == "disk"
        env.clock.advance(ttl)  # b is past its expiry only because no renewal could be written
        with pytest.raises(Unavailable) as err:
            env.api(WORKER).heartbeat(b.trial.id, b.lease.id, b.lease.epoch)
        assert err.value.details["reason"] == "disk"
    finally:
        db._conn = full.conn  # type: ignore[assignment]
    env.plane.sweep()  # writes work again: a lapses (lease_lost), b is compensated for the outage
    assert env.plane.repo.require_trial(a.trial.id).state.value == "queued"
    assert env.plane.repo.require_trial(b.trial.id).state.value == "leased"


def test_a_recorded_op_id_is_not_judged_on_its_lease_during_an_outage(env: Env) -> None:
    """A retried release whose first try was recorded is not answered lease_lost while writes fail
    (its replay, once they work, returns the recorded result)."""
    from nacra.core.models import Classification, ClassKind

    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2, max_attempts=2))
    a, b = env.lease(host), env.lease(host)
    assert a is not None and b is not None
    busy = Classification(kind=ClassKind.INFRA, reason="account-busy", retryable=True)
    op = env.op()
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, busy, op)  # a's lease ended
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)  # b is due
    db = env.plane.db
    full = _FullDisk(db._conn)
    db._conn = full  # type: ignore[assignment]
    try:
        with pytest.raises(Unavailable):
            env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, busy, op)
    finally:
        db._conn = full.conn  # type: ignore[assignment]
    replayed = env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, busy, op)
    assert replayed.replayed
