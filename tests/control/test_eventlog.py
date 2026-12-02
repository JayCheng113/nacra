"""Event log: append-only, hash-chained, filtered reads and long-polls."""

from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from nacra.control.db import Database
from nacra.control.eventlog import SqliteEventLog
from nacra.core.clock import FakeClock
from nacra.core.errors import Conflict
from nacra.core.interfaces import EventLog
from nacra.core.models import Principal, Role

ALICE = Principal(user="alice", role=Role.OWNER)


@pytest.fixture
def log(tmp_path, clock: FakeClock) -> SqliteEventLog:
    return SqliteEventLog(Database(tmp_path / "y.db"), clock)


def test_implements_protocol(log: SqliteEventLog) -> None:
    assert isinstance(log, EventLog)


def test_database_uses_wal(tmp_path) -> None:
    db = Database(tmp_path / "w.db")
    assert db.query_one("PRAGMA journal_mode")[0].lower() == "wal"


def test_append_links_a_hash_chain(log: SqliteEventLog, clock: FakeClock) -> None:
    first = log.append("journal.note", principal=ALICE, data={"n": 1}, op_id="journal.note:a", subject="jn_x")
    clock.advance(1)
    second = log.append("trial.created", principal=ALICE, data={"n": 2}, campaign="camp")
    assert (first.seq, second.seq) == (1, 2)
    assert first.prev_hash is None
    assert second.prev_hash == first.hash
    assert first.hash == first.expected_hash()
    assert log.head_seq() == 2
    assert log.verify_chain() == 2
    assert log.verify_chain(1) == 2
    stored = log.read()
    assert [e.model_dump() for e in stored] == [first.model_dump(), second.model_dump()]
    assert stored[0].principal == ALICE and stored[0].op_id == "journal.note:a"


def test_read_filters_by_kind_and_prefix(log: SqliteEventLog) -> None:
    for kind in ("trial.created", "trial.leased", "work.created", "trialx.other"):
        log.append(kind, principal=ALICE)
    assert [e.kind for e in log.read(kinds=["trial."])] == ["trial.created", "trial.leased"]
    assert [e.kind for e in log.read(kinds=["work.created", "trial.leased"])] == [
        "trial.leased",
        "work.created",
    ]
    assert [e.seq for e in log.read(since_seq=2, limit=1)] == [3]


def test_events_are_append_only(log: SqliteEventLog, tmp_path) -> None:
    log.append("journal.note", principal=ALICE, data={"text": "x"})
    raw = sqlite3.connect(tmp_path / "y.db")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        raw.execute("UPDATE events SET data = '{}'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        raw.execute("DELETE FROM events")
    raw.close()


def test_verify_chain_detects_tampering(log: SqliteEventLog, tmp_path) -> None:
    for n in range(3):
        log.append("journal.note", principal=ALICE, data={"n": n})
    raw = sqlite3.connect(tmp_path / "y.db")
    raw.execute("DROP TRIGGER events_no_update")
    raw.execute("""UPDATE events SET data = '{"n":99}' WHERE seq = 2""")
    raw.commit()
    raw.close()
    with pytest.raises(Conflict) as err:
        log.verify_chain()
    assert err.value.details["seq"] == 2


def test_failed_transaction_appends_nothing(log: SqliteEventLog, tmp_path) -> None:
    db = log._db
    with pytest.raises(RuntimeError), db.tx():
        log.append("journal.note", principal=ALICE)
        raise RuntimeError("boom")
    assert log.head_seq() == 0


def test_wait_times_out_with_head_cursor(log: SqliteEventLog) -> None:
    log.append("work.created", principal=ALICE)
    page = log.wait(0, kinds=["trial."], timeout_s=0.05)
    assert page.timed_out and page.events == [] and page.next_seq == 1


def test_a_cursor_past_the_head_is_clamped(log: SqliteEventLog) -> None:
    for _ in range(3):
        log.append("work.created", principal=ALICE)
    page = log.wait(1003, timeout_s=0)  # a cursor of another home, or a made-up number
    assert page.timed_out and page.next_seq == 3

    def later() -> None:
        time.sleep(0.1)
        log.append("trial.leased", principal=ALICE)

    thread = threading.Thread(target=later)
    thread.start()
    page = log.wait(1003, timeout_s=5)  # the next event is returned, not skipped
    thread.join()
    assert [(e.seq, e.kind) for e in page.events] == [(4, "trial.leased")] and page.next_seq == 4


def test_wait_wakes_up_on_append(log: SqliteEventLog) -> None:
    def later() -> None:
        time.sleep(0.1)
        log.append("trial.leased", principal=ALICE)

    thread = threading.Thread(target=later)
    thread.start()
    started = time.monotonic()
    page = log.wait(0, kinds=["trial."], timeout_s=5)
    thread.join()
    assert not page.timed_out
    assert [e.kind for e in page.events] == ["trial.leased"]
    assert page.next_seq == 1
    assert time.monotonic() - started < 3


def test_nested_failure_rolls_back_only_its_savepoint(log: SqliteEventLog) -> None:
    db = log._db
    with db.tx():
        log.append("journal.note", principal=ALICE, data={"n": 1})
        try:
            with db.tx():
                log.append("journal.note", principal=ALICE, data={"n": 2})
                raise ValueError("inner")
        except ValueError:
            pass
        log.append("journal.note", principal=ALICE, data={"n": 3})
    assert [e.data["n"] for e in log.read()] == [1, 3]
    assert log.verify_chain() == 2


def test_verify_chain_pages_and_names_a_missing_event(log: SqliteEventLog, tmp_path, monkeypatch) -> None:
    import nacra.control.eventlog as eventlog

    monkeypatch.setattr(eventlog, "_VERIFY_PAGE", 2)  # several pages
    for n in range(7):
        log.append("journal.note", principal=ALICE, data={"n": n})
    assert log.verify_chain() == 7
    raw = sqlite3.connect(tmp_path / "y.db")
    raw.execute("DROP TRIGGER events_no_delete")
    raw.execute("DELETE FROM events WHERE seq = 4")
    raw.commit()
    raw.close()
    with pytest.raises(Conflict) as err:
        log.verify_chain()
    assert err.value.details["seq"] == 4 and "missing" in err.value.message


def test_database_files_are_private(tmp_path, monkeypatch) -> None:
    import os
    import stat

    from nacra.control.db import Database

    old = os.umask(0o022)  # what most shells use: 0644 files by default
    try:
        db = Database(tmp_path / "private.db")
        with db.tx() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES ('k', 'v')")
        for name in ("private.db", "private.db-wal", "private.db-shm"):
            assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600, name
        db.close()
        loose = tmp_path / "loose.db"
        Database(loose).close()
        loose.chmod(0o644)  # a copy or an older install
        Database(loose).close()
        assert stat.S_IMODE(loose.stat().st_mode) == 0o600
    finally:
        os.umask(old)


# ------------------------------------------------------------------------------ read pool


def _value(db: Database) -> str | None:
    row = db.query_one("SELECT value FROM system WHERE key = 'k'")
    return None if row is None else row["value"]


def test_reads_do_not_wait_for_an_open_write_transaction(tmp_path) -> None:
    db = Database(tmp_path / "r.db")
    with db.tx() as conn:
        conn.execute("INSERT INTO system(key, value) VALUES ('k', '1')")
    holding, release = threading.Event(), threading.Event()
    seen_in_tx: list[str | None] = []

    def writer() -> None:
        with db.tx() as conn:
            conn.execute("UPDATE system SET value = '2' WHERE key = 'k'")
            seen_in_tx.append(_value(db))  # a read inside the transaction sees its own write
            holding.set()
            release.wait(10)

    w = threading.Thread(target=writer)
    w.start()
    try:
        assert holding.wait(10)
        seen: list[str | None] = []
        r = threading.Thread(target=lambda: seen.append(_value(db)))
        r.start()
        r.join(5)
        assert not r.is_alive(), "a read waited for the open write transaction"
        assert seen == ["1"]  # the last committed value
        assert not db.in_tx  # only the writer's thread is in a transaction
    finally:
        release.set()
        w.join(10)
    assert seen_in_tx == ["2"]
    assert _value(db) == "2"
    db.close()


def test_a_read_block_is_one_snapshot(tmp_path) -> None:
    db = Database(tmp_path / "s.db")
    with db.read() as conn:
        before = conn.execute("SELECT count(*) FROM system").fetchone()[0]
        t = threading.Thread(target=_insert, args=(db,))
        t.start()
        t.join(10)
        assert db.query_one("SELECT count(*) AS n FROM system")["n"] == before  # nested: same snapshot
    assert db.query_one("SELECT count(*) AS n FROM system")["n"] == before + 1
    db.close()


def _insert(db: Database) -> None:
    with db.tx() as conn:
        conn.execute("INSERT INTO system(key, value) VALUES ('k', '1')")


def test_read_connections_are_read_only_and_bounded(tmp_path) -> None:
    db = Database(tmp_path / "p.db", read_connections=2)
    with pytest.raises(sqlite3.OperationalError):
        db.query("INSERT INTO system(key, value) VALUES ('x', 'y')")
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            barrier.wait(10)
            for _ in range(20):
                db.query("SELECT * FROM events")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert not errors
    pool = db.read_pool
    assert pool["size"] == 2 and 1 <= pool["open"] <= 2 and pool["idle"] == pool["open"]
    db.close()
    assert db.read_pool["open"] == 0
    with pytest.raises(sqlite3.ProgrammingError):
        db.query("SELECT 1")


def test_no_read_pool_shares_the_write_connection(tmp_path) -> None:
    db = Database(tmp_path / "n.db", read_connections=0, synchronous="normal")
    _insert(db)
    assert _value(db) == "1"
    assert db.read_pool["open"] == 0
    assert db.query_one("PRAGMA synchronous")[0] == 1  # NORMAL on the (shared) write connection
    with pytest.raises(ValueError):
        Database(tmp_path / "bad.db", synchronous="OFF")
    db.close()


def test_read_pool_is_fair_to_waiting_threads(tmp_path) -> None:
    """Readers in a tight loop must not starve another thread that waits for a connection."""
    db = Database(tmp_path / "f.db", read_connections=2)
    stop = threading.Event()

    def hammer() -> None:
        while not stop.is_set():
            db.query("SELECT count(*) FROM events")

    hammers = [threading.Thread(target=hammer, daemon=True) for _ in range(4)]
    for t in hammers:
        t.start()
    done = threading.Event()

    def reads() -> None:
        for _ in range(50):
            db.query("SELECT 1")
        done.set()

    other = threading.Thread(target=reads, daemon=True)
    other.start()
    try:
        assert done.wait(15), "a waiting reader was starved by threads reading in a loop"
    finally:
        stop.set()
        for t in hammers:
            t.join(10)
        other.join(10)
    assert db.read_pool["open"] <= 2
    db.close()


def test_closing_wakes_threads_waiting_for_a_read_connection(tmp_path) -> None:
    db = Database(tmp_path / "c.db", read_connections=1)
    errors: list[BaseException] = []
    waiting = threading.Event()

    def waiter() -> None:
        waiting.set()
        try:
            db.query("SELECT 1")
        except BaseException as exc:
            errors.append(exc)

    with db.read():  # holds the only connection
        t = threading.Thread(target=waiter)
        t.start()
        assert waiting.wait(5)
        deadline = time.monotonic() + 5
        while not db._waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        db.close()
        t.join(5)
        assert not t.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], sqlite3.ProgrammingError)
    assert db.read_pool["open"] == 0


def test_read_pool_handover_wakes_only_the_waiter_served(tmp_path, monkeypatch) -> None:
    """r10 C06: returning a connection wakes the one waiter it is handed to, not every queued
    reader (an O(N^2) thundering herd that made per-call CPU grow with reads in flight); waiters
    are still served first come, first served."""
    from nacra.control import db as db_module

    wakeups = 0
    count_lock = threading.Lock()

    class CountingWaiter(db_module._Waiter):
        __slots__ = ()

        def __init__(self, lock: threading.Lock) -> None:
            super().__init__(lock)
            cond = self.cond
            real_wait = cond.wait

            def counting_wait(*a, **k):  # type: ignore[no-untyped-def]
                nonlocal wakeups
                result = real_wait(*a, **k)
                with count_lock:
                    wakeups += 1
                return result

            cond.wait = counting_wait  # type: ignore[method-assign]

    monkeypatch.setattr(db_module, "_Waiter", CountingWaiter)
    db = Database(tmp_path / "h.db", read_connections=1)
    n = 12
    order: list[int] = []

    def reader(i: int) -> None:
        with db.read() as conn:
            order.append(i)
            conn.execute("SELECT 1").fetchone()
            time.sleep(0.002)

    threads = []
    with db.read():  # holds the only connection; readers queue in start order
        for i in range(n):
            t = threading.Thread(target=reader, args=(i,))
            t.start()
            threads.append(t)
            deadline = time.monotonic() + 5
            while len(db._waiters) < i + 1 and time.monotonic() < deadline:
                time.sleep(0.001)
        assert len(db._waiters) == n
    for t in threads:
        t.join(10)
    db.close()
    assert order == list(range(n))  # FIFO kept
    assert wakeups <= n + 2  # one wakeup per handover (a spurious one at most), not one per waiter


def test_events_wait_refuses_unknown_kinds(env) -> None:  # type: ignore[no-untyped-def]
    """A misspelled kind or prefix would wait silently until the timeout: it is refused, naming the
    known prefixes; known kinds and prefixes are accepted as before."""
    from control_fakes import ALICE_AGENT

    from nacra.core.errors import InvalidRequest

    api = env.api(ALICE_AGENT)
    for kinds in (["trail."], ["not a kind!"], ["trial.created", "trial.comitted"], ["trial"]):
        with pytest.raises(InvalidRequest) as err:
            api.events_wait(0, kinds=kinds, timeout_s=0)
        assert err.value.details["field"] == "kinds" and "trial." in err.value.details["prefixes"]
    assert err.value.details["unknown"] == ["trial"]  # a prefix ends in '.'
    for kinds in (["trial."], ["trial.committed", "journal."], [], ["store.corrupt"]):
        assert api.events_wait(0, kinds=kinds, timeout_s=0).events is not None


def _trickle(env, count: int, every_s: float, first: int = 1) -> threading.Thread:  # type: ignore[no-untyped-def]
    """Notes ``tick <first>`` .. ``tick <first + count - 1>``, each ``every_s`` after the previous one
    (the first ``every_s`` after the start, so a call made right after it waits for it)."""
    from control_fakes import ALICE as OWNER

    def run() -> None:
        for i in range(first, first + count):
            time.sleep(every_s)
            env.api(OWNER).journal_append(f"tick {i}", env.op())

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_events_wait_linger_batches_a_trickle(env) -> None:  # type: ignore[no-untyped-def]
    """A caught-up follower under a steady stream gets one event per call without a linger, and the
    events of the window in one page with one (r4-soak-1: a ~50 Hz poll otherwise)."""
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    head = env.plane.events.head_seq()
    thread = _trickle(env, 6, 0.04, first=0)  # caught up: the call waits for tick 0
    started = time.monotonic()
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, linger_s=1.0)
    thread.join()
    assert [e.data["note"]["text"] for e in page.events] == [f"tick {i}" for i in range(6)]
    assert page.next_seq == page.events[-1].seq and not page.timed_out
    assert time.monotonic() - started < 3  # the linger ends one window after the first event
    head = env.plane.events.head_seq()
    thread = _trickle(env, 3, 0.04)
    single = api.events_wait(head, kinds=["journal."], timeout_s=5)  # linger_s=0: today's behaviour
    thread.join()
    assert len(single.events) == 1


def test_linger_reads_the_log_once_per_window(env, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """r5-soak-4: under a steady writer the linger window sleeps through the commits and reads the
    log once at its end, instead of one page read (and token check) per new event."""
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    events = env.plane.events
    reads = [0]
    real_read = events.read

    def counting_read(*args, **kwargs):  # type: ignore[no-untyped-def]
        reads[0] += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(events, "read", counting_read)
    head = events.head_seq()
    thread = _trickle(env, 11, 0.02, first=0)  # well inside the 2 s window, even on a busy machine
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, linger_s=2.0)
    thread.join()
    assert [e.data["note"]["text"] for e in page.events] == [f"tick {i}" for i in range(11)]
    # the read of what the log held (nothing), the wait's first page (a retry at most) and the
    # window's one read
    assert reads[0] <= 4, reads[0]


def test_linger_reads_early_once_the_page_could_be_full(env) -> None:  # type: ignore[no-untyped-def]
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    head = env.plane.events.head_seq()
    thread = _trickle(env, 7, 0.02, first=0)
    started = time.monotonic()
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, limit=4, linger_s=2.0)
    thread.join()
    assert len(page.events) == 4 and time.monotonic() - started < 1.5  # not the whole 2 s window


def test_a_backlog_older_than_the_linger_answers_at_once(env) -> None:  # type: ignore[no-untyped-def]
    """R6 C44, kept by R7 C20: events older than the linger window (a follower catching up after a
    pause, an agent after a context reset) come back at once, whatever linger_s says (an MCP agent's
    default 0.5 s linger delayed every catch-up page); a call that waits for its first event still
    lingers."""
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    head = env.plane.events.head_seq()
    for i in range(3):
        api.journal_append(f"note {i}", env.op())
    env.clock.advance(5)  # the notes are older than any linger window now
    started = time.monotonic()
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, linger_s=2.0)
    assert len(page.events) == 3 and time.monotonic() - started < 1.0  # no 2 s window
    assert page.next_seq == page.events[-1].seq and not page.timed_out
    thread = _trickle(env, 2, 0.05, first=0)
    started = time.monotonic()
    waited = api.events_wait(page.next_seq, kinds=["journal."], timeout_s=5, linger_s=1.0)
    thread.join()
    assert [e.data["note"]["text"] for e in waited.events] == ["tick 0", "tick 1"]  # one window
    assert time.monotonic() - started >= 1.0


def test_a_caught_up_follower_with_one_fresh_event_lingers(env) -> None:  # type: ignore[no-untyped-def]
    """r7-soak-2 / R7 C20: a caught-up follower whose next call finds one or two fresh events (the
    ones appended during its previous answer's round trip) lingers for what is left of their window
    instead of answering at once with them; before, it alternated a lingered page with an immediate
    1-2 event page (about 1.4 times round 6's call rate)."""
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    head = env.plane.events.head_seq()
    api.journal_append("fresh", env.op())  # just appended: the clock has not moved since
    thread = _trickle(env, 2, 0.2, first=0)  # more events come within the window
    started = time.monotonic()
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, linger_s=1.0)
    took = time.monotonic() - started
    thread.join()
    assert [e.data["note"]["text"] for e in page.events] == ["fresh", "tick 0", "tick 1"]
    assert 0.9 <= took < 3, took  # the window of the first event, not an answer at once
    # Part of the window has passed: the call lingers only for what is left of it.
    head = env.plane.events.head_seq()
    api.journal_append("older", env.op())
    env.clock.advance(0.7)
    started = time.monotonic()
    page = api.events_wait(head, kinds=["journal."], timeout_s=5, linger_s=1.0)
    took = time.monotonic() - started
    assert [e.data["note"]["text"] for e in page.events] == ["older"] and 0.2 <= took < 0.9, took


def test_events_wait_linger_ends_on_a_full_page_and_within_the_timeout(env) -> None:  # type: ignore[no-untyped-def]
    from control_fakes import ALICE as OWNER

    api = env.api(OWNER)
    head = env.plane.events.head_seq()
    for i in range(3):
        api.journal_append(f"note {i}", env.op())
    started = time.monotonic()
    full = api.events_wait(head, kinds=["journal."], timeout_s=5, limit=2, linger_s=2)
    assert len(full.events) == 2 and time.monotonic() - started < 1  # a full page answers at once
    started = time.monotonic()
    polled = api.events_wait(head, kinds=["journal."], timeout_s=0, linger_s=2)
    assert len(polled.events) == 3 and time.monotonic() - started < 1  # timeout_s bounds the call
    clamped = api.events_wait(polled.next_seq, kinds=["journal."], timeout_s=0, linger_s=-1)
    assert clamped.events == [] and clamped.timed_out
