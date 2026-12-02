"""Append-only, hash-chained event log on SQLite (implements :class:`~nacra.core.interfaces.EventLog`).

Every event links to its predecessor: ``hash = event_hash(seq, kind, ts, op_id, principal, subject,
campaign, data, prev_hash)`` (BLAKE3 over canonical JSON), and ``prev_hash`` is ``None`` only for
``seq = 1``. Appends join the caller's transaction, and the projector applies each event to the
projection tables inside that same transaction, so the log and the projections never disagree.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from nacra.control.db import Database, dumps
from nacra.core.api import EventPage
from nacra.core.clock import Clock, format_ts, parse_ts
from nacra.core.errors import Conflict, InvalidRequest
from nacra.core.events import kind_matches
from nacra.core.ids import canonical_json
from nacra.core.models import Event, Principal, event_hash

__all__ = ["SqliteEventLog", "event_from_row"]

ApplyHook = Callable[[sqlite3.Connection, Event], None]
_VERIFY_PAGE = 1000


def event_from_row(row: sqlite3.Row) -> Event:
    return Event(
        seq=row["seq"],
        kind=row["kind"],
        ts=parse_ts(row["ts"]),
        op_id=row["op_id"],
        principal=Principal.model_validate_json(row["principal"]),
        subject=row["subject"],
        campaign=row["campaign"],
        data=json.loads(row["data"]),
        prev_hash=row["prev_hash"],
        hash=row["hash"],
    )


def _kind_sql(kinds: Sequence[str]) -> tuple[str, list[Any]]:
    """SQL filter equivalent to :func:`nacra.core.events.kind_matches`."""
    if not kinds:
        return "", []
    parts: list[str] = []
    params: list[Any] = []
    for pattern in kinds:
        if pattern.endswith("."):
            parts.append("substr(kind, 1, ?) = ?")
            params += [len(pattern), pattern]
        else:
            parts.append("kind = ?")
            params.append(pattern)
    return " AND (" + " OR ".join(parts) + ")", params


class SqliteEventLog:
    """The event log of one :class:`Database`."""

    def __init__(self, db: Database, clock: Clock, apply: ApplyHook | None = None) -> None:
        self._db = db
        self._clock = clock
        self._apply = apply

    def set_apply_hook(self, apply: ApplyHook | None) -> None:
        self._apply = apply

    # ------------------------------------------------------------------------------ append

    def append(
        self,
        kind: str,
        *,
        principal: Principal,
        data: Mapping[str, Any] | None = None,
        op_id: str | None = None,
        subject: str | None = None,
        campaign: str | None = None,
    ) -> Event:
        # Normalize the payload to plain JSON so the stored text re-hashes identically.
        payload: dict[str, Any] = json.loads(canonical_json(dict(data or {})))
        with self._db.tx() as conn:
            last = conn.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            seq = 1 if last is None else int(last["seq"]) + 1
            prev_hash = None if last is None else str(last["hash"])
            ts = parse_ts(format_ts(self._clock.now()))
            try:
                event = Event(
                    seq=seq,
                    kind=kind,
                    ts=ts,
                    op_id=op_id,
                    principal=principal,
                    subject=subject,
                    campaign=campaign,
                    data=payload,
                    prev_hash=prev_hash,
                    hash=event_hash(
                        seq=seq,
                        kind=kind,
                        ts=ts,
                        op_id=op_id,
                        principal=principal,
                        subject=subject,
                        campaign=campaign,
                        data=payload,
                        prev_hash=prev_hash,
                    ),
                )
            except ValueError as exc:
                raise InvalidRequest(f"bad event {kind!r}: {exc}") from exc
            conn.execute(
                "INSERT INTO events(seq, kind, ts, op_id, principal, user, subject, campaign, data,"
                " prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    seq,
                    kind,
                    format_ts(ts),
                    op_id,
                    dumps(principal.model_dump(mode="json")),
                    principal.user,
                    subject,
                    campaign,
                    dumps(payload),
                    prev_hash,
                    event.hash,
                ),
            )
            if self._apply is not None:
                self._apply(conn, event)
            self._db.mark_appended()
        return event

    # ------------------------------------------------------------------------------ reads

    def read(self, since_seq: int = 0, kinds: Sequence[str] = (), limit: int = 500) -> list[Event]:
        where, params = _kind_sql(list(kinds))
        rows = self._db.query(
            f"SELECT * FROM events WHERE seq > ?{where} ORDER BY seq LIMIT ?",  # noqa: S608 (static parts)
            [since_seq, *params, max(1, int(limit))],
        )
        return [event_from_row(r) for r in rows]

    def head_seq(self) -> int:
        row = self._db.query_one("SELECT COALESCE(MAX(seq), 0) AS head FROM events")
        return int(row["head"]) if row else 0

    def get(self, seq: int) -> Event | None:
        row = self._db.query_one("SELECT * FROM events WHERE seq = ?", [seq])
        return event_from_row(row) if row else None

    def wait(
        self, since_seq: int, kinds: Sequence[str] = (), timeout_s: float = 30, limit: int = 500
    ) -> EventPage:
        """Long-poll. ``next_seq`` is the seq of the last returned event; on a timeout it is the head
        seq that was scanned (no matching event exists up to it). A ``since_seq`` past the head (a
        cursor of another home, or a made-up number) is treated as the head, so the events appended
        next are returned and a cursor never moves past events it did not see."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            generation = self._db.generation
            with self._db.read():
                head = self.head_seq()
                since_seq = min(since_seq, head)
                events = self.read(since_seq, kinds, limit)
            if events:
                return EventPage(events=events, next_seq=events[-1].seq, timed_out=False)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._db.closing:  # a shutdown answers open long-polls at once
                return EventPage(events=[], next_seq=head, timed_out=True)
            # Re-check at least once a second so writes from another process are noticed too.
            self._db.wait_changed(generation, min(remaining, 1.0))

    # ------------------------------------------------------------------------------ audit

    def verify_chain(self, since_seq: int = 0) -> int:
        """Recompute every hash after ``since_seq``; raise ``Conflict`` at the first broken link."""
        prev_hash: str | None = None
        if since_seq > 0:
            prev = self.get(since_seq)
            if prev is None:
                raise Conflict(
                    f"event {since_seq} does not exist", current=self.head_seq(), expected=since_seq
                )
            prev_hash = prev.hash
        last = since_seq
        while True:
            # Pages, so a long log never holds the database lock for the whole scan.
            with self._db.read() as conn:
                rows = conn.execute(
                    "SELECT * FROM events WHERE seq > ? ORDER BY seq LIMIT ?", (last, _VERIFY_PAGE)
                ).fetchall()
            if not rows:
                return last
            for row in rows:
                event = event_from_row(row)
                if event.seq != last + 1:
                    raise Conflict(
                        f"gap in the event log: event {last + 1} is missing (next is {event.seq})",
                        seq=last + 1,
                    )
                if event.prev_hash != prev_hash:
                    raise Conflict(
                        f"event {event.seq} does not link to its predecessor",
                        seq=event.seq,
                        current=event.prev_hash,
                        expected=prev_hash,
                    )
                expected = event.expected_hash()
                if event.hash != expected:
                    raise Conflict(
                        f"event {event.seq} was modified",
                        seq=event.seq,
                        current=event.hash,
                        expected=expected,
                    )
                prev_hash = event.hash
                last = event.seq

    def matches(self, event: Event, kinds: Sequence[str]) -> bool:
        return kind_matches(event.kind, tuple(kinds))
