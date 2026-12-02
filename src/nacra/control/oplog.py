"""op_id ledger (implements :class:`~nacra.core.interfaces.OpLedger`).

The key is ``(user, op_id)``: op_ids are scoped to the human user, so the same op_id from two users is
two operations. The request digest covers the operation, its arguments and the caller's agent session
(see :meth:`ControlService._mutate <nacra.control.service.ControlService>`). A repeat with the same
digest replays the stored response; a different digest (other arguments, or another session of the
same user) raises :class:`~nacra.core.errors.OpIdReused`. Each entry also keeps who sent it (the
agent session, ``None`` for a human's own token) and the digest of the request without the session,
so the error says when the op_id came from another session of the user for the same request
(``reason: other_session``) rather than from other arguments. The scope stays per user (a safe
default: a per-session scope would change replay for named sessions). Entries are pruned after the
retention period.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from nacra.control.db import Database, dumps, loads
from nacra.core.clock import Clock, format_ts
from nacra.core.errors import OpIdReused

__all__ = ["SqliteOpLedger"]

_SENT = "_sent"  # key of the stored response that records who sent the request (never returned)
_RETRY = (
    "if you are retrying after a restart, read brief or events_wait to see whether the first call took effect"
)


def _reused(
    op_id: str, sent: Mapping[str, Any] | None, args_digest: str | None, session: str | None
) -> OpIdReused:
    """``OpIdReused`` that says what differs: the same request from another session of the user
    (``reason: other_session``; ``other_session`` is that session, ``None`` for the user's own
    token) or other arguments (``reason: other_arguments``); an entry recorded before the sender
    was kept says either."""
    if sent is None or args_digest is None:
        return OpIdReused(
            op_id,
            f"op_id {op_id!r} was already used by your user for a different request (other arguments, "
            "or another agent session)",
            fix="derive the op_id from this request's own inputs and your agent session (CLI: pass "
            f"--op-id <new>); {_RETRY}",
        )
    other = sent.get("session")
    if sent.get("args") == args_digest and other != session:
        who = (
            f"another agent session of your user ({other})"
            if other
            else "your user's own token (no agent session)"
        )
        return OpIdReused(
            op_id,
            f"op_id {op_id!r} was already used by {who} for the same request; op_ids are scoped to the "
            "user, not to the session, so its result is not this session's to replay",
            reason="other_session",
            other_session=other,
            fix="include your agent session in the op_id (several agents of one user derive different "
            "op_ids for the same request), or with the CLI pass --op-id <new>",
        )
    return OpIdReused(
        op_id,
        f"op_id {op_id!r} was already used by your user for a different request (other arguments)",
        reason="other_arguments",
        fix=f"derive the op_id from this request's own inputs (CLI: pass --op-id <new>); {_RETRY}",
    )


class SqliteOpLedger:
    def __init__(self, db: Database, clock: Clock) -> None:
        self._db = db
        self._clock = clock

    def lookup(
        self,
        user: str,
        op_id: str,
        request_digest: str,
        *,
        args_digest: str | None = None,
        session: str | None = None,
    ) -> dict[str, Any] | None:
        """The stored response of ``(user, op_id)`` or ``None``; ``OpIdReused`` on a digest mismatch.
        ``args_digest`` (the request without the session) and ``session`` (the caller's agent
        session) let the error say whether another session of the user sent the same request."""
        row = self._db.query_one(
            "SELECT digest, response, seq FROM ops WHERE user = ? AND op_id = ?", [user, op_id]
        )
        if row is None:
            return None
        response = loads(row["response"])
        sent = response.pop(_SENT, None) if isinstance(response, dict) else None
        if row["digest"] != request_digest:
            raise _reused(op_id, sent if isinstance(sent, dict) else None, args_digest, session)
        return dict(response) if isinstance(response, dict) else {"result": response}

    def record(
        self,
        user: str,
        op_id: str,
        request_digest: str,
        response: Mapping[str, Any],
        seq: int | None,
        *,
        args_digest: str | None = None,
        session: str | None = None,
        replace: bool = False,
    ) -> None:
        """Record the response of ``(user, op_id)``. ``replace``: an entry already recorded for it
        is overwritten (a lease poll whose earlier grant no longer holds records its new one,
        :meth:`ControlService.lease_trial <nacra.control.service.ControlService.lease_trial>`);
        else a second record of the same op_id is an error."""
        stored = dict(response)
        if args_digest is not None:
            stored[_SENT] = {"session": session, "args": args_digest}
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        with self._db.tx() as conn:
            conn.execute(
                f"{verb} INTO ops(user, op_id, digest, response, seq, created_at) VALUES (?,?,?,?,?,?)",
                (user, op_id, request_digest, dumps(stored), seq, format_ts(self._clock.now())),
            )

    def prune(self, older_than: datetime) -> int:
        with self._db.tx() as conn:
            cur = conn.execute("DELETE FROM ops WHERE created_at < ?", (format_ts(older_than),))
            return int(cur.rowcount or 0)
