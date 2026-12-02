"""Agent sessions belong to tokens.

An agent session (``Principal.agent_session``) decides lease ownership (``same_holder``) and op_id
replays, so a token must not act under another token's session:

* every token's own default session is ``ses_<ULID of the token id>``: an agent sub-token always acts as
  it unless ``X-Nacra-Session`` names another, and the MCP endpoint and the ``nacra mcp`` shim use it
  for any token, so an agent that reconnects with the same token keeps its leases and op_ids;
* the default session of a token is that token's alone;
* any other session id is bound to the first token that presents it (table ``agent_sessions``) and is
  refused with every other token.

A refusal is ``PolicyDenied(rule="core.session.token")``.

An agent session that calls with a human's own token (not an agent sub-token: over ``/mcp``, or with
``X-Nacra-Session`` on ``/v1``) is recorded in ``human_token_use`` (:func:`note_human_token_use`), so
``brief`` tells the token's user, not only that session.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime

from nacra.control.db import Database
from nacra.core.clock import format_ts, parse_ts
from nacra.core.errors import NacraError, PolicyDenied
from nacra.core.ids import default_session_id
from nacra.core.models import Principal, Role, TokenInfo

__all__ = ["HUMAN_TOKEN_USE_EVERY_S", "SESSION_RULE", "bind_session", "note_human_token_use"]

SESSION_RULE = "core.session.token"
HUMAN_TOKEN_USE_EVERY_S = 60.0
"""A session's use of a human token is written at most this often (``human_token_use.last_seen``)."""
RECORD_VIEWER_HUMAN_TOKEN_USE = False
"""Whether an agent session's calls with a human's own *viewer* token are recorded (and so named in
``brief``). Safe default ``False`` (round 9, C29): a viewer token only reads, so it raised a week-long
``error`` item for nothing; tokens of every other role are recorded on every call, read-only ones
included (pending owner decision)."""

log = logging.getLogger("nacra.control")


def _refuse(session: str) -> PolicyDenied:
    return PolicyDenied(
        SESSION_RULE,
        "omit X-Nacra-Session (your token's own session is used), or name a new ses_<ULID> of your own",
        f"agent session {session} belongs to another token",
        session=session,
    )


def bind_session(db: Database, principal: Principal, now: datetime) -> None:
    """Refuse ``principal`` if its agent session belongs to another token; bind a new one to its token."""
    session, token_id = principal.agent_session, principal.token_id
    if session is None or token_id is None:
        return
    if session == default_session_id(token_id):
        return
    other = "tok_" + session.removeprefix("ses_")
    if db.query_one("SELECT 1 FROM tokens WHERE id = ?", [other]) is not None:
        raise _refuse(session)  # another token's own default session
    row = db.query_one("SELECT token_id FROM agent_sessions WHERE session = ?", [session])
    if row is None:
        with db.tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO agent_sessions(session, token_id, user, first_seen) VALUES (?,?,?,?)",
                (session, token_id, principal.user, format_ts(now)),
            )
        row = db.query_one("SELECT token_id FROM agent_sessions WHERE session = ?", [session])
    if row is None or row["token_id"] != token_id:
        raise _refuse(session)


def note_human_token_use(db: Database, info: TokenInfo, principal: Principal, now: datetime) -> None:
    """Record that ``principal``, an agent session, called with ``info``, a human's own token (no
    parent, no agent label): ``brief`` names such sessions to the token's user. Written at most every
    :data:`HUMAN_TOKEN_USE_EVERY_S` per (token, session); the record is a notice only, so a failed write
    is logged and never refuses the call. A call whose principal is a viewer is not recorded: such a
    token can only read, inside MCP or out (round 9, C29). Read-only calls by a token of another role
    are recorded (the owner decision is pending; that token could act outside MCP, so recording them
    is the safe default: :data:`RECORD_VIEWER_HUMAN_TOKEN_USE` and this check are where to change it)."""
    session = principal.agent_session
    if session is None or info.parent is not None or info.agent is not None:
        return
    if principal.role is Role.VIEWER and not RECORD_VIEWER_HUMAN_TOKEN_USE:
        return
    try:
        row = db.query_one(
            "SELECT last_seen FROM human_token_use WHERE token_id = ? AND session = ?", [info.id, session]
        )
        if row is not None and (now - parse_ts(row["last_seen"])).total_seconds() < HUMAN_TOKEN_USE_EVERY_S:
            return
        stamp = format_ts(now)
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO human_token_use(token_id, session, user, harness, first_seen, last_seen)"
                " VALUES (?,?,?,?,?,?) ON CONFLICT(token_id, session) DO UPDATE SET"
                " last_seen = excluded.last_seen, harness = COALESCE(excluded.harness, harness)",
                (info.id, session, info.user, principal.harness, stamp, stamp),
            )
    except (sqlite3.Error, NacraError, OSError) as exc:
        log.warning("could not record that %s used the human token %s: %s", session, info.id, exc)
