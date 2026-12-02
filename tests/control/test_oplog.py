"""op_id dedupe: replays, reuse with another body, per-user scope, warnings, retention."""

from __future__ import annotations

from datetime import timedelta

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB, Env

from nacra.control.db import Database
from nacra.control.oplog import SqliteOpLedger
from nacra.core.clock import FakeClock
from nacra.core.errors import InvalidRequest, NotFound, OpIdReused
from nacra.core.ids import make_op_id
from nacra.core.interfaces import OpLedger
from nacra.core.models import Role


def test_ledger_protocol_and_prune(tmp_path, clock: FakeClock) -> None:
    ledger = SqliteOpLedger(Database(tmp_path / "o.db"), clock)
    assert isinstance(ledger, OpLedger)
    ledger.record("alice", "x.y:1", "d1", {"result": 1}, 5)
    assert ledger.lookup("alice", "x.y:1", "d1") == {"result": 1}
    assert ledger.lookup("bob", "x.y:1", "d1") is None
    with pytest.raises(OpIdReused):
        ledger.lookup("alice", "x.y:1", "d2")
    clock.advance(15 * 86400)
    assert ledger.prune(clock.now() - timedelta(days=14)) == 1
    assert ledger.lookup("alice", "x.y:1", "d1") is None


def test_same_op_id_and_body_replays_without_a_new_event(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    op_id = make_op_id("journal.note", "first note")
    first = api.journal_append("first note", op_id)
    head = env.plane.events.head_seq()
    again = api.journal_append("first note", op_id)
    assert not first.replayed and again.replayed
    assert again.result == first.result and again.seq == first.seq
    assert env.plane.events.head_seq() == head


def test_same_op_id_with_another_body_is_refused(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    api.journal_append("one", "journal.note:k1")
    with pytest.raises(OpIdReused) as err:
        api.journal_append("two", "journal.note:k1")
    assert err.value.details["op_id"] == "journal.note:k1"


def test_op_ids_are_scoped_per_user(env: Env) -> None:
    mine = env.api(ALICE_AGENT).decision_propose("use X", "decision.propose:same")
    theirs = env.api(BOB).decision_propose("use Y", "decision.propose:same")
    assert not theirs.replayed and theirs.result.id != mine.result.id
    # Agent sessions of the same user share the user's ledger, but a colliding op_id from another
    # session is refused rather than handed the first session's result.
    agent2 = ALICE_AGENT.model_copy(update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E"})
    with pytest.raises(OpIdReused) as err:
        env.api(agent2).decision_propose("use X", "decision.propose:same")
    assert "another agent session" in err.value.message and err.value.details["fix"]
    assert env.api(ALICE_AGENT).decision_propose("use X", "decision.propose:same").replayed


def test_op_id_without_intent_warns_and_malformed_is_rejected(env: Env) -> None:
    result = env.api(ALICE_AGENT).journal_append("note", "abc123")
    assert result.warnings and "intent" in result.warnings[0]
    with pytest.raises(InvalidRequest):
        env.api(ALICE_AGENT).journal_append("note", "bad op id with spaces")
    with pytest.raises(InvalidRequest):
        env.api(ALICE_AGENT).journal_append("note", "")


def test_failed_mutation_is_not_recorded(env: Env) -> None:
    api = env.api(ALICE)
    with pytest.raises(NotFound):
        api.decision_ratify("D-1", "decision.ratify:1")
    env.api(ALICE_AGENT).decision_propose("x", env.op())
    assert api.decision_ratify("D-1", "decision.ratify:1").result.state.value == "ratified"


def test_token_replay_never_returns_the_secret(env: Env) -> None:
    api = env.api(ALICE)
    first = api.token_create(Role.CONTROLLER, "token.create:planner", agent="planner", harness="claude-code")
    again = api.token_create(Role.CONTROLLER, "token.create:planner", agent="planner", harness="claude-code")
    assert first.result.token and first.result.token.startswith("yhr_")
    assert again.replayed and again.result.token is None
    assert again.result.info == first.result.info
    stored = env.plane.db.query("SELECT response FROM ops")
    assert all(first.result.token not in row["response"] for row in stored)
    assert all(first.result.token not in e.model_dump_json() for e in env.plane.events.read(0, limit=10000))
