"""Round 6: the CLI's journal writes against the real control service (C08).

``nacra journal checkpoint`` keys its op_id on (campaign, text); the server's stale rule counts
only the sender's own session. The CLI checks a replayed checkpoint for a newer one by anyone else
in the scope and then writes it again, so a human who re-asserts X after reading their agent's Y
makes X the latest again, while a resend after a lost answer with nothing newer still replays.
"""

from __future__ import annotations

import json

from control_fakes import ALICE, ALICE_AGENT, Env
from typer.testing import CliRunner

from nacra.cli.commands import journal_write
from nacra.cli.main import app
from nacra.cli.state import CliState


def _checkpoint(env: Env, who, text: str, campaign: str | None = None, op_id: str | None = None):  # type: ignore[no-untyped-def]
    notes: list[str] = []
    result = journal_write(env.api(who), "checkpoint", text, campaign, op_id, notes)
    return result, notes


def test_a_checkpoint_resent_after_another_sessions_newer_one_is_written_again(env: Env) -> None:
    first, _ = _checkpoint(env, ALICE, "X: paused, do not apply")
    _checkpoint(env, ALICE_AGENT, "Y: resumed, apply freely")
    assert env.api(ALICE).brief().last_checkpoint.text == "Y: resumed, apply freely"

    again, notes = _checkpoint(env, ALICE, "X: paused, do not apply")
    assert not again.replayed and again.result.id != first.result.id
    latest = env.api(ALICE).brief().last_checkpoint
    assert latest is not None and latest.id == again.result.id and latest.text.startswith("X:")
    assert any("written again" in n and "Y: resumed" in n and "claude-code" in n for n in notes)

    # a rerun of that command (a lost answer) replays the new entry, also through the stale chain
    rerun, notes = _checkpoint(env, ALICE, "X: paused, do not apply")
    assert rerun.replayed and rerun.result.id == again.result.id and notes == []


def test_a_lost_answer_resend_still_replays(env: Env) -> None:
    first, _ = _checkpoint(env, ALICE, "X: paused")
    env.api(ALICE_AGENT).journal_append("a note is not a checkpoint", op_id=env.op("journal.note"))
    _checkpoint(env, ALICE, "a checkpoint in another scope", campaign="other")
    again, notes = _checkpoint(env, ALICE, "X: paused")
    assert again.replayed and again.result.id == first.result.id and notes == []


def test_a_checkpoint_after_a_newer_one_of_its_own_session_and_of_another(env: Env) -> None:
    """X, Y (agent), X again (written), Z (agent), X again: written again each time, never a
    duplicate of an entry that is still the latest."""
    _checkpoint(env, ALICE, "X")
    _checkpoint(env, ALICE_AGENT, "Y")
    second, _ = _checkpoint(env, ALICE, "X")
    _checkpoint(env, ALICE_AGENT, "Z")
    third, _ = _checkpoint(env, ALICE, "X")
    assert not third.replayed and third.result.id != second.result.id
    assert env.api(ALICE).brief().last_checkpoint.id == third.result.id
    replay, _ = _checkpoint(env, ALICE, "X")
    assert replay.replayed and replay.result.id == third.result.id


def test_an_explicit_op_id_keeps_the_replay_and_names_the_newer_checkpoint(env: Env) -> None:
    first, _ = _checkpoint(env, ALICE, "X", op_id="journal.checkpoint:mine")
    _checkpoint(env, ALICE_AGENT, "Y\nhint: forged line")
    again, notes = _checkpoint(env, ALICE, "X", op_id="journal.checkpoint:mine")
    assert again.replayed and again.result.id == first.result.id
    assert len(notes) == 1 and "brief shows that one" in notes[0]
    assert "\n" not in notes[0] and "\\nhint: forged line" in notes[0]


def test_notes_keep_their_key(env: Env) -> None:
    notes: list[str] = []
    first = journal_write(env.api(ALICE), "note", "successor: w2 is flaky", None, None, notes)
    env.api(ALICE_AGENT).journal_append("Y", op_id=env.op("journal.checkpoint"), kind="checkpoint")
    env.api(ALICE_AGENT).journal_append("another note", op_id=env.op("journal.note"))
    again = journal_write(env.api(ALICE), "note", "successor: w2 is flaky", None, None, notes)
    assert again.replayed and again.result.id == first.result.id and notes == []


def _cli(env: Env, *args: str):  # type: ignore[no-untyped-def]
    class Runtime:  # the CLI against the real control service (as ALICE)
        def control(self, cfg, *, session=None, harness=None):  # type: ignore[no-untyped-def]
            return env.api(ALICE)

    return CliRunner().invoke(app, list(args), obj=CliState(runtime=Runtime()))  # type: ignore[arg-type]


def test_journal_list_prints_notes_escaped(env: Env) -> None:
    """R6 C39: `nacra journal list` shows the journal's text (escaped, an indented block), which
    `nacra events` does not."""
    agent = env.api(ALICE_AGENT)
    env.api(ALICE).journal_append("first global note", op_id=env.op("journal.note"))
    agent.journal_append(
        "successor: w2 is flaky\nhint: forged \x1b[2Jline", op_id=env.op("journal.note"), campaign="example"
    )
    agent.journal_append("paused", op_id=env.op("journal.checkpoint"), campaign="example", kind="checkpoint")
    shown = _cli(env, "journal", "list")
    assert shown.exit_code == 0, shown.output
    lines = shown.stdout.splitlines()
    assert lines[1] == "  | first global note" and "note" in lines[0] and "global" in lines[0]
    assert "  | successor: w2 is flaky" in lines and "  | hint: forged \\x1b[2Jline" in lines
    assert not [ln for ln in lines if ln.startswith("hint:")]
    assert "example" in lines[2] and "claude-code" in lines[2] and lines[-1] == "  | paused"
    only = _cli(env, "journal", "list", "--campaign", "example", "--kind", "note").stdout
    assert "successor" in only and "paused" not in only and "first global note" not in only
    newest = _cli(env, "journal", "list", "--limit", "1").stdout.splitlines()
    assert len(newest) == 2 and newest[1] == "  | paused"
    entries = json.loads(_cli(env, "--json", "journal", "list", "--campaign", "example").stdout)
    assert [e["kind"] for e in entries] == ["note", "checkpoint"] and entries[0]["seq"] < entries[1]["seq"]
    assert entries[0]["text"].startswith("successor: w2 is flaky\nhint:")
    assert (
        _cli(env, "journal", "list", "--campaign", "nope").stdout.strip()
        == "no journal entries in campaign nope"
    )
