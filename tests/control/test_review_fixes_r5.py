"""Round-5 review fixes of the control plane: journal replays (C08) and the CLI's key after a stale
result (C15)."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, ALICE_AGENT_2, BOB, Env, spec

from nacra.cli.commands import fresh_op
from nacra.core.errors import OpIdReused

# ================================================================ C08 journal entries repeated later


def _checkpoint(env: Env, text: str, campaign: str | None = None):  # type: ignore[no-untyped-def]
    """``nacra journal checkpoint TEXT``: the CLI keys the op_id on (campaign, text)."""
    svc = env.api(ALICE)
    return fresh_op(
        svc,
        None,
        "journal.checkpoint",
        (campaign, text),
        lambda key: svc.journal_append(text, op_id=key, campaign=campaign, kind="checkpoint"),
    )


def test_a_checkpoint_revert_after_a_newer_checkpoint_writes_a_new_entry(env: Env) -> None:
    """R5-NC-2: checkpoint A, B, then A again under A's op_id is stale (a newer checkpoint of the
    same author and scope was written since), not a replay of the first A."""
    svc = env.api(ALICE)
    first = svc.journal_append("state A", "journal.checkpoint:a", kind="checkpoint").result
    second = svc.journal_append("state B", "journal.checkpoint:b", kind="checkpoint").result
    with pytest.raises(OpIdReused) as info:
        svc.journal_append("state A", "journal.checkpoint:a", kind="checkpoint")
    assert info.value.details["stale"] == (
        f"alice wrote a newer checkpoint (seq {second.seq}) in the global journal since"
    )
    assert info.value.details["stale_result_id"] == first.id  # the CLI keys its next op_id after it


def test_journal_checkpoint_a_b_a_is_the_latest_in_brief(env: Env) -> None:
    """The CLI's fresh_op sends the stale A again under a fresh op_id: a new entry, the latest."""
    first = _checkpoint(env, "state A (paused, do not apply)")
    _checkpoint(env, "state B (resumed, apply freely)")
    again = _checkpoint(env, "state A (paused, do not apply)")
    assert not again.replayed and again.result.id != first.result.id
    latest = env.api(ALICE).brief().last_checkpoint
    assert latest is not None and latest.id == again.result.id
    # rerun after a lost answer: nothing newer, so the CLI replays the new entry (no third A)
    rerun = _checkpoint(env, "state A (paused, do not apply)")
    assert rerun.replayed and rerun.result.id == again.result.id


def test_a_journal_retry_without_newer_entries_replays(env: Env) -> None:
    """A resend after a lost answer replays; entries of other users or other scopes do not count."""
    svc = env.api(ALICE)
    first = svc.journal_append("note A", "journal.note:a", campaign="camp").result
    env.api(BOB).journal_append("bob's note", "journal.note:bob")  # another user, global scope
    svc.journal_append("elsewhere", "journal.note:g")  # alice, but the global journal
    again = svc.journal_append("note A", "journal.note:a", campaign="camp")
    assert again.replayed and again.result.id == first.id


def test_a_note_repeated_after_the_same_sessions_newer_note_is_a_new_note(env: Env) -> None:
    """Notes count too: a note repeated after the same session's newer note is new."""
    svc = env.api(ALICE_AGENT)
    svc.journal_append("watching", "journal.note:w", campaign="camp")
    svc.journal_append("paused", "journal.note:p", campaign="camp")
    with pytest.raises(OpIdReused) as info:
        svc.journal_append("watching", "journal.note:w", campaign="camp")
    stale = info.value.details["stale"]
    assert stale.startswith(f"{ALICE_AGENT.label} wrote a newer note") and "campaign 'camp'" in stale


def test_a_lost_answer_resend_replays_though_another_session_of_the_user_wrote_since(env: Env) -> None:
    """R5 review: the stale rule counted entries of every session of the user, so the resend of a
    checkpoint whose answer was lost was stale after another session's newer checkpoint, and the new
    op_id it then took wrote the old checkpoint again, after (and hiding) the other session's."""
    s1, s2 = env.api(ALICE_AGENT), env.api(ALICE_AGENT_2)
    first = s1.journal_append("state A", "journal.checkpoint:a", kind="checkpoint").result  # answer lost
    newer = s2.journal_append("state C", "journal.checkpoint:c", kind="checkpoint").result
    s2.journal_append("a note", "journal.note:n")
    again = s1.journal_append("state A", "journal.checkpoint:a", kind="checkpoint")
    assert again.replayed and again.result.id == first.id
    latest = s1.brief().last_checkpoint
    assert latest is not None and latest.id == newer.id


def test_a_checkpoint_resend_replays_after_the_same_sessions_note(env: Env) -> None:
    """Only a newer entry of the same kind counts: a note written since does not change the latest
    checkpoint, so the checkpoint's resend replays (no second copy of it)."""
    svc = env.api(ALICE_AGENT)
    first = svc.journal_append("state A", "journal.checkpoint:a", kind="checkpoint").result
    svc.journal_append("a note", "journal.note:n")
    again = svc.journal_append("state A", "journal.checkpoint:a", kind="checkpoint")
    assert again.replayed and again.result.id == first.id


# ===================================================== C15 the key after a stale plan of the window


def _dry_run(env: Env, window: str = "w1"):  # type: ignore[no-untyped-def]
    """``nacra campaign apply FILE``: the CLI keys the dry run on (spec hash, plan window)."""
    svc, s = env.api(ALICE), spec("camp", k=1)
    return fresh_op(
        svc,
        None,
        "campaign.plan",
        (s.spec_hash(), window),
        lambda key: svc.campaign_apply(s, op_id=key, dry_run=True),
    )


def test_three_dry_runs_after_an_apply_give_one_plan(env: Env) -> None:
    """R5-NC-4: once the window's plan was applied, each dry run keyed on the event seq (which the
    dry run itself moves) made a new plan; the key after the stale plan's id replays one."""
    env.task("t1")
    first = _dry_run(env).result
    env.control("camp", ALICE)
    env.api(ALICE).campaign_apply(None, env.op(), dry_run=False, plan_id=first.id)
    runs = [_dry_run(env) for _ in range(3)]
    assert len({r.result.id for r in runs}) == 1 and runs[0].result.id != first.id
    assert [r.replayed for r in runs] == [False, True, True]
    assert len(env.plane.repo.plans("camp")) == 2


def test_a_stale_dry_run_names_its_plan_as_the_stale_result(env: Env) -> None:
    env.task("t1")
    svc, s = env.api(ALICE), spec("camp", k=1)
    plan = svc.campaign_apply(s, "campaign.plan:w", dry_run=True).result
    env.control("camp", ALICE)
    svc.campaign_apply(None, env.op(), dry_run=False, plan_id=plan.id)
    with pytest.raises(OpIdReused) as info:
        svc.campaign_apply(s, "campaign.plan:w", dry_run=True)
    assert info.value.details["stale_result_id"] == plan.id
    assert "stale_result_id" in info.value.details["fix"]
