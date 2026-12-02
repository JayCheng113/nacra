"""Round 6 (C22): a dry run with ``reuse`` returns the caller's newest plan of the spec while it
holds, so the CLI's dry run and the ``--apply`` after it use the reviewed plan across a plan-window
boundary; once that plan no longer holds, a new one is made and a warning says why (none once it
was applied: round 7, C31)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from control_fakes import ALICE, ALICE_AGENT, Env, spec
from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.cli.state import CliState


def _dry(env: Env, who=ALICE, s=None):  # type: ignore[no-untyped-def]
    return env.api(who).campaign_apply(s or spec(), env.op("campaign.plan"), dry_run=True, reuse=True)


def test_dry_run_reuse_returns_the_newest_unexpired_plan(env: Env) -> None:
    env.task("t1")
    first = _dry(env)
    assert first.seq is not None and first.warnings == []
    head = env.plane.events.head_seq()
    again = _dry(env)  # another op_id (another plan window), the same spec: the same plan, no event
    assert again.result.id == first.result.id and again.seq is None and not again.replayed
    assert env.plane.events.head_seq() == head
    # without reuse a dry run plans anew, as before
    fresh = env.api(ALICE).campaign_apply(spec(), env.op("campaign.plan"), dry_run=True)
    assert fresh.result.id != first.result.id
    assert _dry(env).result.id == fresh.result.id  # the newest one counts
    # another session's plan is not this caller's
    theirs = _dry(env, ALICE_AGENT)
    assert theirs.result.id not in (first.result.id, fresh.result.id) and theirs.warnings == []
    # a spec with another hash has plans of its own
    other = _dry(env, s=spec(k=3))
    assert other.result.id not in (first.result.id, fresh.result.id)


def test_a_plan_that_no_longer_holds_is_not_reused_and_the_warning_says_why(env: Env) -> None:
    env.task("t1")
    first = _dry(env)
    env.clock.advance(env.plane.config.limits.plan_ttl_s + 1)
    expired = _dry(env)
    assert expired.result.id != first.result.id
    assert len(expired.warnings) == 1 and f"the plan {first.result.id}" in expired.warnings[0]
    assert "not reused (it expired at" in expired.warnings[0] and expired.result.id in expired.warnings[0]
    env.task("t1", **{"instruction.md": "Write hello.txt twice\n"})  # the task moved
    moved = _dry(env)
    assert moved.result.id != expired.result.id and "moved since the plan was made" in moved.warnings[0]
    api = env.api(ALICE)
    lease = api.controller_acquire("camp", env.op("controller.acquire")).result
    api.campaign_apply(spec(), env.op("campaign.apply"), dry_run=False, plan_id=moved.result.id)
    api.controller_release("camp", lease.id, env.op("controller.release"))
    after = _dry(env)  # an applied plan is consumed: a new one, and no warning (round 7, C31)
    assert after.result.id != moved.result.id and after.warnings == []


def _cli(env: Env, *args: str) -> tuple[int, str, str]:
    class Runtime:  # the CLI against the real control service (as ALICE)
        def control(self, cfg, *, session=None, harness=None):  # type: ignore[no-untyped-def]
            return env.api(ALICE)

    result = CliRunner().invoke(app, list(args), obj=CliState(runtime=Runtime()))  # type: ignore[arg-type]
    return result.exit_code, result.stdout, result.stderr


def test_apply_after_a_window_boundary_uses_the_dry_runs_plan(
    env: Env, config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    env.task("t1")
    file = tmp_path / "camp.yaml"
    file.write_text(yaml.safe_dump(spec().model_dump(mode="json", exclude_defaults=True)))
    ttl = config.limits.plan_ttl_s
    now = [datetime.fromtimestamp(ttl * 2_950_000 - 2, UTC)]  # 2 s before a plan-window boundary
    monkeypatch.setattr("nacra.cli.commands.utcnow", lambda: now[0])
    code, out, err = _cli(env, "campaign", "apply", str(file))
    assert code == 0, err
    plan_id = re.search(r"^plan (pl_\w+)", out, re.M).group(1)  # type: ignore[union-attr]
    now[0] += timedelta(seconds=8)  # the review took 8 s: the --apply is in the next window
    code, out, err = _cli(env, "campaign", "apply", str(file), "--apply")
    assert code == 0, err
    assert f"using plan {plan_id} from the dry run" in err and "warning" not in err
    assert f"applied plan {plan_id}:" in out
    # a dry run once that plan was applied plans anew, with no warning about the consumed plan
    code, out, err = _cli(env, "campaign", "apply", str(file))
    assert code == 0 and plan_id not in err and "warning" not in err, err


def test_calls_that_change_nothing_append_no_event_as_agents_md_says(env: Env) -> None:
    """Round 6 review: AGENTS.md said every mutation path appends exactly one event, but a dry run
    that returns an existing plan (with reuse, or given its plan_id) changes nothing and appends
    none (seq null), as a workspace commit an earlier request already landed does. The rule now
    names them."""
    env.task("t1")
    first = _dry(env)
    head = env.plane.events.head_seq()
    assert _dry(env).seq is None
    by_id = env.api(ALICE).campaign_apply(spec(), env.op("campaign.plan"), plan_id=first.result.id)
    assert by_id.seq is None and by_id.result.id == first.result.id
    assert env.plane.events.head_seq() == head
    rule = " ".join((Path(__file__).parents[2] / "AGENTS.md").read_text(encoding="utf-8").split())
    at = rule.index("Every mutation path appends exactly one event")
    said = rule[at : at + 700]
    assert "appends no event" in said and "`reuse`" in said and "`plan_id`" in said
    assert "already landed" in said and "Never update a projection without its event" in said


def test_no_reuse_warning_after_an_applied_plan(env: Env) -> None:
    """Round 7 (C31): after the caller's newest plan of the spec was applied, a dry run plans anew
    without a warning (the applied plan is consumed; nobody expected it to be reused), and so does
    every dry run after it. A plan passed over unapplied still warns, in words that hold for a dry
    run and for the dry run of an --apply alike."""
    env.task("t1")
    first = _dry(env)
    api = env.api(ALICE)
    lease = api.controller_acquire("camp", env.op("controller.acquire")).result
    api.campaign_apply(spec(), env.op("campaign.apply"), dry_run=False, plan_id=first.result.id)
    api.controller_release("camp", lease.id, env.op("controller.release"))
    after = _dry(env)
    assert after.result.id != first.result.id and after.warnings == []
    assert _dry(env).warnings == []  # the next one reuses that new plan, silently
    env.clock.advance(env.plane.config.limits.plan_ttl_s + 1)
    expired = _dry(env)
    assert len(expired.warnings) == 1
    assert expired.warnings[0].endswith(f"; a new plan, {expired.result.id}, was made instead")
    assert "this dry run" not in expired.warnings[0]


def test_apply_does_not_call_itself_a_dry_run(env: Env, tmp_path: Path) -> None:
    """Round 7 (C31, R7-T7): `campaign apply --apply` after a dry run and a task edit makes and
    applies a new plan; its warning names the plan passed over and the new one without calling the
    apply 'this dry run'."""
    env.task("t1")
    file = tmp_path / "camp.yaml"
    file.write_text(yaml.safe_dump(spec().model_dump(mode="json", exclude_defaults=True)))
    code, out, err = _cli(env, "campaign", "apply", str(file))
    assert code == 0, err
    reviewed = re.search(r"^plan (pl_\w+)", out, re.M).group(1)  # type: ignore[union-attr]
    env.task("t1", **{"instruction.md": "Write hello.txt twice\n"})  # the task moved
    code, out, err = _cli(env, "campaign", "apply", str(file), "--apply")
    assert code == 0, err
    applied = re.search(r"^applied plan (pl_\w+):", out, re.M).group(1)  # type: ignore[union-attr]
    assert applied != reviewed
    assert f"the plan {reviewed} of your dry run" in err and f"a new plan, {applied}, was made instead" in err
    assert "this dry run" not in err
