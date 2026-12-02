"""CLI regression tests for round 4 of authorization and plans: policy and account reverts (C01),
owner-class refusals on --apply (C04), policy show and ignored files on sync (C11) and op_ids that
collide with another session of the same user (C21)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nacra.core.errors import Conflict, OpIdReused, PolicyDenied
from nacra.core.ids import digest_json
from nacra.core.models import Policy, PolicyHook

SPEC = """\
version: 1
name: example
arms:
  - name: model-a
    harness: {kind: command, command: ["python3", "agent.py"]}
    model: model-a
    k: 2
"""


@pytest.fixture
def spec_file(tmp_path: Path) -> Path:
    path = tmp_path / "campaign.yaml"
    path.write_text(SPEC)
    return path


def ops_of(cli, name: str) -> list[str]:
    return [kw["op_id"] for n, kw in cli.api.calls if n == name]


# ===================================================================== C01 policy/account revert


def test_policy_put_revert_reports_the_if_version_conflict(cli, fx, tmp_path: Path) -> None:
    """R4-NC-1: the server reports the first put's recorded result as stale once the policy moved
    on; the CLI sends the put again under a fresh op_id, which meets the if_version conflict,
    instead of printing the stored 'version 1' and exiting 0."""
    path = tmp_path / "pass_rate_band.cel"
    path.write_text("// hook: qualify\ntrue\n")
    stale = OpIdReused(
        "policy.put:x", "stale", stale="policy 'pass_rate_band' changed since this put (now version 2)"
    )
    exists = Conflict(
        "policy 'pass_rate_band' exists; pass if_version=2 (CLI: --if-version 2) to replace it",
        current=2,
        expected=None,
    )
    answers = iter([stale, exists])

    def policy_put(**kw):
        raise next(answers)

    cli.api.responses["policy_put"] = policy_put
    result = cli("policy", "put", str(path))
    assert result.exit_code == 1
    assert "--if-version 2" in result.stderr and "version 1" not in result.output
    first, second = ops_of(cli, "policy_put")
    assert first.startswith("policy.put:") and second.startswith("policy.put:") and second != first
    assert cli.api.last("policy_put")["arg0"] == "pass_rate_band"


def test_account_add_revert_is_sent_again(cli, fx) -> None:
    calls = iter(
        [OpIdReused("account.put:x", "stale", stale="account 'rv' changed since this put (now version 2)")]
    )

    def account_put(**kw):
        item = next(calls, None)
        if item is not None:
            raise item
        raise Conflict(
            "account 'rv' exists; pass if_version=2 (CLI: --if-version 2) to replace it", current=2
        )

    cli.api.responses["account_put"] = account_put
    result = cli("account", "add", "rv", "--provider", "openrouter", "--env", "LAB_RV_A")
    assert result.exit_code == 1 and "--if-version 2" in result.stderr
    first, second = ops_of(cli, "account_put")
    assert second != first


def test_policy_put_that_still_holds_replays(cli, fx, tmp_path: Path) -> None:
    path = tmp_path / "gate.cel"
    path.write_text("// hook: placement\ntrue\n")
    policy = Policy(name="gate", hook=PolicyHook.PLACEMENT, source="true", hash=digest_json("p"))
    cli.api.responses["policy_put"] = fx.mutation(policy, replayed=True)
    result = cli("policy", "put", str(path))
    assert result.exit_code == 0, result.output
    assert len(ops_of(cli, "policy_put")) == 1  # a replay that still holds is not sent again


# ==================================================================== C04 owner-class on --apply


def test_apply_owner_class_refusal_exits_4(cli, fx, spec_file: Path) -> None:
    """R4-NC-2: the apply judges the plan again for the applier; an owner-class result there
    (core.plan.approval) exits 4 with the approve and --plan steps, like a dry run that says so."""
    plan = fx.plan()

    def campaign_apply(**kw):
        if kw["dry_run"]:
            return fx.mutation(plan)
        raise PolicyDenied(
            "core.plan.approval",
            f"an owner must approve this plan first (nacra approve {plan.id})",
            f"plan {plan.id} is owner-class for alice",
        )

    cli.api.responses.update(
        campaign_apply=campaign_apply,
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    result = cli("campaign", "apply", str(spec_file), "--apply")
    assert result.exit_code == 4, result.output
    assert f"nacra approve {plan.id}" in result.stderr and f"--apply --plan {plan.id}" in result.stderr
    assert "core.plan.approval" in result.stderr
    assert cli.api.names()[-1] == "controller_release"  # the lease is still handed back
    as_json = cli("--json", "campaign", "apply", str(spec_file), "--apply")
    assert as_json.exit_code == 4 and '"rule": "core.plan.approval"' in as_json.stdout


def test_apply_other_policy_denials_still_exit_1(cli, fx, spec_file: Path) -> None:
    def campaign_apply(**kw):
        if kw["dry_run"]:
            return fx.mutation(fx.plan())
        raise PolicyDenied("core.principal.human_only", "ask your user", "reserved for a human")

    cli.api.responses.update(
        campaign_apply=campaign_apply,
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    assert cli("campaign", "apply", str(spec_file), "--apply").exit_code == 1


# ================================================================= C11 policy show, sync --adopt


def test_policy_show_round_trips_through_policy_put(cli, fx, tmp_path: Path) -> None:
    """R4-NC-5: `nacra policy show NAME > NAME.cel` gives a file that `policy put` parses into the
    same policy (source, hash, description, fix and decisions), so an owner can re-put an API-written
    required policy as it is; the first line names the --if-version to pass."""
    from nacra.policy.files import make_policy, parse_policy_text

    policy = make_policy(
        "lab_place",
        PolicyHook.PLACEMENT,
        'host.labels.zone == "a"\n  || launcher.user == "alice"',
        description="Keep lab trials in zone a, or on alice's hosts.",
        fix="Run on a zone-a host.",
        decisions=["D-2"],
        version=3,
    ).model_copy(update={"description": "Keep lab trials\nin zone a, or on alice's hosts."})
    cli.api.responses["policy_list"] = [policy]
    shown = cli("policy", "show", "lab_place")
    assert shown.exit_code == 0, shown.output
    assert shown.stdout.startswith("// version 3: pass --if-version 3")
    again = parse_policy_text("lab_place", shown.stdout)
    assert (again.hook, again.source, again.hash, again.fix, again.decisions) == (
        policy.hook,
        policy.source,
        policy.hash,
        policy.fix,
        policy.decisions,
    )
    assert again.description == "Keep lab trials in zone a, or on alice's hosts."
    path = tmp_path / "lab_place.cel"
    path.write_text(shown.stdout)
    cli.api.responses["policy_put"] = lambda **kw: fx.mutation(policy)
    assert cli("policy", "put", str(path), "--if-version", "3").exit_code == 0
    put = cli.api.last("policy_put")
    assert (put["arg2"], put["description"], put["fix"], put["decisions"]) == (
        policy.source,
        again.description,
        policy.fix,
        ["D-2"],
    )
    missing = cli("policy", "show", "nope")
    assert missing.exit_code == 1 and "nacra policy list" in missing.stderr


def test_policy_sync_prints_ignored_files_and_adopts_on_request(cli) -> None:
    from nacra.core.api import PolicySync

    reason = "policy 'guard' was last set through the API (version 1, by alice), so the file is not applied"
    cli.api.responses["policy_sync"] = lambda **kw: PolicySync(
        recorded=list(kw["adopt"]), ignored={} if kw["adopt"] else {"guard.cel": reason}
    )
    result = cli("policy", "sync")
    assert result.exit_code == 0 and f"not applied: guard.cel: {reason}" in result.stderr
    assert cli.api.last("policy_sync")["adopt"] == []
    adopted = cli("policy", "sync", "--adopt", "guard")
    assert adopted.exit_code == 0 and "recorded: guard" in adopted.stdout
    assert cli.api.last("policy_sync")["adopt"] == ["guard"]


# ======================================================================= C21 op_ids across sessions


def test_same_command_as_agent_then_human_is_not_op_id_reused(cli, fx, tmp_path: Path) -> None:
    """R4-NC-6: the CLI derives op_ids from the arguments only, so the human's run of a command its
    agent sub-token ran first collides; on reason other_session the CLI sends it once more under a
    key that adds the caller (whoami), which a rerun by the same caller derives again."""
    from nacra.core.models import Principal, Role

    path = tmp_path / "lab_place.cel"
    path.write_text("// hook: placement\ntrue\n")
    policy = Policy(name="lab_place", hook=PolicyHook.PLACEMENT, source="true", hash=digest_json("p"))
    seen: list[str] = []

    taken: set[str] = {"policy.put:mine"}  # keys another session of alice used

    def policy_put(**kw):
        seen.append(kw["op_id"])
        if len(seen) == 1:
            taken.add(kw["op_id"])  # the agent sub-token ran the same command first
        if kw["op_id"] in taken:
            raise OpIdReused(
                kw["op_id"], "used by another session", reason="other_session", other_session="ses_x"
            )
        return fx.mutation(policy)

    cli.api.responses["policy_put"] = policy_put
    cli.api.responses["whoami"] = Principal(
        user="alice", role=Role.OWNER, token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
    )
    result = cli("policy", "put", str(path))
    assert result.exit_code == 0, result.output
    first, second = seen
    assert second != first and second.startswith("policy.put:")
    seen.clear()
    cli("policy", "put", str(path))
    assert seen[1] == second  # the same caller derives the same scoped key again
    explicit = cli("policy", "put", str(path), "--op-id", "policy.put:mine")
    assert explicit.exit_code == 1 and "op_id_reused" in explicit.stderr  # an explicit key is kept


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("journal_append", ("journal", "note", "pausing for the night", "--campaign", "example")),
        ("decision_propose", ("decision", "propose", "Use X", "--link", "policy:p")),
        ("workspace_close", ("ws", "close", "ws_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")),
        ("token_revoke", ("token", "revoke", "tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B1D")),
        ("plan_approve", ("approve", "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")),
    ],
)
def test_derived_op_ids_retry_under_the_caller_on_other_session(cli, fx, name: str, args: tuple) -> None:
    """R4-NC-6 (C21 follow-up): every command that derives its op_id goes through fresh_op, so the
    human's run of a note (or decision, close, revoke, approve) its agent sub-token sent first is
    sent once more under a key scoped to the caller instead of failing op_id_reused."""
    from nacra.core.models import Decision, JournalNote, Principal, Role

    results = {
        "journal_append": JournalNote(
            id="jn_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", kind="note", author=fx.alice, text="x", ts=fx.now
        ),
        "decision_propose": Decision(id="D-4", text="Use X", proposed_by=fx.alice, created_at=fx.now),
        "workspace_close": None,
        "token_revoke": fx.issued().info.model_copy(update={"revoked": True}),
        "plan_approve": fx.plan(),
    }
    seen: list[str] = []

    def answer(*_args, **kw):
        seen.append(kw["op_id"])
        if len(seen) == 1:  # another session of alice sent the same command under this key
            raise OpIdReused(
                kw["op_id"], "used by another session", reason="other_session", other_session="ses_x"
            )
        return fx.mutation(results[name])

    cli.api.responses[name] = answer
    cli.api.responses["whoami"] = Principal(
        user="alice", role=Role.OWNER, token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
    )
    result = cli(*args)
    assert result.exit_code == 0, result.output
    first, second = seen
    assert second != first and second.split(":", 1)[0] == first.split(":", 1)[0]


# ======================================================== R5 C15 the key after a stale window plan


class _PlanLedger:
    """``campaign_apply`` of a server with an op ledger: a dry run under a recorded op_id replays
    its plan, or is stale (``stale_result_id``) once that plan was applied; a new op_id makes a new
    plan and appends an event (``health().seq`` moves). The first op_id it sees already holds a plan
    that was applied (the window's first plan)."""

    def __init__(self, fx) -> None:  # type: ignore[no-untyped-def]
        self.fx = fx
        self.plans: dict[str, object] = {}  # op_id -> plan
        self.applied: set[str] = set()
        self.seq = 11

    def health(self):  # type: ignore[no-untyped-def]
        from nacra.core.api import Health

        return Health(version="0", seq=self.seq, now=self.fx.now)

    def _plan(self):  # type: ignore[no-untyped-def]
        from nacra.core.ids import IdPrefix, new_id

        return self.fx.plan().model_copy(update={"id": new_id(IdPrefix.PLAN)})

    def __call__(self, **kw):  # type: ignore[no-untyped-def]
        op_id = kw["op_id"]
        if not kw["dry_run"]:
            self.applied.add(kw["plan_id"])
            return self.fx.mutation(self.fx.plan().model_copy(update={"id": kw["plan_id"], "applied": True}))
        if not self.plans:
            first = self._plan()
            self.plans[op_id] = first
            self.applied.add(first.id)
        plan = self.plans.get(op_id)
        if plan is None:
            plan = self.plans[op_id] = self._plan()
            self.seq += 1  # campaign.planned
            return self.fx.mutation(plan, op_id=op_id)
        if plan.id in self.applied:
            raise OpIdReused(op_id, "stale", stale="the plan it made was applied", stale_result_id=plan.id)
        return self.fx.mutation(plan, op_id=op_id, replayed=True)


def test_after_a_stale_window_plan_a_dry_run_and_apply_use_the_same_new_plan(
    cli, fx, spec_file: Path
) -> None:
    """R5-NC-4: once the plan window's first plan was applied, the dry run and the --apply after it
    resolve to the same new plan (the key after the stale plan's id), and --apply says it uses it."""
    ledger = _PlanLedger(fx)
    cli.api.responses.update(
        campaign_apply=ledger,
        health=ledger.health,
        controller_acquire=fx.mutation(fx.lease()),
        controller_release=fx.mutation(None),
    )
    dry = cli("campaign", "apply", str(spec_file))
    assert dry.exit_code == 0, dry.output
    shown = [p for k, p in ledger.plans.items() if p.id not in ledger.applied]
    assert len(shown) == 1 and shown[0].id in dry.output
    applied = cli("campaign", "apply", str(spec_file), "--apply")
    assert applied.exit_code == 0, applied.output
    assert f"using plan {shown[0].id} from the dry run" in applied.stderr
    assert cli.api.last("campaign_apply")["plan_id"] == shown[0].id
    dry_ops = ops_of(cli, "campaign_apply")[:4]  # the dry run's two keys, then the --apply's
    assert dry_ops[0] != dry_ops[1] and dry_ops[2:] == dry_ops[:2]  # the same chain both times


def test_three_dry_runs_after_an_apply_give_one_plan(cli, fx, spec_file: Path) -> None:
    """Each dry run after the window's plan was applied used to key on the event seq, which the dry
    run itself moves, so every dry run made (and stored) another plan; now they replay one."""
    ledger = _PlanLedger(fx)
    cli.api.responses.update(campaign_apply=ledger, health=ledger.health)
    outputs = [cli("campaign", "apply", str(spec_file)) for _ in range(3)]
    assert all(o.exit_code == 0 for o in outputs), [o.output for o in outputs]
    assert len(ledger.plans) == 2  # the applied first plan and one new plan
    assert "replayed the stored result" in outputs[1].stderr and "replayed" in outputs[2].stderr


# =================================================================== R5 C34 parse errors of a file


def test_policy_put_names_the_file_line_of_a_cel_parse_error(cli, tmp_path: Path) -> None:
    """R5-NC-13: the server counts lines from the expression; the CLI, which stripped the header
    lines, gives the line in the file and keeps the fix."""
    from nacra.core.errors import InvalidRequest
    from nacra.policy.cel import PARSE_FIX

    path = tmp_path / "broken.cel"
    path.write_text('// hook: qualify\n// description: broken\n// fix: none\narm("model-a").genuine >\n')
    cli.api.responses["policy_put"] = InvalidRequest(
        "policy 'broken': CEL parse error at line 1, column 24:\n...", line=1, column=24, fix=PARSE_FIX
    )
    result = cli("policy", "put", str(path))
    assert result.exit_code == 1
    assert "at line 4, column 24 of broken.cel (line 1 of the expression, after its 3 header" in result.stderr
    assert "correct the CEL at that line and column" in result.stderr


def test_policy_put_refuses_a_raw_control_character_at_its_line_in_the_file(cli, tmp_path: Path) -> None:
    """R5 C04 follow-up: what policy_put refuses (a raw ESC in the CEL) the CLI refuses before
    sending, at the line and column in the file, counted like a parse error; nothing is sent."""
    path = tmp_path / "trojan.cel"
    path.write_text('// hook: placement\n// description: x\nhost.user == "a" &&\n  "\x1b[8m" != ""\n')
    result = cli("policy", "put", str(path))
    assert result.exit_code == 1
    assert "the CEL of trojan.cel holds a raw control" in result.stderr
    assert "U+001B (\\x1b) at line 4, column 4" in result.stderr and "CEL escape" in result.stderr
    assert "policy_put" not in cli.api.names()
