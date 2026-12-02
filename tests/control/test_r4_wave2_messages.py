"""Round-4 wave 2 (C24, C25): refusals that used to carry the generic Conflict fix ("read the current
state ...") or none name their next step, and texts a human reads give the CLI form next to the
API one."""

from __future__ import annotations

from pathlib import Path

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB_AGENT, CAROL, Env, spec
from test_task_versions import write_task

from nacra.control.auth import principal_for
from nacra.core.errors import Conflict, InvalidRequest
from nacra.core.models import (
    Account,
    CredentialRef,
    CredentialSource,
    PolicyHook,
    Principal,
    ProviderKind,
    Role,
    TokenInfo,
    User,
    Verdict,
)

GENERIC = "read the current state"


def test_an_if_version_mismatch_names_the_version_to_pass(env: Env) -> None:
    """R4-NC-10: a stale --if-version of a policy or an account says which version to pass."""
    api = env.api(ALICE)
    api.policy_put("gate", PolicyHook.PLACEMENT, "True", env.op())
    api.policy_put("gate", PolicyHook.PLACEMENT, "False", env.op(), if_version=1)
    with pytest.raises(Conflict) as err:
        api.policy_put("gate", PolicyHook.PLACEMENT, "True", env.op(), if_version=1)
    fix = err.value.details["fix"]
    assert "if_version=2" in fix and "--if-version 2" in fix and GENERIC not in fix
    with pytest.raises(Conflict) as err:
        api.policy_put("absent", PolicyHook.PLACEMENT, "True", env.op(), if_version=3)
    assert "without --if-version" in err.value.details["fix"]
    ref = CredentialRef(source=CredentialSource.ENV, locator="LAB_KEY", inject_env="PROVIDER_KEY")
    account = Account(name="rv", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref)
    api.account_put(account, env.op())
    with pytest.raises(Conflict) as err:
        api.account_put(account, env.op(), if_version=4)
    assert "--if-version 1" in err.value.details["fix"]


def test_an_applied_plan_says_there_is_nothing_to_do(env: Env) -> None:
    env.task("t1")
    env.control("camp")
    agent = env.api(ALICE_AGENT)
    campaign = spec("camp", k=1)
    plan = agent.campaign_apply(campaign, env.op(), dry_run=True).result
    agent.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id)
    with pytest.raises(Conflict) as err:
        agent.campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id)
    assert "run a new dry run" in err.value.details["fix"] and GENERIC not in err.value.details["fix"]
    with pytest.raises(Conflict) as err:
        env.api(ALICE).plan_approve(plan.id, env.op())
    assert "nothing to do" in err.value.details["fix"]


def test_an_import_under_another_principals_edit_lease_says_whom_to_ask(env: Env, tmp_path: Path) -> None:
    """R3-MCP-4 leftover: the edit-lease conflict names the holder, the workspace and the expiry."""
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op())
    ws = env.api(CAROL).workspace_open("t1", env.op()).result
    (src / "tests" / "test.sh").write_text("exit 1\n")
    with pytest.raises(Conflict) as err:
        env.api(ALICE).task_import("t1", str(src), env.op())
    fix = err.value.details["fix"]
    assert CAROL.label in fix and f"nacra ws close {ws.id}" in fix and "expires at" in fix


def test_supersedes_conflicts_name_the_verdict_to_pass(env: Env) -> None:
    """R4-MCP-8: the fix no longer sends the caller to trial_list (whose rows have no proposal)."""
    from test_verdict_ratify import _void_classified

    trial = _void_classified(env)
    auditor = env.api(BOB_AGENT)
    with pytest.raises(Conflict) as err:
        auditor.verdict_propose(trial.id, Verdict.GENUINE_PASS, env.op(), supersedes=Verdict.INFRA)
    assert "supersedes=VOID" in err.value.details["fix"] and "trial_list" not in err.value.details["fix"]
    with pytest.raises(Conflict) as err:
        auditor.verdict_propose(trial.id, Verdict.GENUINE_PASS, env.op(), reason="looks fine")
    fix = err.value.details["fix"]
    assert "--supersedes VOID" in fix and "trial_list" not in fix
    assert "results_query" in fix and "brief" not in fix  # R5-MCP-7: brief only counts proposals


def test_a_malformed_session_header_says_what_to_send(clock) -> None:  # type: ignore[no-untyped-def]
    user = User(id="alice", roles=[Role.OWNER], created_at=clock.now())
    info = TokenInfo(
        id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", user="alice", role=Role.OWNER, created_at=clock.now()
    )
    with pytest.raises(InvalidRequest) as err:
        principal_for(info, user, session="x")
    assert "omit the header" in err.value.details["fix"] and "26-character ULID" in err.value.details["fix"]


def test_brief_hints_give_the_cli_form(env: Env) -> None:
    """R4-NC-10 (C25): a human reading brief through the CLI gets the command next to events_wait."""
    brief = env.api(ALICE).brief()
    (wait,) = [h for h in brief.hints if h.startswith("wait for changes")]
    assert f"events_wait(since_seq={brief.cursor})" in wait
    assert f"nacra events --since {brief.cursor} --follow" in wait


def test_a_decision_refusal_gives_the_cli_form() -> None:
    """C25: the verdict machine's 'needs a ratified decision' fix names the CLI forms too."""
    from nacra.core.errors import PolicyDenied
    from nacra.policy.verdicts import RULE_DECISION, PolicyVerdictMachine

    with pytest.raises(PolicyDenied) as err:
        PolicyVerdictMachine._check_decision(None, Verdict.GENUINE_PASS, Verdict.VOID, None, required=True)  # type: ignore[arg-type]
    assert err.value.rule == RULE_DECISION
    assert "nacra decision propose" in err.value.fix and "--decision D-n" in err.value.fix


def test_plan_stale_fixes_name_the_cli_and_the_applied_plan(env: Env) -> None:
    """R5-NC-7: plan_stale fixes give the CLI form next to the API one, and approving a plan of a
    campaign applied since names the plan that applied it and says a new dry run shows what is
    left (it may have nothing to approve), instead of only asking for a new dry run."""
    env.task("t1")
    env.policy("gate", "approval", "'owner' if plan.create > 1 else 'controller'")
    bound = {"approval": ["gate"]}
    waiting = env.api(ALICE_AGENT).campaign_apply(spec(k=3, policies=bound), env.op()).result
    small = env.api(ALICE).campaign_apply(spec(k=1, policies=bound), env.op()).result
    env.control("camp", ALICE)
    env.api(ALICE).campaign_apply(None, env.op(), dry_run=False, plan_id=small.id)
    with pytest.raises(Conflict) as approve:
        env.api(ALICE).plan_approve(waiting.id, env.op())
    details = approve.value.details
    assert details["reason"] == "plan_stale" and details["applied_by_plan"] == small.id
    assert f"was applied by plan {small.id} since this plan was made" in details["fix"]
    assert "CLI: nacra campaign apply <file>" in details["fix"] and "shows what is left" in details["fix"]
    with pytest.raises(Conflict) as apply:
        env.api(ALICE).campaign_apply(None, env.op(), dry_run=False, plan_id=waiting.id)
    assert f"applied by plan {small.id}" in apply.value.details["fix"]
    assert "CLI: nacra campaign apply <file>" in apply.value.details["fix"]
    # stale for another reason (its approval policy changed): no applied plan to name, the CLI form
    fresh = env.api(ALICE_AGENT).campaign_apply(spec(k=3, policies=bound), env.op()).result
    env.api(ALICE).policy_put("gate", PolicyHook.APPROVAL, "'owner'", env.op(), if_version=1)
    with pytest.raises(Conflict) as policy:
        env.api(ALICE).plan_approve(fresh.id, env.op())
    assert policy.value.details["applied_by_plan"] is None
    assert policy.value.details["fix"] == (
        "ask the controller for a new dry run (campaign_apply with dry_run=true; CLI: nacra campaign "
        "apply <file>) and approve that plan"
    )


def test_token_create_refusals_have_working_fixes(env: Env) -> None:
    """R5-NC-5: the role a user lacks names the roles it holds (``held``, not ``required``, which
    made the default fix say to use a token with a role the caller already had), and an owner minting
    another user's agent sub-token is told who mints those, with no generic 'call the API' fix."""
    from nacra.core.errors import Forbidden

    env.api(ALICE).user_create("dana", [Role.BUILDER], env.op())
    dana = Principal(user="dana", role=Role.BUILDER)
    with pytest.raises(Forbidden) as missing:
        env.api(dana).token_create(Role.CONTROLLER, env.op(), agent="danabot")
    details = missing.value.details
    assert details["held"] == ["builder"] and details["required"] == []
    assert "it holds builder" in missing.value.message
    assert "--role builder" in details["fix"] and "nacra user add ID --role controller" in details["fix"]
    assert "one of the roles" not in details["fix"]
    with pytest.raises(Forbidden) as foreign:
        env.api(ALICE).token_create(Role.BUILDER, env.op(), user="dana", agent="x")
    fix = foreign.value.details["fix"]
    assert "dana mints their agents' sub-tokens with their own token" in fix
    assert "--user dana and no --agent" in fix and "operations of the API" not in fix


def test_every_forbidden_has_a_specific_fix() -> None:
    """Every ``Forbidden(...)`` in the source passes its own ``fix`` (the generic defaults of
    core/errors.py fit no particular refusal)."""
    import ast

    src = Path(__file__).resolve().parents[2] / "src" / "nacra"
    missing: list[str] = []
    for path in sorted(src.rglob("*.py")):
        if path.name == "errors.py" and path.parent.name == "core":
            continue
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            forbidden = isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Forbidden"
            if forbidden and not any(k.arg == "fix" for k in node.keywords):  # type: ignore[attr-defined]
                missing.append(f"{path.relative_to(src)}:{node.lineno}")  # type: ignore[attr-defined]
    assert missing == []


def test_if_version_on_a_missing_policy_or_account_names_no_python_none(env: Env) -> None:
    """R5-NC-9: --if-version N for a name that does not exist said 'is at version None'."""
    api = env.api(ALICE)
    with pytest.raises(Conflict) as policy:
        api.policy_put("p", PolicyHook.QUALIFY, "True", env.op(), if_version=1)
    assert policy.value.message == "policy 'p' does not exist (expected version 1)"
    assert policy.value.details["current"] is None and policy.value.details["expected"] == 1
    assert "without --if-version" in policy.value.details["fix"]
    ref = CredentialRef(source=CredentialSource.ENV, locator="LAB_KEY", inject_env="PROVIDER_KEY")
    account = Account(name="rv", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref)
    with pytest.raises(Conflict) as missing:
        api.account_put(account, env.op(), if_version=2)
    assert missing.value.message == "account 'rv' does not exist (expected version 2)"
    api.account_put(account, env.op())
    with pytest.raises(Conflict) as moved:
        api.account_put(account, env.op(), if_version=4)
    assert moved.value.message == "account 'rv' is at version 1 (expected version 4)"
    for err in (policy, missing, moved):
        assert "None" not in err.value.message and "None" not in err.value.details["fix"]


def test_exists_conflicts_have_a_specific_fix(env: Env) -> None:
    """A put without if_version of a name that exists says to pass it, or to choose another name,
    instead of the generic 'read the current state' fix."""
    api = env.api(ALICE)
    api.policy_put("gate", PolicyHook.PLACEMENT, "True", env.op())
    with pytest.raises(Conflict) as policy:
        api.policy_put("gate", PolicyHook.PLACEMENT, "False", env.op())
    assert policy.value.details["fix"] == (
        "pass if_version=1 (CLI: --if-version 1) to replace it, or choose another name"
    )
    ref = CredentialRef(source=CredentialSource.ENV, locator="LAB_KEY", inject_env="PROVIDER_KEY")
    api.account_put(
        Account(name="rv", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    with pytest.raises(Conflict) as account:
        api.account_put(
            Account(name="rv", owner="alice", provider=ProviderKind.OPENAI_API, credential=ref), env.op()
        )
    assert "--if-version 1" in account.value.details["fix"] and GENERIC not in account.value.details["fix"]


def test_unknown_task_name_warning_names_task_list(env: Env) -> None:
    """R5-NC-13: a dry run naming a task that does not exist says how to see and add tasks, like
    the labels warning next to it."""
    env.task("t1")
    named = spec(tasks={"names": ["t1", "nosuchtask"]})
    plan = env.api(ALICE_AGENT).campaign_apply(named, env.op()).result
    (warning,) = [w for w in plan.warnings if "nosuchtask" in w]
    assert "`nacra task list` (MCP: task_list)" in warning
    assert "`nacra task import DIR --name nosuchtask`" in warning


def test_a_policy_put_of_a_whole_file_text_names_its_line(env: Env, monkeypatch) -> None:
    """An API caller that sends a policy file's text with its header gets the line in that text
    (the CEL engine counts from the expression, which policy_put takes after the header)."""

    def compile(policy):  # type: ignore[no-untyped-def]  # what the CEL engine raises
        raise InvalidRequest(
            f"policy {policy.name!r}: CEL parse error at line 1, column 24:\n...", line=1, column=24
        )

    monkeypatch.setattr(env.engine, "compile", compile)
    text = '// hook: qualify\n// fix: none\narm("model-a").genuine >\n'
    with pytest.raises(InvalidRequest) as info:
        env.api(ALICE).policy_put("broken", PolicyHook.QUALIFY, text, env.op())
    assert info.value.details["file_line"] == 3 and info.value.details["line"] == 1
    assert "at line 3, column 24 of the source (line 1 of the expression" in info.value.message
    with pytest.raises(InvalidRequest) as bare:  # the expression alone: its own lines
        env.api(ALICE).policy_put("broken", PolicyHook.QUALIFY, 'arm("model-a").genuine >', env.op())
    assert "file_line" not in bare.value.details
