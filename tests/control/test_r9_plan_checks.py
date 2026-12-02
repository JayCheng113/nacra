"""Round 9 plan-time checks: a command arm's harness options are refused when the campaign is
planned (C26), and an arm whose accounts run fewer trials at once than it has gets a warning even
without budget.max_concurrent (C31)."""

from __future__ import annotations

from typing import Any

import pytest
from control_fakes import ALICE, Env, spec

from nacra.adapters.command import command_option_problems
from nacra.core.errors import InvalidRequest
from nacra.core.models import Account, CampaignSpec, CredentialRef, CredentialSource, ProviderKind


def _with_options(options: dict[str, Any], **extra: Any) -> CampaignSpec:
    base = spec(k=1, **extra).model_dump(mode="json")
    base["arms"][0]["harness"]["options"] = options
    return CampaignSpec.model_validate(base)


@pytest.mark.parametrize(
    ("options", "option"),
    [
        ({"ports": 65}, "ports"),
        ({"ports": True}, "ports"),
        ({"trajectory_format": "bad fmt"}, "trajectory_format"),
        ({"trajectory_format_version": 3}, "trajectory_format_version"),
        ({"cwd": "home"}, "cwd"),
        ({"quota_patterns": ["("]}, "quota_patterns"),
        ({"quota_on_pass": "ignore"}, "quota_on_pass"),
    ],
)
def test_a_command_arms_bad_option_is_refused_when_planned(env: Env, options: dict, option: str) -> None:
    """R9-T6: these options were checked only on the worker, so every trial of the arm failed at
    prepare after the plan was applied; a dry run now refuses the spec naming the arm and option."""
    env.task("t1")
    with pytest.raises(InvalidRequest) as info:
        env.api(ALICE).campaign_apply(_with_options(options), env.op(), dry_run=True)
    assert info.value.details["arm"] == "model-a" and info.value.details["option"] == option
    assert info.value.details["field"] == f"arms[0].harness.options.{option}"
    assert "arm 'model-a'" in info.value.message and f"harness.options.{option}" in info.value.message


def test_good_command_options_and_other_kinds_plan_as_before(env: Env) -> None:
    env.task("t1")
    good = {"ports": 2, "trajectory_format": "openai-messages", "cwd": "work", "quota_patterns": True}
    assert command_option_problems(good) == []
    assert env.api(ALICE).campaign_apply(_with_options(good), env.op(), dry_run=True).result.create
    other = spec(k=1).model_dump(mode="json")
    other["arms"][0]["harness"] = {"kind": "third-party", "options": {"ports": 999}}
    plan = env.api(ALICE).campaign_apply(CampaignSpec.model_validate(other), env.op(), dry_run=True).result
    assert plan.create  # another kind's options are its adapter's to check


def test_an_arm_with_more_trials_than_account_slots_is_warned_about(env: Env) -> None:
    """R9-NC-10: with budget.max_concurrent unset no account-concurrency warning was given, though
    an arm of k 6 on one account of max_concurrency 2 runs at most 2 trials at once."""
    env.task("t1")
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    account = Account(
        name="acct", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref, max_concurrency=2
    )
    env.api(ALICE).account_put(account, env.op())
    plan = env.api(ALICE).campaign_apply(spec(k=6, accounts=["acct"]), env.op(), dry_run=True).result
    warned = [w for w in plan.warnings if "trial(s) at once" in w]
    assert len(warned) == 1 and "at most 2 trial(s) at once" in warned[0] and "6 trials" in warned[0]
    small = env.api(ALICE).campaign_apply(spec(k=2, accounts=["acct"]), env.op(), dry_run=True).result
    assert not [w for w in small.warnings if "trial(s) at once" in w]


def test_an_unknown_command_option_is_warned_about_when_planned(env: Env) -> None:
    """R10-T9 (round 10, C34): an option key the command harness does not read (``port`` for
    ``ports``) was accepted silently; a dry run now warns, naming the field, with a did-you-mean."""
    env.task("t1")
    plan = env.api(ALICE).campaign_apply(_with_options({"port": 2, "cwd": "work"}), env.op(), dry_run=True)
    warned = [w for w in plan.result.warnings if "harness.options.port " in w]
    assert len(warned) == 1, plan.result.warnings
    assert "arms[0].harness.options.port" in warned[0] and "did you mean 'ports'?" in warned[0]
    assert plan.result.create  # a warning, never a refusal
    known = {"ports": 1, "cwd": "work", "quota_on_pass": "count", "container_runtime": "docker"}
    plan = env.api(ALICE).campaign_apply(_with_options(known), env.op(), dry_run=True)
    assert not [w for w in plan.result.warnings if "not an option of the command harness" in w]
