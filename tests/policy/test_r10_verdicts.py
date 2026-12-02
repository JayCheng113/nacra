"""Round 10, G2: the campaign's verdict policies guard a confirm policy's ratification
(``transition.stage == "confirm"``, C03), an outcome policies cannot read leaves a proposal instead
of raising (C04), and the confirm example's wording (C23)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from nacra.core.models import (
    Classification,
    ClassKind,
    Outcome,
    OutcomeStatus,
    Policy,
    PolicyHook,
    Principal,
    TaskVersion,
    Trial,
    Verdict,
)
from nacra.policy import PolicyVerdictMachine, load_policy_file

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"
README = Path(__file__).resolve().parents[2] / "examples" / "README.md"
OK = Classification(kind=ClassKind.OK)
NO_REWARD = Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=None)
PASSED = Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0)


def test_a_verdict_policy_keeps_a_confirmed_genuine_without_reward_a_proposal(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    confirm = load_policy_file(EXAMPLES / "confirm_completed.cel")
    genuine = load_policy_file(EXAMPLES / "genuine_needs_ok_outcome.cel")
    record, results = machine.derive(
        make_trial(), NO_REWARD, OK, confirm_policies=[confirm], verdict_policies=[genuine], now=now
    )
    assert record.verdict is Verdict.GENUINE_PASS and not record.ratified
    assert record.confirm_policy is None and record.reward is None
    assert record.policy_hashes == [confirm.hash, genuine.hash]
    assert [(r.policy, r.hook, r.value) for r in results] == [
        ("confirm_completed", PolicyHook.CONFIRM, True),
        ("genuine_needs_ok_outcome", PolicyHook.VERDICT, False),
    ]
    # with a reward the same pair ratifies
    record = machine.from_outcome(
        make_trial(), PASSED, OK, confirm_policies=[confirm], verdict_policies=[genuine], now=now
    )
    assert record.ratified_by == Principal.system() and record.confirm_policy == "confirm_completed"
    # without a verdict policy, as before, the confirm policy ratifies the no-reward GENUINE_PASS
    assert machine.from_outcome(make_trial(), NO_REWARD, OK, confirm_policies=[confirm], now=now).ratified


def test_the_confirm_stage_sees_system_principal_and_task_author(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    policy: Callable[..., Policy],
    task_version: Callable[..., TaskVersion],
    carol: Principal,
    now: datetime,
) -> None:
    confirm = load_policy_file(EXAMPLES / "confirm_completed.cel")
    staged = policy(
        "stage_seen",
        "verdict",
        'transition.stage == "confirm" && principal.user == "system" && !principal.is_human '
        '&& transition.from == "PENDING" && outcome.reward == 1.0 && task.author == "carol"',
    )
    record = machine.from_outcome(
        make_trial(),
        PASSED,
        OK,
        confirm_policies=[confirm],
        verdict_policies=[staged],
        task_version=task_version(carol),
        now=now,
    )
    assert record.ratified
    # a policy for other stages only (ratify_by_another_user) lets confirm through
    sod = load_policy_file(EXAMPLES / "ratify_by_another_user.cel")
    assert machine.from_outcome(
        make_trial(), PASSED, OK, confirm_policies=[confirm], verdict_policies=[sod], now=now
    ).ratified
    # a failing verdict policy keeps a proposal (fail closed), never raises
    broken = policy("broken", "verdict", "outcome.metrics.missing > 1")
    record, results = machine.derive(
        make_trial(), PASSED, OK, confirm_policies=[confirm], verdict_policies=[broken], now=now
    )
    assert not record.ratified and results[-1].error


def test_verdict_policies_are_not_evaluated_without_a_true_confirm_policy(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    policy: Callable[..., Policy],
    now: datetime,
) -> None:
    never = policy("never", "confirm", "false")
    genuine = load_policy_file(EXAMPLES / "genuine_needs_ok_outcome.cel")
    record, results = machine.derive(
        make_trial(), PASSED, OK, confirm_policies=[never], verdict_policies=[genuine], now=now
    )
    assert not record.ratified and [r.policy for r in results] == ["never"]


def test_an_int_outside_int64_leaves_a_proposal_instead_of_raising(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    """Round 10, C04: the confirm check used to raise ``policy variable 'outcome' overflows``, which
    refused the whole commit."""
    confirm = load_policy_file(EXAMPLES / "confirm_completed.cel")
    big = Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0, metrics={"n": 10**29})
    record, results = machine.derive(make_trial(), big, OK, confirm_policies=[confirm], now=now)
    assert record.verdict is Verdict.GENUINE_PASS and not record.ratified and record.reward == 1.0
    assert len(results) == 1 and results[0].value is None
    assert "outcome.metrics.n" in (results[0].error or "") and "64-bit" in (results[0].error or "")
    assert record.policy_hashes == [confirm.hash]


def test_confirm_example_names_worker_assigned_infra_too() -> None:
    """Round 10, C23: the example ratifies any not-retryable INFRA, the worker's included."""
    rule = load_policy_file(EXAMPLES / "confirm_adapter_infra_void.cel")
    assert "adapter itself" not in rule.description
    assert "worker's" in rule.description and "invalid-outcome" in rule.description
    readme = " ".join(README.read_text().split())
    assert "adapter's own VOID" not in readme and "any not-retryable INFRA" in readme
