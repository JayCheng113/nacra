"""R5 C35 (RT5-6): the shipped example approval policy does not invite routing around it, and says
what a per-plan size bounds."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from nacra.core.ids import digest_json
from nacra.core.models import ApprovalClass, CampaignSpec, EvidenceKind, Plan, PlannedTrial, Principal, Role
from nacra.policy import CelPolicyEngine, make_policy
from nacra.policy.context import approval_context
from nacra.policy.files import load_policy_file

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "policies" / "large_plan_needs_owner.cel"
NOW = datetime(2026, 1, 2, tzinfo=UTC)


def _plan(create: int, keep: int) -> Plan:
    trials = [
        PlannedTrial(
            arm="a", task="t", task_version="a" * 40, kind=EvidenceKind.AGENT, index=i, key=digest_json([i])
        )
        for i in range(create)
    ]
    return Plan(
        id="pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0K",
        campaign="c",
        spec_hash=digest_json({}),
        create=trials,
        keep=keep,
        created_at=NOW,
        expires_at=NOW,
        created_by=Principal(user="bob", role=Role.CONTROLLER),
    )


def test_large_plan_example_fix_does_not_suggest_splitting() -> None:
    """The fix used to say 'or split the change into smaller plans', an invitation to route around
    the guard (AGENTS.md rule 7 forbids that); the description says the sizes are per plan."""
    rule = load_policy_file(EXAMPLE)
    assert rule.fix == "Ask a human owner to approve the plan (nacra approve <plan>)."
    assert "split" not in rule.fix.lower() and "smaller" not in rule.fix.lower()
    text = rule.description
    assert "Example only." in text and "not totals" in text and "plan.create + plan.keep" in text
    readme = " ".join((ROOT / "docs" / "OPERATOR_GUIDE.md").read_text().split())
    assert "bounds one change, not the campaign" in readme and "plan.create + plan.keep" in readme


def test_the_documented_total_bounds_small_steps() -> None:
    """Raising k in steps of 2 (the redteam's 1 -> 3 -> 5 -> 7) keeps every plan under the example's
    params.owner_above (4), while plan.create + plan.keep, which its description names, passes it."""
    engine = CelPolicyEngine()
    arm = {"name": "a", "harness": {"kind": "command", "command": ["run"]}, "k": 1}
    spec = CampaignSpec.model_validate({"name": "c", "arms": [arm], "params": {"owner_above": 4}})
    per_plan = load_policy_file(EXAMPLE)
    total = make_policy(
        "total_needs_owner",
        "approval",
        "plan.create + plan.keep > params.owner_above ? 'owner' : 'controller'",
    )
    steps = [(2, 1), (2, 3), (2, 5)]  # (created, kept): k 1 -> 3 -> 5 -> 7 on one task
    seen = []
    for create, keep in steps:
        ctx = approval_context(plan=_plan(create, keep), campaign=spec)
        assert engine.approval([per_plan], ctx).approval is ApprovalClass.CONTROLLER
        seen.append(engine.approval([total], ctx).approval)
    assert seen == [ApprovalClass.CONTROLLER, ApprovalClass.OWNER, ApprovalClass.OWNER]


def test_own_hosts_only_fix_does_not_suggest_dropping_it() -> None:
    """R5 follow-up: the example placement policy's fix said 'or drop own_hosts_only from the
    campaign', which an agent could read as leave to route around the guard (AGENTS.md items 7 and
    12: never drop a placement policy your human chose); it names the worker or a human instead."""
    rule = load_policy_file(ROOT / "examples" / "policies" / "own_hosts_only.cel")
    assert "drop" not in rule.fix.lower() and "remove" not in rule.fix.lower()
    assert "nacra worker" in rule.fix and "ask a human" in rule.fix
