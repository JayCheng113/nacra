"""Round 7 (A7): the variables each policy hook gets are what INTERFACES section 6 documents for it.
Placement, qualify, ``stop_when.expr`` and ``tasks.expr`` get a reduced context built by the control
plane (``campaign{name, labels}`` only); verdict, confirm and approval get ``nacra.policy.context``'s
full shapes. This is a contract test: a change to either side shows up here and in the docs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from control_fakes import ALICE, Env, spec

from nacra.control.wiring import trial_context_of
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, Principal, Role, Verdict
from nacra.policy.context import confirm_context, verdict_context

ROOT = Path(__file__).resolve().parents[2]

PLACEMENT = {"task", "host", "launcher", "arm", "campaign", "params"}  # + trial: see the test
QUALIFY = {"task", "campaign", "params"}
TASKS_EXPR = {"task", "campaign", "params"}
APPROVAL = {"plan", "campaign", "params", "principal"}
CONFIRM = {"task", "arm", "campaign", "params", "trial", "transition", "outcome", "classification"}
VERDICT = CONFIRM | {"principal"}
FULL_CAMPAIGN = {
    "name",
    "labels",
    "priority",
    "max_attempts",
    "stop_when",
    "budget",
    "harness_kinds",
    "members",
    "policies",
}


def _record(env: Env) -> dict[str, list[Mapping[str, Any]]]:
    seen: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    real = env.engine.evaluate

    def evaluate(policy: Any, context: Mapping[str, Any], arms: Any = None) -> Any:
        seen[policy.name].append(context)
        return real(policy, context, arms)

    env.engine.evaluate = evaluate  # type: ignore[method-assign]
    return seen


def test_each_hook_gets_the_documented_variables(env: Env) -> None:
    seen = _record(env)
    env.task("t1")
    env.policy("pl", "placement", "True")
    env.policy("pt", "placement", "trial.attempt >= 1")  # names trial: evaluated per trial
    env.policy("ql", "qualify", "True")
    env.policy("ap", "approval", "'controller'")
    host = env.host()
    campaign = spec(
        k=1,
        tasks={"labels": {"suite": "toy"}, "expr": "True"},
        policies={"placement": ["pl", "pt"], "qualify": ["ql"], "approval": ["ap"]},
        stop_when={"mode": "expr", "expr": "True"},
        labels={"team": "a"},
        params={"x": 1},
    )
    env.apply(campaign)
    trial = env.commit(env.lease(host))
    env.api(ALICE).verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op())

    (placement,) = seen["pl"][:1]
    assert set(placement) == PLACEMENT  # a policy that does not name trial: once per placement group
    (placement,) = seen["pt"][:1]
    assert set(placement) == PLACEMENT | {"trial"}
    assert set(placement["campaign"]) == {"name", "labels"}
    assert set(placement["task"]) == {"name", "version", "labels"}
    host_keys = {"id", "name", "state", "labels", "facts", "free_slots", "user", "accepts"}
    assert set(placement["host"]) == host_keys
    assert set(placement["arm"]) == {"name", "model", "harness", "labels"}
    assert {"command", "options"} <= set(placement["arm"]["harness"])  # the whole harness spec
    assert set(placement["trial"]) == {"id", "kind", "index", "attempt", "state", "verdict"}

    (tasks_expr,) = seen["tasks.expr"][:1]
    assert set(tasks_expr) == TASKS_EXPR and set(tasks_expr["campaign"]) == {"name", "labels"}
    (stop,) = seen["stop_when"]
    assert set(stop) == QUALIFY and set(stop["campaign"]) == {"name", "labels"}
    assert set(stop["task"]) == {"name", "version", "labels"}
    assert seen["ql"] and all(set(c) == QUALIFY for c in seen["ql"])
    assert all(set(c["campaign"]) == {"name", "labels"} for c in seen["ql"])

    (approval,) = seen["ap"][:1]
    assert set(approval) == APPROVAL and set(approval["campaign"]) == FULL_CAMPAIGN

    # verdict and confirm: the verdict machine builds them with nacra.policy.context, its campaign
    # and params from the control plane's trial context
    stored = env.plane.repo.require_trial(trial.id)
    extra = trial_context_of(lambda: env.plane)(stored)
    version = env.tasks.version("t1")
    principal = Principal(user="alice", role=Role.OWNER)
    verdict = verdict_context(
        trial=stored, to=Verdict.VOID, principal=principal, task=version, extra=extra, stage="propose"
    )
    assert set(verdict) == VERDICT and set(verdict["campaign"]) == FULL_CAMPAIGN
    assert set(verdict["task"]) >= {"name", "version", "labels"}
    confirm = confirm_context(
        trial=stored,
        to=Verdict.GENUINE_PASS,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
        classification=Classification(kind=ClassKind.OK),
        extra=extra,
    )
    assert set(confirm) == CONFIRM and set(confirm["task"]) == {"name", "version"}
    assert set(confirm["campaign"]) == FULL_CAMPAIGN


def test_docs_say_stop_when_acts_per_task_and_auto_is_applied_like_controller() -> None:
    from nacra.core.models import StopWhen

    design = " ".join((ROOT / "docs" / "design.md").read_text().split())
    assert "stops an arm" not in design and "it acts per task, never per arm" in design
    assert "stop an arm" not in (ROOT / "examples" / "campaign.yaml").read_text()
    assert "never per arm" in (StopWhen.__doc__ or "")
    models = (ROOT / "src" / "nacra" / "core" / "models.py").read_text()
    assert "applies immediately" not in models
    example = ROOT / "examples" / "policies" / "large_plan_needs_owner.cel"
    assert "applies at once" not in example.read_text()
    interfaces = " ".join((ROOT / "docs" / "INTERFACES.md").read_text().split())
    for row in (
        "| qualify, `stop_when.expr` | `task{name, version, labels}`",
        "| `tasks.expr` | `task{name, version, labels}`, `campaign{name, labels}`, `params`",
        "| approval | `plan`, `campaign`, `params`, `principal` |",
    ):
        assert row in interfaces, row
