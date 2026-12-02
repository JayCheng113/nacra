"""CEL variable builders, exercised with real models and the shipped example policies."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nacra.core.ids import digest_json
from nacra.core.models import (
    ApprovalClass,
    Arm,
    ArmStats,
    CampaignSpec,
    Decision,
    DecisionState,
    DiskFacts,
    DiskKind,
    EvidenceKind,
    HarnessSpec,
    Host,
    HostFacts,
    Plan,
    PlannedTrial,
    Principal,
    Role,
    TaskVersion,
    Trial,
    Verdict,
)
from nacra.policy import (
    CelPolicyEngine,
    approval_context,
    host_vars,
    load_policy_file,
    placement_context,
    plan_vars,
    principal_vars,
    qualify_context,
    task_vars,
    transition_vars,
    trial_vars,
    verdict_context,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"
NOW = datetime(2026, 1, 2, tzinfo=UTC)


def host(kind: DiskKind, *, fsync: float | None = None, labels: dict[str, str] | None = None) -> Host:
    facts = HostFacts(
        host="worker-1",
        os="linux",
        arch="x86_64",
        cpu_count=8,
        mem_bytes=16 << 30,
        work_disk=DiskFacts(path="/work", kind=kind, fsync_p99_ms=fsync),
        container_runtimes=["docker"],
        nacra_version="0.1.0",
        probed_at=NOW,
        labels={"profile": "dev", "zone": "a"},
    )
    return Host(id="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F", name="worker-1", slots=2, labels=labels or {}, facts=facts)


def campaign(**kw: object) -> CampaignSpec:
    arms = [
        Arm(name="model-a", harness=HarnessSpec(kind="command", command=["run"]), model="model-a", k=4),
        Arm(
            name="model-b",
            harness=HarnessSpec(kind="harbor", version="1.2.3", agent="agent-x"),
            model="model-b",
            k=4,
            labels={"tier": "x"},
        ),
    ]
    return CampaignSpec.model_validate({"name": "example", "arms": arms, **kw})


def plan(n: int, *, cancel: int = 0) -> Plan:
    trials = [
        PlannedTrial(
            arm="model-a" if i % 2 else "model-b",
            task=f"task-{i % 3}",
            task_version="a" * 40,
            kind=EvidenceKind.AGENT,
            index=i,
            key=digest_json({"i": i}),
        )
        for i in range(n)
    ]
    return Plan(
        id="pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0K",
        campaign="example",
        spec_hash=digest_json({}),
        create=trials,
        cancel=[f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9C{i}" for i in range(cancel)],
        created_at=NOW,
        expires_at=NOW,
        created_by=Principal(user="alice", role=Role.CONTROLLER),
    )


def test_task_vars(task_version: Callable[..., TaskVersion], bob: Principal) -> None:
    v = task_version(author=bob, labels={"timing": "sensitive"})
    assert task_vars(v) == {
        "name": "toy",
        "version": "a" * 40,
        "labels": {"timing": "sensitive"},
        "author": "bob",
    }
    assert "author" not in task_vars(task_version())


def test_host_vars_drop_unknown_facts() -> None:
    h = host(DiskKind.SSD, labels={"zone": "b"})
    out = host_vars(h, free_slots=1)
    assert out["labels"] == {"profile": "dev", "zone": "b"}  # host labels win over facts labels
    assert out["facts"]["work_disk"]["kind"] is DiskKind.SSD
    assert out["free_slots"] == 1 and out["state"] == "active"
    assert "free_slots" not in host_vars(h)


def test_principal_and_transition_vars(alice_agent: Principal) -> None:
    out = principal_vars(alice_agent)
    assert out["is_agent"] is True and out["is_human"] is False and out["harness"] == "claude-code"
    assert principal_vars(Principal(user="carol", role=Role.OWNER))["is_human"] is True
    t = transition_vars(Verdict.GENUINE_PASS, Verdict.VOID, reason="exploit", decision="D-3")
    assert t == {"from": "GENUINE_PASS", "to": "VOID", "reason": "exploit", "decision": "D-3", "evidence": []}


def test_transition_vars_carry_the_cited_decisions_state(decision: Callable[..., Decision]) -> None:
    proposed = decision(DecisionState.PROPOSED, scope="task:toy")
    t = transition_vars(Verdict.PENDING, Verdict.VOID, decision=proposed, stage="propose")
    assert t["decision"] == "D-1" and t["decision_state"] == "proposed" and t["decision_scope"] == "task:toy"


def test_plan_vars() -> None:
    out = plan_vars(plan(5, cancel=2), est_usd=1.5)
    assert out["create"] == 5 and out["cancel"] == 2 and out["keep"] == 0 and out["tasks"] == 3
    assert out["arms"] == {"model-b": 3, "model-a": 2} and out["kinds"] == {"agent": 5}
    assert out["est_usd"] == 1.5 and "est_usd" not in plan_vars(plan(1))


def test_trial_vars(make_trial: Callable[..., Trial]) -> None:
    out = trial_vars(make_trial())
    assert out["kind"] == "agent" and out["verdict"] == "PENDING" and out["campaign"] == "example"
    assert "host" not in out and "account" not in out


def test_placement_example(
    engine: CelPolicyEngine, task_version: Callable[..., TaskVersion], make_trial: Callable[..., Trial]
) -> None:
    ssd_only = load_policy_file(EXAMPLES / "timing_needs_ssd.cel")
    sensitive = task_version(labels={"timing": "sensitive"})
    plain = task_version()

    def check(version: TaskVersion, kind: DiskKind) -> bool:
        ctx = placement_context(task=version, host=host(kind), trial=make_trial(), campaign=campaign())
        return engine.placement([ssd_only], ctx).eligible

    assert check(sensitive, DiskKind.SSD) is True
    assert check(sensitive, DiskKind.HDD) is False
    assert check(plain, DiskKind.HDD) is True
    ctx = placement_context(task=sensitive, host=host(DiskKind.HDD))
    result = engine.placement([ssd_only], ctx)
    assert result.violated == ["timing_needs_ssd"] and "SSD" in result.reasons[0]


def test_placement_context_shapes(
    task_version: Callable[..., TaskVersion], make_trial: Callable[..., Trial]
) -> None:
    ctx = placement_context(
        task=task_version(), host=host(DiskKind.SSD), trial=make_trial(), campaign=campaign(params={"x": 1})
    )
    assert set(ctx) == {"task", "host", "arm", "trial", "campaign", "params", "launcher"}
    assert ctx["launcher"] == {"user": "alice"}  # whose trial it is
    assert ctx["arm"]["name"] == "model-a" and ctx["params"] == {"x": 1}
    assert ctx["campaign"]["budget"] == {} and ctx["campaign"]["stop_when"] == "complete"
    arm_b = campaign().arm("model-b")
    ctx = placement_context(task=task_version(), host=host(DiskKind.SSD), arm=arm_b)
    assert ctx["arm"]["harness"] == {
        "kind": "harbor",
        "version": "1.2.3",
        "agent": "agent-x",
        "transforms": [],
    }
    assert ctx["arm"]["labels"] == {"tier": "x"} and set(ctx) == {"task", "host", "arm"}


def test_fsync_fact_is_absent_until_measured(
    engine: CelPolicyEngine, task_version: Callable[..., TaskVersion], policy: Callable[..., object]
) -> None:
    fast = policy(
        "fast_disk",
        "placement",
        "has(host.facts.work_disk.fsync_p99_ms) && host.facts.work_disk.fsync_p99_ms <= params.max_ms",
    )
    spec = campaign(params={"max_ms": 5})
    unmeasured = placement_context(task=task_version(), host=host(DiskKind.SSD), campaign=spec)
    measured = placement_context(task=task_version(), host=host(DiskKind.SSD, fsync=2.5), campaign=spec)
    assert engine.placement([fast], unmeasured).eligible is False
    assert engine.placement([fast], measured).eligible is True


@pytest.mark.parametrize(
    ("size", "cancel", "params", "budget", "est_usd", "expected"),
    [
        (3, 0, {"owner_above": 10, "auto_up_to": 4}, {}, None, ApprovalClass.AUTO),
        (6, 0, {"owner_above": 10, "auto_up_to": 4}, {}, None, ApprovalClass.CONTROLLER),
        (3, 1, {"owner_above": 10, "auto_up_to": 4}, {}, None, ApprovalClass.CONTROLLER),
        (11, 0, {"owner_above": 10, "auto_up_to": 4}, {}, None, ApprovalClass.OWNER),
        # no cost clause (A1): nacra has no plan cost estimate, so one a caller passes changes nothing
        (3, 0, {}, {"max_usd": 2.0}, 5.0, ApprovalClass.CONTROLLER),
        (3, 0, {}, {"max_usd": 20.0}, 5.0, ApprovalClass.CONTROLLER),
        (50, 0, {}, {}, None, ApprovalClass.CONTROLLER),
    ],
)
def test_approval_example(
    engine: CelPolicyEngine,
    size: int,
    cancel: int,
    params: dict[str, int],
    budget: dict[str, float],
    est_usd: float | None,
    expected: ApprovalClass,
) -> None:
    rule = load_policy_file(EXAMPLES / "large_plan_needs_owner.cel")
    ctx = approval_context(
        plan=plan(size, cancel=cancel),
        campaign=campaign(params=params, budget=budget),
        principal=Principal(user="alice", role=Role.CONTROLLER),
        est_usd=est_usd,
    )
    decision = engine.approval([rule], ctx)
    assert decision.approval is expected, decision.results


def test_qualify_example(engine: CelPolicyEngine, task_version: Callable[..., TaskVersion]) -> None:
    band = load_policy_file(EXAMPLES / "pass_rate_band.cel")
    ctx = qualify_context(task=task_version(), campaign=campaign(params={"x": 0.5, "y": 0.5}))
    arms = {
        "model-a": ArmStats(arm="model-a", planned=4, genuine_pass=3, genuine_fail=1),
        "model-b": ArmStats(arm="model-b", planned=4, genuine_pass=1, genuine_fail=3),
    }
    assert engine.qualify([band], arms, ctx) is True
    arms["model-b"] = ArmStats(arm="model-b", planned=4, genuine_pass=4)
    assert engine.qualify([band], arms, ctx) is False
    # nothing counted for model-b yet: the example requires counted trials on both arms
    arms["model-b"] = ArmStats(arm="model-b", planned=4, pending=4)
    assert engine.qualify([band], arms, ctx) is False
    assert engine.decided([band], arms, ctx) is False


def test_verdict_context_extra_cannot_override_the_proposal(
    make_trial: Callable[..., Trial], alice: Principal
) -> None:
    ctx = verdict_context(
        trial=make_trial(),
        to=Verdict.VOID,
        principal=alice,
        reason="x",
        extra={
            "params": {"x": 1},
            "transition": {"to": "GENUINE_PASS"},
            "arm": {"name": "model-a", "labels": {}},
        },
    )
    assert ctx["transition"]["to"] == "VOID" and ctx["params"] == {"x": 1} and ctx["arm"]["labels"] == {}


def test_own_hosts_only_example(
    engine: CelPolicyEngine, task_version: Callable[..., TaskVersion], make_trial: Callable[..., Trial]
) -> None:
    """The launcher-side counterpart of worker.accept_from: placement policies see who registered
    the host (``host.user``), whom it accepts and whose trial it is (``launcher.user``)."""
    from nacra.core.models import Principal, Role

    own = load_policy_file(EXAMPLES / "own_hosts_only.cel")

    def runs_on(
        registered_by: str | None, *, trial: Trial | None = None, launcher: str | None = None
    ) -> bool:
        h = host(DiskKind.SSD).model_copy(
            update={
                "registered_by": Principal(user=registered_by, role=Role.WORKER) if registered_by else None,
                "accepts": ["*"],
            }
        )
        ctx = placement_context(task=task_version(), host=h, trial=trial, launcher=launcher)
        assert ctx["host"]["accepts"] == ["*"]
        return engine.placement([own], ctx).eligible

    alices = make_trial()  # launched by alice
    assert runs_on("alice", trial=alices) is True
    assert runs_on("bob", trial=alices) is False  # bob's worker accepts everyone; alice said no
    assert runs_on(None, trial=alices) is False  # a host of unknown owner never qualifies
    assert runs_on("bob", launcher="bob") is True  # a hypothetical trial of the caller


def test_approval_context_has_params_before(engine: CelPolicyEngine) -> None:
    """R4-1 (C02): approval policies see the applied campaign's params and budget and which keys a
    plan's spec changes, so a user can write a guard that only an owner may move a threshold of."""
    from nacra.core.models import Budget, Policy, PolicyHook
    from nacra.policy.engine import policy_hash

    applied = campaign(params={"owner_above": 2, "x": 1}, budget={"max_trials": 10})
    changed = campaign(params={"owner_above": 100000, "x": 1.0}, budget={"max_trials": 10, "max_usd": 5.0})
    ctx = approval_context(
        plan=plan(6),
        campaign=changed,
        params_before=applied.params,
        budget_before=applied.budget,
    )
    p = ctx["plan"]
    assert p["params_before"] == {"owner_above": 2, "x": 1} and p["budget_before"] == {"max_trials": 10}
    assert p["params_changed"] == ["owner_above", "x"]  # 1 -> 1.0 changes the type
    assert p["budget_changed"] == ["max_usd"]
    fresh = approval_context(plan=plan(1), campaign=campaign(params={"y": 1}, budget=Budget()))["plan"]
    assert fresh["params_before"] == {} and fresh["params_changed"] == ["y"] and fresh["budget_changed"] == []
    source = "'owner_above' in plan.params_changed ? 'owner' : 'controller'"
    guard = Policy(name="threshold_guard", hook=PolicyHook.APPROVAL, source=source, hash=policy_hash(source))
    assert engine.approval([guard], ctx).approval is ApprovalClass.OWNER
