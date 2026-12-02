"""PolicyVerdictMachine: the transition table, the built-in invariants and verdict/confirm policies."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from nacra.core.errors import Conflict, InvalidRequest, PolicyDenied
from nacra.core.interfaces import VerdictMachine
from nacra.core.models import (
    AttemptRecord,
    Classification,
    ClassKind,
    Decision,
    DecisionState,
    EvidenceKind,
    Outcome,
    OutcomeStatus,
    Policy,
    Principal,
    Role,
    TaskSubtree,
    TaskVersion,
    Trial,
    TrialState,
    Verdict,
    VerdictRecord,
)
from nacra.policy import (
    RULE_DECISION,
    RULE_EVIDENCE,
    RULE_RATIFY_ROLE,
    RULE_REWARD,
    RULE_TRANSITION,
    CelPolicyEngine,
    PolicyVerdictMachine,
    derive_verdict,
    load_policy_file,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"

OK = Classification(kind=ClassKind.OK)
PASSED = Outcome(status=OutcomeStatus.COMPLETED, reward=1.0, passed=True)
FAILED = Outcome(status=OutcomeStatus.COMPLETED, reward=0.0, passed=False)


def test_implements_protocol(machine: PolicyVerdictMachine) -> None:
    assert isinstance(machine, VerdictMachine)


# ----------------------------------------------------------------------------------- from_outcome


@pytest.mark.parametrize(
    ("outcome", "classification", "verdict", "reason"),
    [
        (PASSED, OK, Verdict.GENUINE_PASS, None),
        (FAILED, OK, Verdict.GENUINE_FAIL, None),
        (Outcome(status=OutcomeStatus.TIMEOUT, passed=None), OK, Verdict.PENDING, None),
        (Outcome(status=OutcomeStatus.TIMEOUT, passed=True, reward=1.0), OK, Verdict.PENDING, None),
        (Outcome(status=OutcomeStatus.ERROR, passed=True), OK, Verdict.PENDING, None),
        (
            FAILED,
            Classification(kind=ClassKind.INFRA, reason="quota", retryable=True),
            Verdict.INFRA,
            "quota",
        ),
        (
            PASSED,
            Classification(kind=ClassKind.VOID, reason="verifier-crash"),
            Verdict.VOID,
            "verifier-crash",
        ),
    ],
)
def test_derive_verdict(
    outcome: Outcome, classification: Classification, verdict: Verdict, reason: str | None
) -> None:
    assert derive_verdict(outcome, classification) == (verdict, reason)


def test_infra_and_void_carry_no_reward_never_zero(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    trial = make_trial()
    infra = Classification(kind=ClassKind.INFRA, reason="image-pull")
    record = machine.from_outcome(trial, FAILED, infra, confirm_policies=[], now=now)
    assert record.verdict is Verdict.INFRA and record.reward is None and record.reason == "image-pull"
    void = Classification(kind=ClassKind.VOID, reason="verifier-crash")
    record = machine.from_outcome(trial, FAILED, void, confirm_policies=[], now=now)
    assert record.verdict is Verdict.VOID and record.reward is None


def test_genuine_outcome_is_a_proposal_without_confirm(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    record = machine.from_outcome(make_trial(), PASSED, OK, confirm_policies=[], now=now)
    assert record.verdict is Verdict.GENUINE_PASS and record.reward == 1.0
    assert record.previous is Verdict.PENDING and not record.ratified
    assert record.proposed_by == Principal.system()
    record = machine.from_outcome(make_trial(), FAILED, OK, confirm_policies=[], now=now)
    assert record.verdict is Verdict.GENUINE_FAIL and record.reward == 0.0  # a genuine 0 is a real reward


def test_confirm_policy_ratifies(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    confirm = load_policy_file(EXAMPLES / "confirm_completed.cel")
    worker = Principal(user="alice", role=Role.WORKER, host="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F")
    record = machine.from_outcome(
        make_trial(), PASSED, OK, confirm_policies=[confirm], now=now, proposed_by=worker
    )
    assert record.ratified_by == Principal.system() and record.confirm_policy == "confirm_completed"
    assert record.proposed_by == worker and record.policy_hashes == [confirm.hash]
    timeout = Outcome(status=OutcomeStatus.TIMEOUT, reward=0.0, passed=False)
    record = machine.from_outcome(make_trial(), timeout, OK, confirm_policies=[confirm], now=now)
    assert record.verdict is Verdict.PENDING  # only a completed outcome proposes GENUINE_*
    assert not record.ratified and record.confirm_policy is None and record.policy_hashes == []


@pytest.mark.parametrize("status", [OutcomeStatus.TIMEOUT, OutcomeStatus.ERROR, OutcomeStatus.CANCELLED])
def test_a_passed_flag_on_an_unfinished_run_is_never_confirmed(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    policy: Callable[..., Policy],
    now: datetime,
    status: OutcomeStatus,
) -> None:
    """A run that timed out (or errored) after writing passed=true stays PENDING: neither
    confirm_completed nor a confirm policy of ``true`` ratifies a GENUINE_PASS from it."""
    confirm = load_policy_file(EXAMPLES / "confirm_completed.cel")
    always = policy("always", "confirm", "true")
    hung = Outcome(status=status, reward=1.0, passed=True)
    record = machine.from_outcome(make_trial(), hung, OK, confirm_policies=[confirm, always], now=now)
    assert record.verdict is Verdict.PENDING and record.reward is None and not record.ratified


def test_confirm_any_true_and_errors_reported(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    policy: Callable[..., Policy],
    now: datetime,
) -> None:
    broken = policy("broken", "confirm", "outcome.nope == 1")
    yes = policy("yes", "confirm", "outcome.passed")
    record, results = machine.derive(make_trial(), PASSED, OK, confirm_policies=[broken, yes], now=now)
    assert record.confirm_policy == "yes" and record.policy_hashes == [broken.hash, yes.hash]
    assert results[0].error and results[1].value is True


def test_pending_outcome_is_not_confirmed(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    policy: Callable[..., Policy],
    now: datetime,
) -> None:
    always = policy("always", "confirm", "true")
    unknown = Outcome(status=OutcomeStatus.COMPLETED, reward=0.5)
    record = machine.from_outcome(make_trial(), unknown, OK, confirm_policies=[always], now=now)
    assert record.verdict is Verdict.PENDING and record.reward is None
    assert not record.ratified and record.policy_hashes == []


def test_confirm_context_provider(
    engine: CelPolicyEngine, make_trial: Callable[..., Trial], policy: Callable[..., Policy], now: datetime
) -> None:
    machine = PolicyVerdictMachine(engine, context=lambda trial: {"params": {"min_reward": 0.5}})
    good_enough = policy("good_enough", "confirm", "outcome.reward >= params.min_reward")
    assert machine.from_outcome(make_trial(), PASSED, OK, confirm_policies=[good_enough], now=now).ratified
    low = Outcome(status=OutcomeStatus.COMPLETED, reward=0.25, passed=True)
    assert not machine.from_outcome(make_trial(), low, OK, confirm_policies=[good_enough], now=now).ratified


def test_outcome_on_a_decided_trial(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    with pytest.raises(PolicyDenied) as info:
        machine.from_outcome(
            make_trial(Verdict.GENUINE_PASS, outcome=PASSED), FAILED, OK, confirm_policies=[], now=now
        )
    assert info.value.rule == RULE_TRANSITION
    # STALE and INFRA go back through PENDING without a decision (rerun / retry)
    for current in (Verdict.STALE, Verdict.INFRA):
        record = machine.from_outcome(make_trial(current), PASSED, OK, confirm_policies=[], now=now)
        assert record.verdict is Verdict.GENUINE_PASS and record.previous is current
    with pytest.raises(PolicyDenied):  # VOID -> PENDING needs a decision
        machine.from_outcome(make_trial(Verdict.VOID), PASSED, OK, confirm_policies=[], now=now)


# --------------------------------------------------------------------------------------- propose


def test_propose(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    policy: Callable[..., Policy],
    now: datetime,
) -> None:
    always = policy("always", "verdict", "true")
    trial = make_trial(outcome=PASSED)
    record = machine.propose(
        trial,
        Verdict.GENUINE_PASS,
        principal=bob,
        reason=None,
        evidence=["output/log.txt"],
        decision=None,
        policies=[always],
        task_version=task_version(),
        now=now,
    )
    assert record.verdict is Verdict.GENUINE_PASS and record.reward == 1.0 and not record.ratified
    assert record.previous is Verdict.PENDING and record.proposed_by == bob
    assert record.evidence == ["output/log.txt"] and record.policy_hashes == [always.hash]
    # a VOID proposal never carries the outcome's reward
    record = machine.propose(
        trial,
        Verdict.VOID,
        principal=bob,
        reason="exploit",
        evidence=[],
        decision=None,
        policies=[],
        task_version=task_version(),
        now=now,
    )
    assert record.reward is None


@pytest.mark.parametrize(
    ("current", "target", "fix"),
    [
        (Verdict.PENDING, Verdict.STALE, "From PENDING"),
        (Verdict.GENUINE_PASS, Verdict.GENUINE_PASS, "already has verdict GENUINE_PASS"),
        (Verdict.INFRA, Verdict.GENUINE_PASS, "From INFRA"),
    ],
)
def test_propose_invalid_transition(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
    current: Verdict,
    target: Verdict,
    fix: str,
) -> None:
    with pytest.raises(PolicyDenied) as info:
        machine.propose(
            make_trial(current, outcome=PASSED),
            target,
            principal=bob,
            reason="r",
            evidence=[],
            decision=None,
            policies=[],
            task_version=task_version(),
            now=now,
        )
    assert info.value.rule == RULE_TRANSITION and fix in info.value.fix


def test_void_and_infra_need_a_reason(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
) -> None:
    for verdict in (Verdict.VOID, Verdict.INFRA):
        with pytest.raises(InvalidRequest, match="needs a reason"):
            machine.propose(
                make_trial(),
                verdict,
                principal=bob,
                reason=None,
                evidence=[],
                decision=None,
                policies=[],
                task_version=task_version(),
                now=now,
            )


def _propose_void(
    machine: PolicyVerdictMachine,
    trial: Trial,
    version: TaskVersion,
    who: Principal,
    decision: Decision | None,
    now: datetime,
) -> VerdictRecord:
    return machine.propose(
        trial,
        Verdict.VOID,
        principal=who,
        reason="verifier accepted a shortcut",
        evidence=[],
        decision=decision,
        policies=[],
        task_version=version,
        now=now,
    )


def test_voiding_a_graded_pass_needs_a_ratified_decision(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    alice_agent: Principal,
    now: datetime,
) -> None:
    trial = make_trial(Verdict.GENUINE_PASS, outcome=PASSED, reward=1.0)
    version = task_version()
    for cited, message in [
        (None, "needs a ratified decision"),
        (decision(DecisionState.PROPOSED), "D-1 is proposed"),
        (decision(DecisionState.REJECTED), "is rejected"),
        (decision(scope="task:other"), "does not apply"),
        (decision(scope="campaign:other"), "does not apply"),
    ]:
        with pytest.raises(PolicyDenied) as info:
            _propose_void(machine, trial, version, alice_agent, cited, now)
        assert info.value.rule == RULE_DECISION and message in info.value.message, message
        assert info.value.fix
    for scope in ("global", "task:toy", "campaign:example"):
        record = _propose_void(machine, trial, version, alice_agent, decision(scope=scope), now)
        assert record.decision == "D-1" and record.reward is None and record.previous is Verdict.GENUINE_PASS


def test_cited_decision_must_be_current_on_any_edge(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    bob: Principal,
    now: datetime,
) -> None:
    with pytest.raises(PolicyDenied) as info:
        _propose_void(machine, make_trial(), task_version(), bob, decision(DecisionState.SUPERSEDED), now)
    assert info.value.rule == RULE_DECISION
    # PENDING -> VOID needs no decision; a proposed one may be cited
    record = _propose_void(machine, make_trial(), task_version(), bob, decision(DecisionState.PROPOSED), now)
    assert record.decision == "D-1"


def test_verdict_policies(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    alice: Principal,
    alice_agent: Principal,
    now: datetime,
) -> None:
    rule = load_policy_file(EXAMPLES / "agent_void_cites_decision.cel")
    trial, version = make_trial(), task_version()

    def propose(who: Principal, cited: Decision | None) -> VerdictRecord:
        return machine.propose(
            trial,
            Verdict.VOID,
            principal=who,
            reason="bad task state",
            evidence=[],
            decision=cited,
            policies=[rule],
            task_version=version,
            now=now,
        )

    with pytest.raises(PolicyDenied) as info:
        propose(alice_agent, None)
    assert info.value.rule == "agent_void_cites_decision"
    # the policy's own fix, attributed: it is its writer's text, not the system's
    attributed = "(fix from policy 'agent_void_cites_decision', written by a policy file)"
    assert info.value.fix == f"{rule.fix} {attributed}"
    assert info.value.details["policy_hash"] == rule.hash
    assert propose(alice_agent, decision()).policy_hashes == [rule.hash]
    assert propose(alice, None).verdict is Verdict.VOID  # humans are not bound by this example
    with pytest.raises(PolicyDenied) as info:  # a cited decision that is only proposed is not enough
        propose(alice_agent, decision(DecisionState.PROPOSED))
    assert info.value.rule == "agent_void_cites_decision"


def test_verdict_policies_see_the_cited_decisions_state_and_scope(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    policy: Callable[..., Policy],
    alice_agent: Principal,
    now: datetime,
) -> None:
    """A user's verdict policy can require the cited decision to be ratified (the core asks for that
    only on edges that need a decision)."""
    ratified_only = policy(
        "cites_ratified",
        "verdict",
        '!has(transition.decision) || (transition.decision_state == "ratified"'
        ' && transition.decision_scope == "task:toy")',
        fix="Have a human owner ratify the decision first.",
    )
    trial, version = make_trial(), task_version()

    def propose(cited: Decision) -> VerdictRecord:
        return machine.propose(
            trial,
            Verdict.VOID,
            principal=alice_agent,
            reason="bad task state",
            evidence=[],
            decision=cited,
            policies=[ratified_only],
            task_version=version,
            now=now,
        )

    with pytest.raises(PolicyDenied) as info:
        propose(decision(DecisionState.PROPOSED, scope="task:toy"))
    assert info.value.rule == "cites_ratified"
    assert propose(decision(scope="task:toy")).decision == "D-1"


def test_genuine_needs_ok_outcome_example(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    alice_agent: Principal,
    now: datetime,
) -> None:
    """The stricter rule for GENUINE_* verdicts is a documented example policy, not a core default."""
    rule = load_policy_file(EXAMPLES / "genuine_needs_ok_outcome.cel")
    errored = Outcome(status=OutcomeStatus.ERROR, passed=None)
    voided = make_trial(outcome=errored).model_copy(
        update={"classification": Classification(kind=ClassKind.VOID, reason="verifier-broken")}
    )
    graded = make_trial(outcome=PASSED).model_copy(update={"classification": OK})

    def propose(trial: Trial, verdict: Verdict, reason: str | None = None) -> VerdictRecord:
        return machine.propose(
            trial,
            verdict,
            principal=alice_agent,
            reason=reason,
            evidence=[],
            decision=None,
            policies=[rule],
            task_version=task_version(),
            now=now,
        )

    with pytest.raises(PolicyDenied) as info:
        propose(voided, Verdict.GENUINE_PASS)
    assert info.value.rule == "genuine_needs_ok_outcome"
    assert info.value.fix.startswith(f"{rule.fix} (fix from policy")
    assert propose(voided, Verdict.VOID, "verifier-broken").verdict is Verdict.VOID
    assert propose(graded, Verdict.GENUINE_PASS).reward == 1.0
    # R8-MCP-4: an outcome that did not complete is refused though the adapter classified it ok and
    # it carries a reward (the proposal warning names this policy for it)
    for status in (OutcomeStatus.ERROR, OutcomeStatus.TIMEOUT):
        unfinished = Outcome(status=status, passed=True, reward=1.0)
        trial = make_trial(outcome=unfinished).model_copy(update={"classification": OK})
        with pytest.raises(PolicyDenied) as info:
            propose(trial, Verdict.GENUINE_PASS)
        assert info.value.rule == "genuine_needs_ok_outcome"
    assert "status completed" in rule.description


def test_propose_checks_the_task_version(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
) -> None:
    with pytest.raises(InvalidRequest, match="is not the version"):
        _propose_void(machine, make_trial(), task_version(id="b" * 40), bob, None, now)


@pytest.mark.parametrize(
    "state",
    [TrialState.QUEUED, TrialState.RUNNING, TrialState.FAILED, TrialState.QUARANTINED, TrialState.CANCELLED],
)
def test_genuine_verdicts_need_a_committed_outcome(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
    state: TrialState,
) -> None:
    """core.verdict.evidence: an outcome alone is not enough, the trial must have committed it."""

    def propose(trial: Trial, verdict: Verdict) -> VerdictRecord:
        return machine.propose(
            trial,
            verdict,
            principal=bob,
            reason=None,
            evidence=[],
            decision=None,
            policies=[],
            task_version=task_version(),
            now=now,
        )

    trial = make_trial(outcome=PASSED, state=state)
    for verdict in (Verdict.GENUINE_PASS, Verdict.GENUINE_FAIL):
        with pytest.raises(PolicyDenied) as info:
            propose(trial, verdict)
        assert info.value.rule == RULE_EVIDENCE and info.value.details["state"] == state.value
        assert "committed" in info.value.fix
    # VOID needs no graded run: a trial that produced an outcome can still be voided
    assert _propose_void(machine, trial, task_version(), bob, None, now).verdict is Verdict.VOID
    assert propose(make_trial(outcome=PASSED), Verdict.GENUINE_PASS).reward == 1.0  # committed


def test_a_cancelled_trial_that_never_produced_an_outcome_takes_no_proposal(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
) -> None:
    never_ran = make_trial(state=TrialState.CANCELLED)
    with pytest.raises(PolicyDenied) as info:
        _propose_void(machine, never_ran, task_version(), bob, None, now)
    assert info.value.rule == RULE_EVIDENCE
    assert "cancelled before it produced an outcome" in info.value.message
    committed_without_outcome = make_trial(state=TrialState.COMMITTED)
    with pytest.raises(PolicyDenied, match="has no outcome"):
        machine.propose(
            committed_without_outcome,
            Verdict.GENUINE_FAIL,
            principal=bob,
            reason=None,
            evidence=[],
            decision=None,
            policies=[],
            task_version=task_version(),
            now=now,
        )
    # an earlier attempt that produced an outcome is something to judge
    attempt = AttemptRecord(attempt=1, outcome=FAILED, reason="lease_lost", ended_at=now)
    ran_once = never_ran.model_copy(update={"history": [attempt], "attempt": 2})
    assert _propose_void(machine, ran_once, task_version(), bob, None, now).verdict is Verdict.VOID


# ---------------------------------------------------------------------------------------- ratify


def _proposal(
    machine: PolicyVerdictMachine, trial: Trial, version: TaskVersion, who: Principal, now: datetime
) -> VerdictRecord:
    return machine.propose(
        trial,
        Verdict.GENUINE_PASS,
        principal=who,
        reason=None,
        evidence=[],
        decision=None,
        policies=[],
        task_version=version,
        now=now,
    )


def test_human_owner_ratifies(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    alice_agent: Principal,
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    trial = make_trial(outcome=PASSED)
    version = task_version(author=bob)
    proposal = _proposal(machine, trial, version, alice_agent, now)
    later = now.replace(hour=9)
    record = machine.ratify(trial, proposal, principal=carol, decision=None, task_version=version, now=later)
    assert record.ratified_by == carol and record.proposed_by == alice_agent and record.at == later
    assert record.verdict is Verdict.GENUINE_PASS and record.reward == 1.0


@pytest.mark.parametrize(
    "who",
    [
        Principal(
            user="carol", role=Role.OWNER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0G", harness="codex"
        ),
        Principal(user="carol", role=Role.AUDITOR),
        Principal(user="carol", role=Role.CONTROLLER),
        Principal.system(),
        Principal(user="carol", role=Role.WORKER, host="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F"),
    ],
)
def test_only_human_owners_ratify(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    now: datetime,
    who: Principal,
) -> None:
    trial, version = make_trial(outcome=PASSED), task_version()
    proposal = _proposal(machine, trial, version, bob, now)
    with pytest.raises(PolicyDenied) as info:
        machine.ratify(trial, proposal, principal=who, decision=None, task_version=version, now=now)
    assert info.value.rule == RULE_RATIFY_ROLE


def test_a_solo_owner_ratifies_verdicts_on_versions_they_authored(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    # The core imposes no separation of duties: the only human of a solo install can ratify.
    trial = make_trial(outcome=PASSED)
    version = task_version(author=carol)
    proposal = _proposal(machine, trial, version, bob, now)
    record = machine.ratify(trial, proposal, principal=carol, decision=None, task_version=version, now=now)
    assert record.ratified_by == carol and record.verdict is Verdict.GENUINE_PASS


def test_separation_of_duties_is_a_user_verdict_policy_checked_at_ratify(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    rule = load_policy_file(EXAMPLES / "ratify_by_another_user.cel")
    trial = make_trial(outcome=PASSED)
    carols_agent = Principal(user="carol", role=Role.BUILDER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0H")
    dave = Principal(user="dave", role=Role.OWNER)
    for author in (carol, carols_agent):
        version = task_version(author=author)
        # proposing is unaffected (the policy only constrains the ratify stage)
        proposal = machine.propose(
            trial,
            Verdict.GENUINE_PASS,
            principal=bob,
            reason=None,
            evidence=[],
            decision=None,
            policies=[rule],
            task_version=version,
            now=now,
        )
        with pytest.raises(PolicyDenied) as info:
            machine.ratify(
                trial,
                proposal,
                principal=carol,
                decision=None,
                task_version=version,
                now=now,
                policies=[rule],
            )
        assert info.value.rule == "ratify_by_another_user" and "another owner" in info.value.fix
        record = machine.ratify(
            trial, proposal, principal=dave, decision=None, task_version=version, now=now, policies=[rule]
        )
        assert record.ratified_by == dave and rule.hash in record.policy_hashes


def test_ratify_decision_denial_has_a_cli_form(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    """R6 C36: the denial of a ratify without the decision the change needs gives the CLI form."""
    trial = make_trial(Verdict.GENUINE_PASS, outcome=PASSED, reward=1.0)
    version = task_version()
    proposal = _propose_void(machine, trial, version, bob, decision(), now)
    with pytest.raises(PolicyDenied) as info:
        machine.ratify(trial, proposal, principal=carol, decision=None, task_version=version, now=now)
    assert f"(CLI: nacra verdict ratify {trial.id} --verdict VOID --decision D-1)" in info.value.fix


def test_ratify_needs_decision_edge(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    decision: Callable[..., Decision],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    trial = make_trial(Verdict.GENUINE_PASS, outcome=PASSED, reward=1.0)
    version = task_version()
    proposal = _propose_void(machine, trial, version, bob, decision(), now)
    with pytest.raises(PolicyDenied) as info:
        machine.ratify(trial, proposal, principal=carol, decision=None, task_version=version, now=now)
    assert info.value.rule == RULE_DECISION and "D-1" in info.value.fix
    with pytest.raises(PolicyDenied):
        machine.ratify(
            trial,
            proposal,
            principal=carol,
            decision=decision(DecisionState.PROPOSED),
            task_version=version,
            now=now,
        )
    record = machine.ratify(
        trial, proposal, principal=carol, decision=decision(), task_version=version, now=now
    )
    assert record.verdict is Verdict.VOID and record.reward is None and record.decision == "D-1"
    other = machine.ratify(
        trial, proposal, principal=carol, decision=decision(id="D-2"), task_version=version, now=now
    )
    assert other.decision == "D-2"


def test_ratify_rejects_records_with_reward_on_void(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    trial = make_trial(outcome=FAILED)
    forged = VerdictRecord.model_construct(
        trial=trial.id,
        verdict=Verdict.VOID,
        reason="bad",
        reward=0.0,
        previous=Verdict.PENDING,
        proposed_by=bob,
        ratified_by=None,
        confirm_policy=None,
        decision=None,
        evidence=[],
        policy_hashes=[],
        at=now,
    )
    with pytest.raises(PolicyDenied) as info:
        machine.ratify(trial, forged, principal=carol, decision=None, task_version=task_version(), now=now)
    assert info.value.rule == RULE_REWARD


def test_ratify_conflicts(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    trial, version = make_trial(outcome=PASSED), task_version()
    proposal = _proposal(machine, trial, version, bob, now)
    ratified = machine.ratify(trial, proposal, principal=carol, decision=None, task_version=version, now=now)
    with pytest.raises(Conflict, match="already ratified"):
        machine.ratify(trial, ratified, principal=carol, decision=None, task_version=version, now=now)
    moved = trial.model_copy(update={"verdict": Verdict.INFRA})
    with pytest.raises(Conflict) as info:
        machine.ratify(moved, proposal, principal=carol, decision=None, task_version=version, now=now)
    assert info.value.details["current"] == "INFRA" and info.value.details["expected"] == "PENDING"
    other = make_trial(id="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0J")
    with pytest.raises(InvalidRequest):
        machine.ratify(other, proposal, principal=carol, decision=None, task_version=version, now=now)


# ------------------------------------------------------------------------------------ mark_stale


def test_mark_stale(machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime) -> None:
    ids = iter(f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9C{c}" for c in "0123456789")
    agent = make_trial(Verdict.GENUINE_PASS, id=next(ids), outcome=PASSED, reward=1.0)
    oracle = make_trial(
        Verdict.GENUINE_FAIL, id=next(ids), kind=EvidenceKind.ORACLE, outcome=FAILED, reward=0.0
    )
    nop = make_trial(Verdict.GENUINE_FAIL, id=next(ids), kind=EvidenceKind.NOP, outcome=FAILED, reward=0.0)
    pending = make_trial(id=next(ids))
    void = make_trial(Verdict.VOID, id=next(ids))
    trials = [agent, oracle, nop, pending, void]

    def stale(changed: set[TaskSubtree]) -> dict[str, str | None]:
        return {r.trial: r.reason for r in machine.mark_stale(trials, changed=changed, now=now)}

    assert stale({TaskSubtree.SOLUTION}) == {oracle.id: "changed: solution"}
    assert stale({TaskSubtree.INSTRUCTION}) == {agent.id: "changed: instruction"}
    assert stale({TaskSubtree.TESTS, TaskSubtree.ENVIRONMENT}) == {
        agent.id: "changed: environment, tests",
        oracle.id: "changed: environment, tests",
        nop.id: "changed: environment, tests",
    }
    assert stale(set()) == {}
    records = machine.mark_stale(trials, changed={TaskSubtree.CONFIG}, now=now)
    assert [r.trial for r in records] == [agent.id]
    (record,) = records
    assert (
        record.verdict is Verdict.STALE and record.reward is None and record.previous is Verdict.GENUINE_PASS
    )
    assert record.ratified_by == Principal.system() and record.at == now


# ------------------------------------------------------------------------------------- retry


AGENT = Principal(user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")


def test_retry_resets_infra_through_the_table_and_the_users_policies(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    policy: Callable[..., Policy],
    now: datetime,
) -> None:
    infra = make_trial(Verdict.INFRA).model_copy(update={"verdict_by": Principal.system()})
    record = machine.retry(
        infra, principal=AGENT, reason="retry", policies=[], task_version=task_version(), now=now
    )
    assert (record.previous, record.verdict, record.ratified_by) == (
        Verdict.INFRA,
        Verdict.PENDING,
        Principal.system(),
    )
    assert record.proposed_by == AGENT and record.reward is None
    owners_only = policy(
        "owner_resets_infra",
        "verdict",
        'transition.stage != "retry" || principal.is_human',
        fix="ask a human",
    )
    with pytest.raises(PolicyDenied) as err:
        machine.retry(
            infra,
            principal=AGENT,
            reason="retry",
            policies=[owners_only],
            task_version=task_version(),
            now=now,
        )
    assert err.value.rule == "owner_resets_infra"
    human = Principal(user="alice", role=Role.CONTROLLER)
    ok = machine.retry(
        infra, principal=human, reason="retry", policies=[owners_only], task_version=task_version(), now=now
    )
    assert ok.policy_hashes == [owners_only.hash]
    with pytest.raises(PolicyDenied) as err:
        machine.retry(
            make_trial(Verdict.VOID),
            principal=human,
            reason="retry",
            policies=[],
            task_version=task_version(),
            now=now,
        )
    assert err.value.rule == RULE_TRANSITION


def test_only_a_human_owner_retries_away_an_infra_verdict_a_human_ratified(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    now: datetime,
) -> None:
    ratified = make_trial(Verdict.INFRA).model_copy(
        update={"verdict_by": Principal(user="carol", role=Role.OWNER)}
    )
    for who in (AGENT, Principal(user="alice", role=Role.CONTROLLER)):
        with pytest.raises(PolicyDenied) as err:
            machine.retry(
                ratified, principal=who, reason="retry", policies=[], task_version=task_version(), now=now
            )
        assert err.value.rule == RULE_RATIFY_ROLE and "carol" in err.value.message
    owner = Principal(user="alice", role=Role.OWNER)
    assert (
        machine.retry(
            ratified, principal=owner, reason="retry", policies=[], task_version=task_version(), now=now
        ).verdict
        is Verdict.PENDING
    )


def test_an_overturn_against_the_outcome_is_flagged_and_warned(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    alice_agent: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    """R4-MCP-1 (C15): GENUINE_* keeps the adapter's raw reward even when the verdict overturns the
    grade (no built-in verdict-to-reward mapping), so the record says so: contradicts_outcome."""
    from nacra.policy.verdicts import contradicts_outcome

    passed = make_trial(outcome=PASSED)
    version = task_version()
    record = machine.propose(
        passed,
        Verdict.GENUINE_FAIL,
        principal=alice_agent,
        reason="the tests were skipped",
        evidence=[],
        decision=None,
        policies=[],
        task_version=version,
        now=now,
    )
    assert record.reward == 1.0 and record.contradicts_outcome  # the raw reward, flagged
    ratified = machine.ratify(passed, record, principal=carol, decision=None, task_version=version, now=now)
    assert ratified.contradicts_outcome and ratified.reward == 1.0
    assert not _proposal(machine, passed, version, alice_agent, now).contradicts_outcome
    assert contradicts_outcome(make_trial(outcome=FAILED), Verdict.GENUINE_PASS)
    unknown = make_trial(outcome=Outcome(status=OutcomeStatus.COMPLETED, reward=0.5))
    assert not contradicts_outcome(unknown, Verdict.GENUINE_FAIL) and not contradicts_outcome(
        passed, Verdict.VOID
    )


def test_a_reason_a_reader_cannot_see_is_no_reason(
    machine: PolicyVerdictMachine,
    make_trial: Callable[..., Trial],
    task_version: Callable[..., TaskVersion],
    bob: Principal,
    carol: Principal,
    now: datetime,
) -> None:
    """Round-6 merge (C26 follow-up): a VOID or INFRA proposal whose reason holds nothing a reader
    can see (spaces, zero-width or other invisible characters) has no reason, as an adapter's
    classification reason of that kind is blank, and such a stored proposal is not ratified; a reason
    with visible text and a joiner in it is kept as it is."""
    for reason in ("\u200b\u200b", "   ", "\u2060\u200d\ufeff"):
        with pytest.raises(InvalidRequest, match="needs a reason") as info:
            machine.propose(
                make_trial(),
                Verdict.VOID,
                principal=bob,
                reason=reason,
                evidence=[],
                decision=None,
                policies=[],
                task_version=task_version(),
                now=now,
            )
        assert info.value.details["field"] == "reason" and "invisible" in info.value.message
        assert "reader can see" in info.value.details["fix"]
    kept = machine.propose(
        make_trial(),
        Verdict.INFRA,
        principal=bob,
        reason="flaky\u200dhost",
        evidence=[],
        decision=None,
        policies=[],
        task_version=task_version(),
        now=now,
    )
    assert kept.reason == "flaky\u200dhost"
    stored = kept.model_copy(update={"verdict": Verdict.VOID, "reason": "\u200b"})  # loads, as stored
    with pytest.raises(InvalidRequest, match="needs a reason"):
        machine.ratify(
            make_trial(), stored, principal=carol, decision=None, task_version=task_version(), now=now
        )


def test_confirm_adapter_infra_void_example(
    machine: PolicyVerdictMachine, make_trial: Callable[..., Trial], now: datetime
) -> None:
    """Item I4: the example confirm policy ratifies the adapter's own VOID and non-retryable INFRA,
    and nothing else (a GENUINE proposal stays a proposal)."""
    confirm = load_policy_file(EXAMPLES / "confirm_adapter_infra_void.cel")
    errored = Outcome(status=OutcomeStatus.ERROR)
    for classification, ratified in (
        (Classification(kind=ClassKind.VOID, reason="bad-app"), True),
        (Classification(kind=ClassKind.INFRA, reason="env-start"), True),
        (Classification(kind=ClassKind.INFRA, reason="quota", retryable=True), False),
    ):
        record = machine.from_outcome(
            make_trial(), errored, classification, confirm_policies=[confirm], now=now
        )
        assert record.ratified == ratified, classification
        assert record.reward is None
    record = machine.from_outcome(make_trial(), PASSED, OK, confirm_policies=[confirm], now=now)
    assert record.verdict is Verdict.GENUINE_PASS and not record.ratified
