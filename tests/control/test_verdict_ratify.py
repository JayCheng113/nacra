"""Ratify takes the verdict the human means; proposals never silently replace each other."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB_AGENT, WORKER, Env, host_facts, spec

from nacra.control.plane import Components, ControlPlane
from nacra.core.bundle import ScrubReport
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.errors import Conflict, PolicyDenied
from nacra.core.ids import digest_json
from nacra.core.models import (
    Classification,
    ClassKind,
    Outcome,
    OutcomeStatus,
    Role,
    Trial,
    TrialState,
    Verdict,
)
from nacra.policy import RULE_EVIDENCE, CelPolicyEngine, PolicyVerdictMachine

VOID_CLASS = Classification(kind=ClassKind.VOID, reason="verifier-broken")


def _void_classified(env: Env) -> Trial:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    trial = env.commit(env.lease(host), passed=None, reward=None, classification=VOID_CLASS)
    assert trial.proposal is not None and trial.proposal.verdict is Verdict.VOID
    return trial


def test_a_proposal_does_not_silently_replace_another_principals(env: Env) -> None:
    trial = _void_classified(env)
    auditor = env.api(BOB_AGENT)
    with pytest.raises(Conflict) as err:
        auditor.verdict_propose(trial.id, Verdict.GENUINE_PASS, env.op(), reason="looks fine to me")
    assert err.value.details["current"] == "VOID" and "supersedes=VOID" in err.value.message
    with pytest.raises(Conflict) as err:  # naming the wrong verdict to supersede is a conflict too
        auditor.verdict_propose(trial.id, Verdict.GENUINE_PASS, env.op(), supersedes=Verdict.INFRA)
    assert "supersedes names the verdict" in err.value.details["fix"]
    record = auditor.verdict_propose(
        trial.id, Verdict.GENUINE_PASS, env.op(), reason="looks fine to me", supersedes=Verdict.VOID
    ).result
    assert record.supersedes is Verdict.VOID
    assert env.plane.repo.require_trial(trial.id).proposal == record
    # the same principal may change its own proposal; the same verdict never conflicts
    auditor.verdict_propose(trial.id, Verdict.VOID, env.op(), reason="verifier-broken after all")


def test_a_non_member_controller_cannot_supersede(env: Env) -> None:
    """Proposing on another user's campaign as a controller needs its membership, like the other
    campaign writes; auditors of any user still propose (separation of duties)."""
    trial = _void_classified(env)  # alice's campaign; the system proposed VOID
    bob_controller = BOB_AGENT.model_copy(update={"role": Role.CONTROLLER})
    with pytest.raises(PolicyDenied) as err:
        env.api(bob_controller).verdict_propose(
            trial.id, Verdict.GENUINE_PASS, env.op(), reason="mine now", supersedes=Verdict.VOID
        )
    assert err.value.rule == "core.campaign.owner" and "alice" in err.value.fix
    assert "auditor token" in err.value.fix
    assert env.plane.repo.require_trial(trial.id).proposal.verdict is Verdict.VOID
    auditor = env.api(BOB_AGENT)  # bob's auditor session may
    record = auditor.verdict_propose(
        trial.id, Verdict.GENUINE_PASS, env.op(), reason="looks fine", supersedes=Verdict.VOID
    ).result
    assert record.proposed_by == BOB_AGENT
    # the campaign's own agent, and a member's controller, may replace it
    env.api(ALICE_AGENT).verdict_propose(
        trial.id, Verdict.VOID, env.op(), reason="verifier-broken", supersedes=Verdict.GENUINE_PASS
    )
    env.clock.advance(seconds=400)
    env.apply(spec(k=1, members=["bob"]), principal=ALICE)
    env.api(bob_controller).verdict_propose(
        trial.id, Verdict.GENUINE_FAIL, env.op(), reason="reran by hand", supersedes=Verdict.VOID
    )
    assert env.plane.repo.require_trial(trial.id).proposal.proposed_by == bob_controller


def test_ratify_needs_the_expected_verdict_and_warns_on_a_rewardless_pass(env: Env) -> None:
    trial = _void_classified(env)
    env.api(BOB_AGENT).verdict_propose(
        trial.id, Verdict.GENUINE_PASS, env.op(), reason="looks fine", supersedes=Verdict.VOID
    )
    brief = env.api(ALICE).brief()
    contested = [a for a in brief.attention if a.kind == "proposal" and a.subject == trial.id]
    assert (
        contested
        and "GENUINE_PASS" in contested[0].summary
        and 'void; its reason (untrusted trial text): "verifier-broken"' in contested[0].summary
        and contested[0].untrusted
    )
    assert contested[0].actor is not None and contested[0].actor.user == "bob"
    summary = [a for a in brief.attention if a.kind == "proposal" and a.subject == "camp"]
    assert summary and "1 open verdict proposal" in summary[0].summary

    owner = env.api(ALICE)
    with pytest.raises(Conflict) as err:  # the human meant the VOID; the open proposal is a pass
        owner.verdict_ratify(trial.id, Verdict.VOID, env.op(), decision=None)
    assert "GENUINE_PASS" in err.value.message and err.value.details["current"] == "GENUINE_PASS"
    assert "--verdict GENUINE_PASS" in err.value.details["fix"]  # its own fix: ratify that, or propose
    assert "VOID --reason <why> --supersedes GENUINE_PASS" in err.value.details["fix"]
    assert env.plane.repo.require_trial(trial.id).verdict is Verdict.PENDING

    current = env.plane.repo.require_trial(trial.id).proposal
    assert current is not None
    with pytest.raises(Conflict):  # pinned to a proposal that is no longer the open one
        owner.verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op(), proposal=digest_json({"other": 1}))
    done = owner.verdict_ratify(
        trial.id, Verdict.GENUINE_PASS, env.op(), proposal=digest_json(current.model_dump(mode="json"))
    )
    assert done.result.verdict is Verdict.GENUINE_PASS and done.result.reward is None
    assert any("no reward" in w and "classified it void" in w for w in done.warnings)
    assert not [a for a in env.api(ALICE).brief().attention if a.kind == "proposal"]


def test_propose_genuine_on_an_error_outcome_warns(env: Env) -> None:
    """No built-in rule refuses GENUINE_* for an outcome that did not complete (a human may judge a
    timeout GENUINE_FAIL); proposing it warns as ratifying does, and names the example policy."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    ref = env.upload(assignment)
    committed = (
        env.api(WORKER)
        .commit_trial(
            assignment.trial.id,
            assignment.lease.id,
            assignment.lease.epoch,
            outcome=Outcome(status=OutcomeStatus.ERROR, passed=None, reward=None),
            classification=Classification(kind=ClassKind.INFRA, reason="invalid-outcome"),
            bundle=ref,
            scrub=ScrubReport(clean=True, scanned_files=2),
            facts_digest=host_facts().digest(),
            op_id=env.op("trial.commit"),
        )
        .result
    )
    assert committed.proposal is not None and committed.proposal.verdict is Verdict.INFRA
    proposed = env.api(ALICE_AGENT).verdict_propose(
        committed.id, Verdict.GENUINE_PASS, env.op(), reason="it said passed", supersedes=Verdict.INFRA
    )
    (warning,) = [w for w in proposed.warnings if w.startswith("proposed GENUINE_PASS")]
    assert "the outcome is error and has no reward" in warning
    assert "classified it infra;" in warning and "genuine_needs_ok_outcome" in warning
    assert warning.endswith('; the adapter\'s reason (untrusted trial text): "invalid-outcome"')  # R7 C11
    done = env.api(ALICE).verdict_ratify(committed.id, Verdict.GENUINE_PASS, env.op())
    assert any("ratified GENUINE_PASS" in w and "the outcome is error" in w for w in done.warnings)
    # a completed, ok outcome with a reward proposes without a warning
    env.apply(spec("other", k=1))
    graded = env.commit(env.lease(host))
    fine = env.api(ALICE_AGENT).verdict_propose(graded.id, Verdict.GENUINE_PASS, env.op(), reason="fine")
    assert fine.warnings == []


# ------------------------------------------------------------------- evidence (real verdict machine)


@pytest.fixture
def machine_env(env: Env, config: NacraConfig, clock: FakeClock) -> Env:
    """The same environment with the real verdict machine and its built-in invariants."""
    env.plane.close()
    machine = PolicyVerdictMachine(CelPolicyEngine())
    components = Components(**{**env.plane.components.__dict__, "verdicts": machine})
    env.plane = ControlPlane(config, components, clock=clock)
    env.plane.start()
    return env


def test_genuine_verdicts_need_a_committed_outcome(machine_env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env = machine_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=3, max_attempts=1))
    lost = env.lease(host)
    assert lost is not None
    env.clock.advance(1)  # its worker started it (a lease never renewed lapses uncounted) ...
    env.api(WORKER).heartbeat(lost.trial.id, lost.lease.id, lost.lease.epoch)
    env.clock.advance(seconds=env.plane.config.leases.trial_ttl_s + 5)  # ... and then went away
    env.plane.sweep()
    failed = env.plane.repo.require_trial(lost.trial.id)
    assert failed.state is TrialState.FAILED and failed.outcome is None
    assert failed.proposal is not None and failed.proposal.verdict is Verdict.INFRA  # lease_lost
    queued, cancelled = [t for t in env.plane.repo.trials(campaign="camp") if t.id != failed.id]
    env.api(ALICE_AGENT).trial_cancel([cancelled.id], "fewer samples", env.op("trial.cancel"))
    agent = env.api(ALICE_AGENT)

    for trial, state in ((queued, "queued"), (cancelled, "cancelled"), (failed, "failed")):
        replaces = Verdict.INFRA if trial is failed else None
        for verdict in (Verdict.GENUINE_PASS, Verdict.GENUINE_FAIL):
            with pytest.raises(PolicyDenied) as err:
                agent.verdict_propose(
                    trial.id, verdict, env.op("verdict.propose"), reason="never ran", supersedes=replaces
                )
            assert err.value.rule == RULE_EVIDENCE and err.value.details["state"] == state
    with pytest.raises(PolicyDenied) as err:  # a trial cancelled before it ran takes no verdict at all
        agent.verdict_propose(cancelled.id, Verdict.VOID, env.op("verdict.propose"), reason="stop")
    assert err.value.rule == RULE_EVIDENCE
    voided = agent.verdict_propose(
        failed.id, Verdict.VOID, env.op("verdict.propose"), reason="host died", supersedes=Verdict.INFRA
    )
    assert voided.result.verdict is Verdict.VOID  # VOID and INFRA need no graded run
    assert env.plane.repo.require_trial(queued.id).proposal is None
    assert env.plane.repo.require_trial(cancelled.id).proposal is None
    assert all(t.verdict is Verdict.PENDING for t in env.plane.repo.trials(campaign="camp"))

    # a committed outcome is evidence
    ran = env.lease(host)
    assert ran is not None and ran.trial.id == queued.id
    committed = env.commit(ran, passed=False, reward=0.0)
    assert committed.proposal is not None and committed.proposal.verdict is Verdict.GENUINE_FAIL
    agent.verdict_propose(committed.id, Verdict.GENUINE_FAIL, env.op("verdict.propose"), reason="graded")

    # a GENUINE proposal recorded before the invariant existed: ratifying it names the trial's state
    monkeypatch.setattr(PolicyVerdictMachine, "_check_evidence", staticmethod(lambda trial, verdict: None))
    agent.verdict_propose(failed.id, Verdict.GENUINE_PASS, env.op("verdict.propose"), supersedes=Verdict.VOID)
    monkeypatch.undo()
    done = env.api(ALICE).verdict_ratify(failed.id, Verdict.GENUINE_PASS, env.op("verdict.ratify"))
    assert any("it is failed and has no outcome" in w for w in done.warnings)


def test_supersedes_hint_names_the_cli_flag(machine_env: Env) -> None:
    """A PENDING proposal (no verdict from the outcome) is proposed over, never ratified; every hint on
    the way names the API argument and the CLI flag (R3 C06)."""
    env = machine_env
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    trial = env.commit(env.lease(host), passed=None, reward=None)  # PENDING by system
    assert trial.proposal is not None and trial.proposal.verdict is Verdict.PENDING

    pending = [a for a in env.api(ALICE).brief().attention if a.kind == "proposal"]
    assert len(pending) == 1 and "1 PENDING proposal(s) in camp have no verdict yet" in pending[0].summary
    assert "--supersedes PENDING" in pending[0].summary and "verdict ratify" not in pending[0].summary

    owner = env.api(ALICE)
    for verdict in (Verdict.PENDING, Verdict.GENUINE_FAIL):  # neither ratifies: propose a verdict first
        with pytest.raises(Conflict) as err:
            owner.verdict_ratify(trial.id, verdict, env.op())
        assert "no verdict to ratify yet" in err.value.message and err.value.details["current"] == "PENDING"
        assert "--supersedes PENDING" in err.value.details["fix"]

    agent = env.api(ALICE_AGENT)
    with pytest.raises(Conflict) as err:  # naming a verdict the open record does not have
        agent.verdict_propose(trial.id, Verdict.GENUINE_FAIL, env.op(), reason="x", supersedes=Verdict.VOID)
    assert (
        "supersedes=VOID" not in err.value.details["fix"] and "without supersedes" in err.value.details["fix"]
    )
    # the system's PENDING record proposes no verdict: the hints' supersedes=PENDING is accepted, and
    # not needed (R6 C42)
    agent.verdict_propose(
        trial.id, Verdict.GENUINE_FAIL, env.op(), reason="ran out of time", supersedes=Verdict.PENDING
    )
    summary = [a for a in env.api(ALICE).brief().attention if a.kind == "proposal"]
    assert len(summary) == 1 and "1 open verdict proposal(s) in camp (GENUINE_FAIL 1)" in summary[0].summary
    done = owner.verdict_ratify(trial.id, Verdict.GENUINE_FAIL, env.op())
    assert done.result.verdict is Verdict.GENUINE_FAIL

    env.policy("p1", "placement", "true")
    with pytest.raises(Conflict) as err:  # if_version hints carry the CLI flag too
        env.policy("p1", "placement", "true")
    assert "if_version=1 (CLI: --if-version 1)" in err.value.message


def test_a_system_pending_proposal_needs_no_supersedes(env: Env) -> None:
    """R6 C42: a committed trial whose outcome gives no verdict carries the system's PENDING record as
    its open proposal; it proposes no verdict, so a proposal replaces it without supersedes."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=2))
    first = env.commit(env.lease(host), passed=None, reward=None)
    assert first.proposal is not None and first.proposal.verdict is Verdict.PENDING
    assert first.proposal.proposed_by.role is Role.SYSTEM
    auditor = env.api(BOB_AGENT)
    record = auditor.verdict_propose(first.id, Verdict.VOID, env.op(), reason="no result to judge").result
    assert record.supersedes is None and env.plane.repo.require_trial(first.id).proposal == record
    # supersedes=PENDING, which the earlier hints asked for, still names it
    second = env.commit(env.lease(host), passed=None, reward=None)
    named = auditor.verdict_propose(
        second.id, Verdict.VOID, env.op(), reason="no result", supersedes=Verdict.PENDING
    ).result
    assert named.supersedes is Verdict.PENDING
    # another principal's open proposal still needs supersedes
    with pytest.raises(Conflict) as err:
        env.api(ALICE_AGENT).verdict_propose(second.id, Verdict.INFRA, env.op(), reason="flaky host")
    assert err.value.details["current"] == "VOID"
