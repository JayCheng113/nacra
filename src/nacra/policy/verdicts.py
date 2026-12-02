"""The verdict state machine.

:class:`PolicyVerdictMachine` implements ``nacra.core.interfaces.VerdictMachine``.

A trial's verdict changes only along ``VERDICT_TRANSITIONS``. On top of the table the machine enforces
built-in invariants (rule ids returned in ``PolicyDenied.rule``), then the user's ``verdict`` policies:

* ``core.verdict.transition``: the change is not in the table (including "no change").
* ``core.verdict.decision``: the edge needs a decision, and none was cited, or the cited ``D-n`` is not
  ratified, or it is scoped to another campaign or task. A cited decision must never be rejected or
  superseded, even on edges that do not need one.
* ``core.verdict.reward``: only GENUINE_PASS and GENUINE_FAIL carry a reward. VOID, INFRA, STALE and
  PENDING carry none: absent (``None``), never 0. Rewards always come from the adapter's outcome; an
  audit changes the verdict, never the number.
* ``core.verdict.evidence``: a proposed GENUINE_PASS or GENUINE_FAIL needs a committed trial with an
  outcome (a queued, running, cancelled, failed or quarantined trial has no graded run to judge),
  and a cancelled trial that never produced an outcome takes no proposal at all. This is an
  integrity rule, not a quality bar: stricter rules (an ``ok`` classification, a ``completed``
  status) stay the user's verdict policies (``examples/policies/genuine_needs_ok_outcome.cel``).
* ``core.verdict.ratify_role``: only a human (no agent session) acting with the owner role ratifies,
  or a confirm policy (through :meth:`from_outcome`, when no verdict policy refuses the verdict at
  ``transition.stage == "confirm"``). Agents and auditors propose.

Governance beyond these invariants is the user's: the campaign's ``verdict`` policies run when a
verdict is proposed (``transition.stage == "propose"``, ``principal`` = the proposer), again when it
is ratified (``transition.stage == "ratify"``, ``principal`` = the ratifier), and when an explicit
retry resets an INFRA verdict to PENDING (``transition.stage == "retry"``, ``principal`` = the
retrier; see :meth:`PolicyVerdictMachine.retry`), with ``task.author`` available. They also guard a
confirm policy's ratification of an outcome-derived verdict (``transition.stage == "confirm"``,
``principal`` = system; see :meth:`PolicyVerdictMachine.derive`): a verdict one of them refuses stays
a proposal for a human instead of being ratified. A policy meant for one stage only tests
``transition.stage``. Separation of
duties, for example, is the policy
``transition.stage != "ratify" || !has(task.author) || principal.user != task.author``
(``examples/policies/ratify_by_another_user.cel``); the core does not impose it.

A trial whose outcome holds a value policies cannot read (an int outside the signed 64-bit range)
keeps its outcome; at proposal, ratification and retry its verdict policies are evaluated without
that value, and a policy that may read it is denied (see ``PolicyVerdictMachine._require``).

VOID and INFRA need a reason (``InvalidRequest`` otherwise). The record returned by every method lists
the hashes of the policies it evaluated (``VerdictRecord.policy_hashes``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

import lark

from nacra.core.errors import Conflict, InvalidRequest, PolicyDenied
from nacra.core.interfaces import PolicyEngine
from nacra.core.models import (
    DEP_SUBTREES,
    VERDICT_TRANSITIONS,
    Classification,
    ClassKind,
    Decision,
    DecisionState,
    Outcome,
    OutcomeStatus,
    Policy,
    PolicyHook,
    PolicyResult,
    Principal,
    Role,
    TaskSubtree,
    TaskVersion,
    Trial,
    TrialState,
    Verdict,
    VerdictRecord,
    verdict_contradicts_outcome,
)
from nacra.core.text import has_visible, with_article
from nacra.core.types import int64_problem
from nacra.policy import cel
from nacra.policy.context import confirm_context, verdict_context
from nacra.policy.engine import CelPolicyEngine, _denial_fix

__all__ = [
    "RULE_DECISION",
    "RULE_EVIDENCE",
    "RULE_RATIFY_ROLE",
    "RULE_REWARD",
    "RULE_TRANSITION",
    "ContextProvider",
    "PolicyVerdictMachine",
    "contradicts_outcome",
    "derive_verdict",
]

RULE_TRANSITION = "core.verdict.transition"
RULE_DECISION = "core.verdict.decision"
RULE_REWARD = "core.verdict.reward"
RULE_EVIDENCE = "core.verdict.evidence"
RULE_RATIFY_ROLE = "core.verdict.ratify_role"

ContextProvider = Callable[[Trial], Mapping[str, Any]]
"""Extra CEL variables for a trial's verdict and confirm policies (``campaign``, ``params``, a richer
``arm`` or ``task`` with labels, ``host``, ...). Supplied by the control plane, which has the campaign."""


_Unreadable = dict[str, dict[str, str] | str]
"""Per top-level variable, either the problem text (the whole variable is unreadable) or, for a map,
the problem text per first-level key that holds an int outside the signed 64-bit range."""


def _readable_context(context: Mapping[str, Any]) -> tuple[dict[str, Any], _Unreadable]:
    """``context`` without the values CEL cannot hold (an int outside the signed 64-bit range): a
    map variable loses the first-level keys that hold one (``outcome`` loses ``metrics`` for
    ``outcome.metrics.n = 10**29``), any other variable is left out whole. Returns the readable
    context and what was left out (round 10 review, C04)."""
    out: dict[str, Any] = {}
    unreadable: _Unreadable = {}
    for name, value in context.items():
        found = int64_problem(value, name)
        if found is None:
            out[name] = value
            continue
        if not isinstance(value, Mapping):
            unreadable[name] = f"{found[0]}, which {found[1]}"
            continue
        kept: dict[Any, Any] = {}
        keys: dict[str, str] = {}
        for key, item in value.items():
            problem = int64_problem(item, f"{name}.{key}")
            if problem is None:
                kept[key] = item
            else:
                keys[str(key)] = f"{problem[0]}, which {problem[1]}"
        out[name] = kept
        unreadable[name] = keys
    return out, unreadable


def _var_ident(node: lark.Tree) -> str | None:
    """The variable name when ``node`` is (a pass-through chain down to) a bare variable reference."""
    while node.data in ("member", "primary") and len(node.children) == 1:
        child = node.children[0]
        if not isinstance(child, lark.Tree):
            break
        node = child
    if node.data == "ident" and node.children and isinstance(node.children[0], lark.Token):
        return str(node.children[0])
    return None


def _reads_unreadable(source: str, unreadable: _Unreadable) -> str | None:
    """The problem text of the first left-out value ``source`` may read, or ``None``.

    Conservative: a reference to a variable that was left out whole reads it; a reference to a map
    variable that lost keys reads one of them unless it is a field selection of another key
    (``outcome.status`` does not read ``outcome.metrics``; ``outcome["metrics"]``, ``outcome.metrics``,
    ``outcome`` passed to a macro or a function, or iterated over, does)."""
    try:
        ast = cel.parse(source)
    except InvalidRequest:
        return None  # the engine reports a policy that does not parse as its own error
    safe: set[int] = set()
    for node in ast.iter_subtrees():
        if node.data != "member_dot" or len(node.children) != 2:
            continue
        base, field = node.children
        if not isinstance(base, lark.Tree) or not isinstance(field, lark.Token):
            continue
        name = _var_ident(base)
        keys = unreadable.get(name) if name is not None else None
        if isinstance(keys, dict) and str(field) not in keys:
            sub = base
            while sub.data != "ident":
                sub = sub.children[0]  # type: ignore[assignment]
            safe.add(id(sub))
    for node in ast.iter_subtrees():
        if node.data != "ident" or id(node) in safe:
            continue
        name = _var_ident(node)
        if name is None or name not in unreadable:
            continue
        what = unreadable[name]
        return what if isinstance(what, str) else next(iter(what.values()))
    return None


def contradicts_outcome(trial: Trial, verdict: Verdict) -> bool:
    """Whether ``verdict`` overturns the adapter's grade of ``trial``'s outcome: GENUINE_PASS for an
    outcome with ``passed`` false, or GENUINE_FAIL for one with ``passed`` true (an unknown
    ``passed`` contradicts nothing). Such a record keeps the adapter's raw reward (the core maps no
    verdict to a reward) and carries ``VerdictRecord.contradicts_outcome``, so consumers that
    average rewards can leave it out; proposing and ratifying one warn. (The same test as
    :func:`nacra.core.models.verdict_contradicts_outcome`, which ``Trial.contradicts_outcome`` and the
    catalog's ``trials`` view use for the current verdict.)"""
    return verdict_contradicts_outcome(verdict, trial.outcome)


def derive_verdict(outcome: Outcome, classification: Classification) -> tuple[Verdict, str | None]:
    """The outcome-derived verdict and its reason: infra -> INFRA, void -> VOID, ok + completed +
    passed -> GENUINE_PASS, ok + completed + not passed -> GENUINE_FAIL, anything else -> PENDING.

    Only a ``completed`` outcome proposes GENUINE_*: an ``error``, ``timeout`` or ``cancelled`` run is
    PENDING whatever ``passed`` says, left to the user's confirm or verdict policies or a human (the
    core makes no fail/void decision of its own)."""
    if classification.kind is ClassKind.INFRA:
        return Verdict.INFRA, classification.reason
    if classification.kind is ClassKind.VOID:
        return Verdict.VOID, classification.reason
    if outcome.status is not OutcomeStatus.COMPLETED:
        return Verdict.PENDING, None
    if outcome.passed is True:
        return Verdict.GENUINE_PASS, None
    if outcome.passed is False:
        return Verdict.GENUINE_FAIL, None
    return Verdict.PENDING, None


def _needs_decision(current: Verdict, target: Verdict) -> bool:
    """Whether the edge needs a ratified decision; ``PolicyDenied`` if it is not in the table."""
    edges = VERDICT_TRANSITIONS.get(current, {})
    if target in edges:
        return edges[target]
    if current is target:
        fix = f"The trial already has verdict {target.value}; nothing to change."
    else:
        allowed = ", ".join(v.value for v in edges) or "none"
        fix = f"From {current.value} a verdict can only change to: {allowed}."
    raise PolicyDenied(
        RULE_TRANSITION,
        fix,
        f"verdict {current.value} -> {target.value} is not an allowed transition",
        transition={"from": current.value, "to": target.value},
    )


def _scope_ok(decision: Decision, trial: Trial) -> bool:
    scope = decision.scope
    if scope == "global":
        return True
    kind, _, value = scope.partition(":")
    if kind == "campaign":
        return value == trial.spec.campaign
    if kind == "task":
        return value == trial.spec.task
    return False


class PolicyVerdictMachine:
    """``VERDICT_TRANSITIONS`` + built-in invariants + the user's verdict and confirm policies.

    ``engine`` evaluates the policies (default: a new :class:`CelPolicyEngine`). ``context`` supplies
    extra CEL variables per trial (see :data:`ContextProvider`).
    """

    def __init__(self, engine: PolicyEngine | None = None, *, context: ContextProvider | None = None) -> None:
        self.engine: PolicyEngine = engine if engine is not None else CelPolicyEngine()
        self._context = context

    def _extra(self, trial: Trial) -> Mapping[str, Any]:
        return self._context(trial) if self._context is not None else {}

    # ---------------------------------------------------------------------------- checks

    @staticmethod
    def _check_version(trial: Trial, task_version: TaskVersion) -> None:
        if task_version.task != trial.spec.task or task_version.id != trial.spec.task_version:
            raise InvalidRequest(
                f"task version {task_version.task}@{task_version.id} is not the version trial {trial.id} ran "
                f"({trial.spec.task}@{trial.spec.task_version})",
                trial=trial.id,
            )

    @staticmethod
    def _check_decision(
        trial: Trial, current: Verdict, target: Verdict, decision: Decision | None, *, required: bool
    ) -> None:
        edge = f"{current.value} -> {target.value}"
        if decision is None:
            if required:
                raise PolicyDenied(
                    RULE_DECISION,
                    "Propose a decision explaining why (decision_propose; CLI: nacra decision propose "
                    "TEXT --scope campaign:<name>), have a human owner ratify it, then cite it with "
                    "decision=<D-n> (CLI: --decision D-n).",
                    f"verdict {edge} needs a ratified decision",
                )
            return
        if decision.state in (DecisionState.REJECTED, DecisionState.SUPERSEDED):
            raise PolicyDenied(
                RULE_DECISION,
                f"{decision.id} is {decision.state.value}; cite a current decision instead.",
                f"decision {decision.id} is {decision.state.value}",
                decision=decision.id,
            )
        if not _scope_ok(decision, trial):
            raise PolicyDenied(
                RULE_DECISION,
                f"Cite a decision scoped 'global', 'campaign:{trial.spec.campaign}' or "
                f"'task:{trial.spec.task}'; {decision.id} is scoped {decision.scope!r}.",
                f"decision {decision.id} does not apply to trial {trial.id}",
                decision=decision.id,
            )
        if required and decision.state is not DecisionState.RATIFIED:
            raise PolicyDenied(
                RULE_DECISION,
                f"Ask a human owner to ratify {decision.id} (nacra decision ratify {decision.id}), "
                "then try again.",
                f"verdict {edge} needs a ratified decision; {decision.id} is {decision.state.value}",
                decision=decision.id,
            )

    @staticmethod
    def _reward(trial: Trial, verdict: Verdict) -> float | None:
        if not verdict.carries_reward or trial.outcome is None:
            return None
        return trial.outcome.reward

    @staticmethod
    def _check_evidence(trial: Trial, verdict: Verdict) -> None:
        """``core.verdict.evidence``: GENUINE_* needs a committed outcome; a cancelled trial that
        never produced an outcome takes no verdict proposal at all."""
        ran = trial.outcome is not None or any(a.outcome is not None for a in trial.history)
        if trial.state is TrialState.CANCELLED and not ran:
            raise PolicyDenied(
                RULE_EVIDENCE,
                "Nothing to judge: the trial was cancelled before it produced an outcome. Re-apply the "
                "campaign (campaign_apply) to run its key again.",
                f"trial {trial.id} was cancelled before it produced an outcome; it takes no verdict",
                state=trial.state.value,
            )
        if verdict.carries_reward and (trial.state is not TrialState.COMMITTED or trial.outcome is None):
            missing = "" if trial.outcome is not None else " and has no outcome"
            raise PolicyDenied(
                RULE_EVIDENCE,
                "Only committed trials carry GENUINE verdicts: retry the trial (trial_retry) or "
                "re-apply the campaign so it runs, then judge the outcome it commits.",
                f"trial {trial.id} is {trial.state.value}{missing}; {with_article(verdict.value)} verdict "
                "needs a committed outcome",
                state=trial.state.value,
            )

    @staticmethod
    def _check_reason(verdict: Verdict, reason: str | None) -> None:
        """VOID and INFRA need a reason a reader can see: one of only spaces or zero-width and
        other invisible characters is none (:func:`nacra.core.text.has_visible`, as for an
        adapter's classification reason; a stored record with such a reason still loads)."""
        if verdict.needs_reason and not (reason and has_visible(reason)):
            blank = " (a blank one, empty or of invisible characters only, is none)" if reason else ""
            raise InvalidRequest(
                f"{with_article(verdict.value)} verdict needs a reason{blank}",
                field="reason",
                fix="say in reason why the trial does not count, in words a reader can see",
            )

    # -------------------------------------------------------------------------- protocol

    def propose(
        self,
        trial: Trial,
        verdict: Verdict,
        *,
        principal: Principal,
        reason: str | None,
        evidence: Sequence[str],
        decision: Decision | None,
        policies: Sequence[Policy],
        task_version: TaskVersion,
        now: datetime,
    ) -> VerdictRecord:
        """Check a proposed verdict change and return it as an unratified record.

        Order: transition table, evidence, reason, decision, then the user's verdict policies
        (``PolicyDenied`` with the policy's name and fix). Does not change the trial.
        """
        verdict = Verdict(verdict)
        current = trial.verdict
        self._check_version(trial, task_version)
        required = _needs_decision(current, verdict)
        self._check_evidence(trial, verdict)
        self._check_reason(verdict, reason)
        self._check_decision(trial, current, verdict, decision, required=required)
        context = verdict_context(
            trial=trial,
            to=verdict,
            principal=principal,
            reason=reason,
            decision=decision,
            evidence=evidence,
            task=task_version,
            extra=self._extra(trial),
            stage="propose",
        )
        results = self._require(PolicyHook.VERDICT, policies, context)
        return VerdictRecord(
            trial=trial.id,
            verdict=verdict,
            reason=reason,
            reward=self._reward(trial, verdict),
            previous=current,
            proposed_by=principal,
            decision=decision.id if decision is not None else None,
            evidence=list(evidence),
            policy_hashes=[r.hash for r in results],
            contradicts_outcome=contradicts_outcome(trial, verdict),
            at=now,
        )

    def ratify(
        self,
        trial: Trial,
        record: VerdictRecord,
        *,
        principal: Principal,
        decision: Decision | None,
        task_version: TaskVersion,
        now: datetime,
        policies: Sequence[Policy] = (),
    ) -> VerdictRecord:
        """Ratify a proposal: the returned record (``ratified_by=principal``, ``at=now``) becomes the
        trial's verdict.

        ``decision`` is the decision the ratifier cites (pass the proposal's own ``D-n`` to keep it);
        it replaces the proposal's. ``policies`` are the campaign's verdict policies, evaluated with
        ``transition.stage == "ratify"`` and the ratifier as ``principal`` (``PolicyDenied`` with the
        policy's name and fix). Raises ``Conflict`` when the record is for another trial state
        (already ratified, or the trial's verdict changed since it was proposed).
        """
        if record.trial != trial.id:
            raise InvalidRequest(
                f"verdict record is for trial {record.trial}, not {trial.id}", trial=trial.id
            )
        if record.ratified:
            raise Conflict(f"the verdict proposal for {trial.id} is already ratified", current="ratified")
        if record.previous is not trial.verdict:
            raise Conflict(
                f"the proposal was made when {trial.id} was {record.previous}, "
                f"it is now {trial.verdict.value}; propose again",
                current=trial.verdict.value,
                expected=record.previous.value if record.previous is not None else None,
            )
        if not principal.is_human or principal.role is not Role.OWNER:
            who = "an agent session" if principal.is_agent else f"role {principal.role.value}"
            raise PolicyDenied(
                RULE_RATIFY_ROLE,
                "Ask a human with the owner role to ratify (nacra verdict ratify <trial>); "
                "agents and auditors only propose.",
                f"{principal.label} may not ratify verdicts ({who})",
                principal=principal.label,
            )
        self._check_version(trial, task_version)
        required = _needs_decision(trial.verdict, record.verdict)
        if required and decision is None and record.decision is not None:
            raise PolicyDenied(
                RULE_DECISION,
                f"Pass decision {record.decision} (or another ratified decision) when ratifying (CLI: nacra "
                f"verdict ratify {trial.id} --verdict {record.verdict.value} --decision {record.decision}).",
                f"verdict {trial.verdict.value} -> {record.verdict.value} needs a ratified decision",
                decision=record.decision,
            )
        self._check_decision(trial, trial.verdict, record.verdict, decision, required=required)
        if record.reward is not None and not record.verdict.carries_reward:
            raise PolicyDenied(
                RULE_REWARD,
                "Propose the verdict again; only GENUINE_PASS and GENUINE_FAIL carry a reward.",
                f"{with_article(record.verdict.value)} verdict carries no reward (absent, never 0)",
            )
        self._check_reason(record.verdict, record.reason)
        cited = decision.id if decision is not None else record.decision
        hashes = list(record.policy_hashes)
        if policies:
            context = verdict_context(
                trial=trial,
                to=record.verdict,
                principal=principal,
                reason=record.reason,
                decision=decision if decision is not None else cited,
                evidence=record.evidence,
                task=task_version,
                extra=self._extra(trial),
                stage="ratify",
            )
            results = self._require(PolicyHook.VERDICT, policies, context)
            hashes += [r.hash for r in results if r.hash not in hashes]
        data = record.model_dump()
        data.update(ratified_by=principal, decision=cited, at=now, policy_hashes=hashes)
        return VerdictRecord.model_validate(data)

    def from_outcome(
        self,
        trial: Trial,
        outcome: Outcome,
        classification: Classification,
        *,
        confirm_policies: Sequence[Policy],
        now: datetime,
        proposed_by: Principal | None = None,
        verdict_policies: Sequence[Policy] = (),
        task_version: TaskVersion | None = None,
    ) -> VerdictRecord:
        """The outcome-derived record (see :func:`derive_verdict`).

        Ratified (``ratified_by=Principal.system()``, ``confirm_policy=<name>``) when a bound confirm
        policy is true and none of the campaign's ``verdict_policies`` refuses it at
        ``transition.stage == "confirm"``, otherwise returned as a proposal. A PENDING result has
        nothing to confirm. ``proposed_by`` is the worker's principal (default: system).
        """
        record, _ = self.derive(
            trial,
            outcome,
            classification,
            confirm_policies=confirm_policies,
            now=now,
            proposed_by=proposed_by,
            verdict_policies=verdict_policies,
            task_version=task_version,
        )
        return record

    def _require(
        self, hook: PolicyHook, policies: Sequence[Policy], context: Mapping[str, Any]
    ) -> list[PolicyResult]:
        """``engine.require``, except that a context holding a value policies cannot read (an int
        outside the signed 64-bit range, such as an outcome metric the commit kept: round 10, C04)
        does not fail the whole request with ``InvalidRequest``. The policies are evaluated on the
        context without that value (:func:`_readable_context`); a policy that may read it is denied
        (``PolicyDenied`` naming the field), one that does not is evaluated as usual. So a human can
        still ratify, propose or retry a verdict for such a trial while verdict policies are bound,
        unless one of them reads the unreadable field (round 10 review)."""
        try:
            return self.engine.require(hook, policies, context)
        except InvalidRequest as exc:
            if "variable" not in exc.details:
                raise
            readable, unreadable = _readable_context(context)
            if not unreadable:
                raise
        results: list[PolicyResult] = []
        for policy in policies:
            problem = _reads_unreadable(policy.source, unreadable)
            if problem is None:
                try:
                    results += self.engine.require(hook, [policy], readable)
                except PolicyDenied as denied:
                    denied.details["policy_hashes"] = [r.hash for r in results] + [policy.hash]
                    raise
                continue
            error = f"it may read {problem}; policies cannot read that value"
            raise PolicyDenied(
                policy.name,
                _denial_fix(policy),
                f"denied by {hook.value} policy {policy.name!r}: {error}",
                decision=policy.decisions[0] if policy.decisions else None,
                policy_hash=policy.hash,
                hook=hook.value,
                error=error,
                decisions=list(policy.decisions),
                policy_hashes=[r.hash for r in results] + [policy.hash],
            )
        return results

    def _check_unreadable(
        self, hook: PolicyHook, policies: Sequence[Policy], context: Mapping[str, Any]
    ) -> list[PolicyResult]:
        """``engine.check``, except that a context the policies cannot read (an outcome metric or
        another value outside the signed 64-bit range CEL holds: ``InvalidRequest`` with
        ``variable``) makes every policy an error result instead of raising: the outcome is kept
        and its verdict is left for a human (round 10, C04; owner decision pending on refusing
        such metrics at commit ingress)."""
        try:
            return self.engine.check(hook, policies, context)
        except InvalidRequest as exc:
            if "variable" not in exc.details:
                raise
            field = exc.details.get("field") or exc.details["variable"]
            error = f"{field} is outside the signed 64-bit range; policies cannot read it ({exc.message})"
            return [
                PolicyResult(policy=p.name, hook=hook, hash=p.hash, value=None, error=error) for p in policies
            ]

    def derive(
        self,
        trial: Trial,
        outcome: Outcome,
        classification: Classification,
        *,
        confirm_policies: Sequence[Policy],
        now: datetime,
        proposed_by: Principal | None = None,
        verdict_policies: Sequence[Policy] = (),
        task_version: TaskVersion | None = None,
    ) -> tuple[VerdictRecord, list[PolicyResult]]:
        """:meth:`from_outcome` plus the policy results (errors included) for the event log: the
        confirm policies' (hook ``confirm``), then, when one of them was true, the verdict
        policies' at ``transition.stage == "confirm"`` (hook ``verdict``).

        A confirm policy ratifies only when every verdict policy is true for the derived verdict
        with ``principal`` = system, ``transition.stage == "confirm"`` and the outcome and
        classification as committed (``task`` with its author when ``task_version`` is given): a
        verdict policy that is false or fails keeps the record a proposal for a human, so a verdict
        the campaign's verdict policies would refuse at proposal is never ratified by a confirm
        policy (round 10, C03; owner decision pending, this is the safe default). A context the
        policies cannot read (an int outside the signed 64-bit range) leaves the record a proposal
        too, with an error result per policy, instead of failing the commit (round 10, C04)."""
        verdict, reason = derive_verdict(outcome, classification)
        current = trial.verdict
        if current is not Verdict.PENDING:
            # A new outcome for a trial that already has a verdict. STALE and INFRA may go back to
            # PENDING without a decision and from there to the outcome's verdict; anything else needs
            # a human (propose + ratify with a decision).
            via_pending = VERDICT_TRANSITIONS.get(current, {}).get(Verdict.PENDING) is False and (
                verdict is Verdict.PENDING or VERDICT_TRANSITIONS[Verdict.PENDING].get(verdict) is False
            )
            if not via_pending:
                raise PolicyDenied(
                    RULE_TRANSITION,
                    f"Trial {trial.id} already has verdict {current.value}; change it by proposing a verdict "
                    "with a ratified decision instead of committing a new outcome.",
                    f"an outcome cannot move verdict {current.value} to {verdict.value}",
                )
        results: list[PolicyResult] = []
        confirmed: str | None = None
        system = Principal.system()
        if verdict is not Verdict.PENDING and confirm_policies:
            extra = self._extra(trial)
            context = confirm_context(
                trial=trial,
                to=verdict,
                outcome=outcome,
                classification=classification,
                extra=extra,
            )
            results = self._check_unreadable(PolicyHook.CONFIRM, confirm_policies, context)
            confirmed = next((r.policy for r in results if r.value is True), None)
            if confirmed is not None and verdict_policies:
                snapshot = trial.model_copy(update={"outcome": outcome, "classification": classification})
                guard = verdict_context(
                    trial=snapshot,
                    to=verdict,
                    principal=system,
                    reason=reason,
                    task=task_version,
                    extra=extra,
                    stage="confirm",
                )
                checked = self._check_unreadable(PolicyHook.VERDICT, verdict_policies, guard)
                results += checked
                if any(r.value is not True for r in checked):
                    confirmed = None
        record = VerdictRecord(
            trial=trial.id,
            verdict=verdict,
            reason=reason,
            reward=outcome.reward if verdict.carries_reward else None,
            previous=current,
            proposed_by=proposed_by or system,
            ratified_by=system if confirmed else None,
            confirm_policy=confirmed,
            policy_hashes=list(dict.fromkeys(r.hash for r in results)),
            at=now,
        )
        return record, results

    def retry(
        self,
        trial: Trial,
        *,
        principal: Principal,
        reason: str,
        policies: Sequence[Policy],
        task_version: TaskVersion,
        now: datetime,
    ) -> VerdictRecord:
        """The ratified INFRA -> PENDING record of an explicit retry (``trial_retry``), so the trial
        can run again and its new outcome counts.

        Order: the transition table (only INFRA is reset, along an edge that needs no decision);
        ``core.verdict.ratify_role`` when a human ratified the INFRA verdict (``trial.verdict_by``)
        and ``principal`` is not a human owner, since a retry must not undo a human's verdict for
        them; then the user's verdict policies with ``transition.stage == "retry"`` and the retrier
        as ``principal``. The record is ratified by the system: retrying is the controller's call.
        """
        current = trial.verdict
        self._check_version(trial, task_version)
        if current is not Verdict.INFRA:
            raise PolicyDenied(
                RULE_TRANSITION,
                f"Only an INFRA verdict is reset by a retry; {trial.id} has {current.value}.",
                f"a retry cannot move verdict {current.value} to PENDING",
                transition={"from": current.value, "to": Verdict.PENDING.value},
            )
        if _needs_decision(current, Verdict.PENDING):  # pragma: no cover - the table says no
            raise PolicyDenied(
                RULE_DECISION,
                "Propose the change with a ratified decision (verdict_propose) instead of retrying.",
                f"verdict {current.value} -> PENDING needs a ratified decision",
            )
        ratifier = trial.verdict_by
        if (
            ratifier is not None
            and ratifier.is_human
            and not (principal.is_human and principal.role is Role.OWNER)
        ):
            raise PolicyDenied(
                RULE_RATIFY_ROLE,
                f"Ask a human with the owner role to retry {trial.id} (nacra trials retry {trial.id}); "
                "its INFRA verdict was ratified by a human.",
                f"{principal.label} may not reset the INFRA verdict {ratifier.label} ratified",
                trial=trial.id,
                ratified_by=ratifier.label,
            )
        context = verdict_context(
            trial=trial,
            to=Verdict.PENDING,
            principal=principal,
            reason=reason,
            task=task_version,
            extra=self._extra(trial),
            stage="retry",
        )
        results = self._require(PolicyHook.VERDICT, policies, context)
        return VerdictRecord(
            trial=trial.id,
            verdict=Verdict.PENDING,
            reason=reason,
            previous=current,
            proposed_by=principal,
            ratified_by=Principal.system(),
            policy_hashes=[r.hash for r in results],
            at=now,
        )

    def mark_stale(
        self, trials: Sequence[Trial], *, changed: set[TaskSubtree], now: datetime
    ) -> list[VerdictRecord]:
        """Ratified STALE records for the counted (GENUINE_*) trials whose evidence kind depends on a
        changed subtree (``DEP_SUBTREES``). Other trials are left alone: pending ones are not evidence
        yet, and VOID/INFRA never counted. The reason names the changed subtrees."""
        changed_set = {TaskSubtree(s) for s in changed}
        system = Principal.system()
        records: list[VerdictRecord] = []
        for trial in trials:
            hit = [s.value for s in DEP_SUBTREES[trial.spec.kind] if s in changed_set]
            if not hit or VERDICT_TRANSITIONS.get(trial.verdict, {}).get(Verdict.STALE) is not False:
                continue
            records.append(
                VerdictRecord(
                    trial=trial.id,
                    verdict=Verdict.STALE,
                    reason="changed: " + ", ".join(hit),
                    previous=trial.verdict,
                    proposed_by=system,
                    ratified_by=system,
                    at=now,
                )
            )
        return records
