"""Builders for the CEL variables that policies see.

Every hook receives a mapping of top-level variables. These helpers turn Nacra models into the
shapes documented in ``docs/INTERFACES.md`` (section 6). The control plane uses them for the
verdict and confirm hooks (the verdict machine) and for approval; placement (the scheduler),
qualify and ``stop_when.expr`` (``ControlService._qualify_context``) and ``tasks.expr`` get a reduced
context the control plane builds itself, with ``campaign{name, labels}`` only and not every field
below (INTERFACES section 6 has a table of what each hook gets; :func:`placement_context` and
:func:`qualify_context` are library helpers it does not call). Variables that do not apply to a hook
are left out (absent, not null), and so are fields whose value is unknown:
``has(host.facts.work_disk.fsync_p99_ms)`` tells whether the probe measured it.

* ``task``: ``name``, ``version``, ``labels``, ``author`` (user id of the version's author)
* ``host``: ``id``, ``name``, ``state``, ``labels`` (the facts' labels overlaid by the host's labels),
  ``facts`` (:class:`~nacra.core.models.HostFacts`), ``slots``, ``free_slots``, ``user`` (who
  registered the host), ``accepts`` (the other users its worker accepts, ``worker.accept_from``)
* ``launcher`` (placement): ``user``, whose trial it is (who applied its plan)
* ``arm``: ``name``, ``model``, ``harness{kind, version, agent, agent_version, transforms}``, ``labels``,
  ``k``, ``kinds``, ``accounts``, ``timeout_s``
* ``trial``: ``id``, ``kind``, ``index``, ``attempt``, ``attempt_base`` (attempts before the last
  explicit retry), ``max_attempts``, ``state``, ``verdict``, ``arm``,
  ``task``, ``task_version``, ``campaign``, ``host``, ``account``
* ``campaign``: ``name``, ``labels``, ``priority``, ``max_attempts``, ``stop_when``,
  ``budget{max_trials, max_concurrent, max_usd}``, ``harness_kinds`` (sorted distinct
  ``harness.kind`` of its arms, e.g. ``["command"]``), ``members`` (the users besides its creator
  who may control it), ``policies`` (the spec's own bindings per hook, ``{placement, qualify,
  verdict, confirm, approval}``: lists of names, every hook present; the home's
  ``policies.required`` are bound on top)
* ``params``: the campaign's ``params`` (user constants such as ``x`` and ``y``)
* ``principal``: ``user``, ``role``, ``agent_session``, ``harness``, ``host``, ``is_agent``, ``is_human``
* ``transition``: ``from``, ``to``, ``reason``, ``decision``, ``decision_state``, ``decision_scope``
  (of the cited decision), ``evidence``, ``stage`` (verdict hook: ``"propose"``, ``"ratify"`` or
  ``"retry"``, an explicit retry resetting INFRA to PENDING)
* ``outcome``: ``status``, ``reward``, ``passed``, ``exit_code``, ``duration_s``, ``metrics``
* ``classification``: ``kind``, ``reason``, ``retryable``
* ``plan``: ``id``, ``campaign``, ``create``, ``cancel``, ``keep`` (trial counts), ``tasks`` (distinct
  tasks created), ``arms`` and ``kinds`` (created trials per arm and per kind), ``harnesses`` (created
  trials per harness kind, when the campaign is known), ``members_added`` and ``members_removed``
  (sorted users the spec adds to or removes from the applied campaign's ``members``, when the
  campaign is known), ``policies_added`` and ``policies_removed`` (per hook, the sorted names the
  spec binds that the applied campaign did not, and the reverse; a new campaign's bindings are all
  added), ``params_before`` and ``budget_before`` (the applied campaign's ``params`` and
  ``budget``; empty for a new campaign) with ``params_changed`` and ``budget_changed`` (the sorted
  keys the spec adds, removes or sets to another value), ``est_usd`` (only when a caller of
  :func:`approval_context` passes a cost estimate: the control plane has none and never does).
  ``arms``, ``kinds``, ``harnesses``, the two member lists, the two binding maps (every
  hook present) and the four params/budget fields are always present when the campaign is known
  (empty when nothing is created or changed), so ``"command" in plan.harnesses``,
  ``plan.policies_added.confirm != []`` and ``"owner_above" in plan.params_changed`` need no
  ``has()``.

Per-arm verdict counts are not variables: policies call ``arm("<name>")`` (see ``ArmStats.cel_value``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from nacra.core.models import (
    Arm,
    Budget,
    CampaignSpec,
    Classification,
    Decision,
    Host,
    Outcome,
    Plan,
    PolicyBindings,
    PolicyHook,
    Principal,
    Task,
    TaskVersion,
    Trial,
    TrialSpec,
    Verdict,
)

__all__ = [
    "approval_context",
    "arm_vars",
    "bindings_diff",
    "bindings_vars",
    "campaign_vars",
    "changed_keys",
    "classification_vars",
    "confirm_context",
    "host_vars",
    "outcome_vars",
    "placement_context",
    "plan_vars",
    "principal_vars",
    "qualify_context",
    "task_vars",
    "transition_vars",
    "trial_vars",
    "verdict_context",
]

Vars = dict[str, Any]


def _compact(values: Mapping[str, Any]) -> Vars:
    """Drop ``None`` values so unknown fields are absent."""
    return {k: v for k, v in values.items() if v is not None}


# =================================================================================== single vars


def task_vars(task: Task | TaskVersion) -> Vars:
    """``task``: a :class:`TaskVersion` (preferred: the version the trial runs) or a :class:`Task` (head)."""
    if isinstance(task, TaskVersion):
        return _compact(
            {
                "name": task.task,
                "version": task.id,
                "labels": dict(task.labels),
                "author": task.author.user if task.author else None,
            }
        )
    return _compact({"name": task.name, "version": task.head, "labels": dict(task.labels)})


def host_vars(host: Host, *, free_slots: int | None = None) -> Vars:
    """``host``; ``free_slots`` is supplied by the scheduler (slots minus running trials)."""
    labels = dict(host.facts.labels) if host.facts else {}
    labels.update(host.labels)
    return _compact(
        {
            "id": host.id,
            "name": host.name,
            "state": host.state.value,
            "labels": labels,
            "facts": host.facts.model_dump(mode="python") if host.facts else None,
            "slots": host.slots,
            "free_slots": free_slots,
            "user": host.registered_by.user if host.registered_by is not None else None,
            "accepts": list(host.accepts),
        }
    )


def _harness_vars(harness: Any) -> Vars:
    return _compact(
        {
            "kind": harness.kind,
            "version": harness.version,
            "agent": harness.agent,
            "agent_version": harness.agent_version,
            "transforms": list(harness.transforms),
        }
    )


def arm_vars(arm: Arm | TrialSpec) -> Vars:
    """``arm`` from the campaign's :class:`Arm`, or from a :class:`TrialSpec` when only the trial is known
    (then ``labels`` and ``k`` are absent)."""
    if isinstance(arm, TrialSpec):
        return _compact(
            {
                "name": arm.arm,
                "model": arm.model,
                "harness": _harness_vars(arm.harness),
                "accounts": list(arm.accounts),
                "timeout_s": arm.timeout_s,
            }
        )
    return _compact(
        {
            "name": arm.name,
            "model": arm.model,
            "harness": _harness_vars(arm.harness),
            "labels": dict(arm.labels),
            "k": arm.k,
            "kinds": [k.value for k in arm.kinds],
            "accounts": list(arm.accounts),
            "timeout_s": arm.timeout_s,
        }
    )


def trial_vars(trial: Trial) -> Vars:
    spec = trial.spec
    return _compact(
        {
            "id": trial.id,
            "kind": spec.kind.value,
            "index": spec.index,
            "attempt": trial.attempt,
            "attempt_base": trial.attempt_base,
            "max_attempts": spec.max_attempts,
            "state": trial.state.value,
            "verdict": trial.verdict.value,
            "arm": spec.arm,
            "task": spec.task,
            "task_version": spec.task_version,
            "campaign": spec.campaign,
            "host": trial.host,
            "account": trial.account,
        }
    )


def campaign_vars(spec: CampaignSpec) -> Vars:
    budget = _compact(spec.budget.model_dump(mode="python"))
    return {
        "name": spec.name,
        "labels": dict(spec.labels),
        "priority": spec.priority,
        "max_attempts": spec.max_attempts,
        "stop_when": spec.stop_when.mode,
        "budget": budget,
        "harness_kinds": sorted({arm.harness.kind for arm in spec.arms}),
        "members": list(spec.members),
        "policies": bindings_vars(spec.policies),
    }


def bindings_vars(bindings: PolicyBindings) -> Vars:
    """Policy bindings as ``{hook: [names]}`` with every hook present."""
    return {hook.value: bindings.for_hook(hook) for hook in PolicyHook}


def changed_keys(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """The sorted keys ``after`` adds to ``before``, removes from it, or sets to another value
    (compared with their type, so ``2`` and ``2.0`` or ``1`` and ``true`` differ)."""
    return sorted(
        key
        for key in set(before) | set(after)
        if (key in before) != (key in after)
        or (type(before.get(key)), before.get(key)) != (type(after.get(key)), after.get(key))
    )


def bindings_diff(before: PolicyBindings | None, after: PolicyBindings) -> tuple[Vars, Vars]:
    """``(added, removed)``: per hook, the sorted names ``after`` binds that ``before`` did not, and
    the reverse (``before=None``: a new campaign, every binding is added). Every hook is present."""
    added: Vars = {}
    removed: Vars = {}
    for hook in PolicyHook:
        old = set(before.for_hook(hook)) if before is not None else set()
        new = set(after.for_hook(hook))
        added[hook.value] = sorted(new - old)
        removed[hook.value] = sorted(old - new)
    return added, removed


def principal_vars(principal: Principal) -> Vars:
    return _compact(
        {
            "user": principal.user,
            "role": principal.role.value,
            "agent_session": principal.agent_session,
            "harness": principal.harness,
            "host": principal.host,
            "is_agent": principal.is_agent,
            "is_human": principal.is_human,
        }
    )


def transition_vars(
    from_: Verdict | None,
    to: Verdict,
    *,
    reason: str | None = None,
    decision: Decision | str | None = None,
    evidence: Iterable[str] = (),
    stage: str | None = None,
) -> Vars:
    """``transition``: ``from`` is the trial's current verdict, ``to`` the proposed one; ``stage`` is
    ``"propose"``, ``"ratify"``, ``"retry"`` or ``"confirm"`` (a confirm policy is about to ratify
    the outcome-derived verdict; ``principal`` is the system) for verdict policies. A cited decision gives
    ``decision`` (its id) and, when the decision record is known, ``decision_state`` (``proposed``,
    ``ratified``, ``rejected``, ``superseded``) and ``decision_scope``."""
    known = decision if isinstance(decision, Decision) else None
    return _compact(
        {
            "from": Verdict(from_).value if from_ is not None else None,
            "to": Verdict(to).value,
            "reason": reason,
            "decision": known.id if known is not None else decision,
            "decision_state": known.state.value if known is not None else None,
            "decision_scope": known.scope if known is not None else None,
            "evidence": list(evidence),
            "stage": stage,
        }
    )


def outcome_vars(outcome: Outcome) -> Vars:
    return _compact(
        {
            "status": outcome.status.value,
            "reward": outcome.reward,
            "passed": outcome.passed,
            "exit_code": outcome.exit_code,
            "duration_s": outcome.duration_s,
            "metrics": _compact(outcome.metrics),
        }
    )


def classification_vars(classification: Classification) -> Vars:
    return _compact(
        {
            "kind": classification.kind.value,
            "reason": classification.reason,
            "retryable": classification.retryable,
        }
    )


def plan_vars(
    plan: Plan,
    *,
    est_usd: float | None = None,
    campaign: CampaignSpec | None = None,
    members_before: Sequence[str] = (),
    policies_before: PolicyBindings | None = None,
    params_before: Mapping[str, Any] | None = None,
    budget_before: Budget | None = None,
) -> Vars:
    """``plan``: sizes of a desired-state diff, for approval policies (thresholds come from the user).

    With ``campaign`` (the spec the plan was made from), ``harnesses`` counts the created trials per
    harness kind, so a policy can ask for a human before a new ``command`` harness runs,
    ``members_added`` / ``members_removed`` compare its ``members`` with ``members_before`` (the
    applied campaign's; none for a new campaign), so a policy can ask for an owner before a plan
    changes who controls the campaign, and ``policies_added`` / ``policies_removed`` compare its
    bindings with ``policies_before`` (the applied campaign's; ``None`` for a new campaign), so a
    policy can ask for an owner before a plan adds a confirm binding or drops a guard, and
    ``params_before`` / ``budget_before`` (the applied campaign's; ``None`` for a new campaign) give
    ``params_changed`` / ``budget_changed``, so a policy can ask for an owner before a plan changes a
    threshold it reads from them."""
    values: Vars = {
        "id": plan.id,
        "campaign": plan.campaign,
        "create": len(plan.create),
        "cancel": len(plan.cancel),
        "keep": plan.keep,
        "tasks": len({p.task for p in plan.create}),
        "arms": dict(Counter(p.arm for p in plan.create)),
        "kinds": dict(Counter(p.kind.value for p in plan.create)),
        "est_usd": est_usd,
    }
    if campaign is not None:
        kinds = {arm.name: arm.harness.kind for arm in campaign.arms}
        values["harnesses"] = dict(Counter(kinds.get(p.arm, "") for p in plan.create if p.arm in kinds))
        before, after = set(members_before), set(campaign.members)
        values["members_added"] = sorted(after - before)
        values["members_removed"] = sorted(before - after)
        added, removed = bindings_diff(policies_before, campaign.policies)
        values["policies_added"], values["policies_removed"] = added, removed
        params = dict(params_before or {})
        values["params_before"] = params
        values["params_changed"] = changed_keys(params, campaign.params)
        budget = _compact(budget_before.model_dump(mode="python")) if budget_before is not None else {}
        values["budget_before"] = budget
        values["budget_changed"] = changed_keys(budget, _compact(campaign.budget.model_dump(mode="python")))
    return _compact(values)


# ================================================================================ hook contexts


def _campaign_and_params(campaign: CampaignSpec | None) -> Vars:
    if campaign is None:
        return {}
    return {"campaign": campaign_vars(campaign), "params": dict(campaign.params)}


def placement_context(
    *,
    task: Task | TaskVersion,
    host: Host,
    arm: Arm | TrialSpec | None = None,
    trial: Trial | None = None,
    campaign: CampaignSpec | None = None,
    free_slots: int | None = None,
    launcher: str | None = None,
) -> Vars:
    """Variables for ``placement`` policies: may this trial (or hypothetical trial) run on ``host``?
    ``launcher`` is the user a hypothetical trial would be launched by (a trial's own launcher wins)."""
    ctx: Vars = {"task": task_vars(task), "host": host_vars(host, free_slots=free_slots)}
    if arm is None and trial is not None:
        arm = trial.spec
    if arm is not None:
        ctx["arm"] = arm_vars(arm)
    if trial is not None:
        ctx["trial"] = trial_vars(trial)
        launcher = trial.launched_by.user
    if launcher is not None:
        ctx["launcher"] = {"user": launcher}
    ctx.update(_campaign_and_params(campaign))
    return ctx


def qualify_context(*, task: Task | TaskVersion | None = None, campaign: CampaignSpec | None = None) -> Vars:
    """Variables for ``qualify`` policies and ``stop_when`` (per-arm counts come through ``arm()``)."""
    ctx: Vars = {}
    if task is not None:
        ctx["task"] = task_vars(task)
    ctx.update(_campaign_and_params(campaign))
    return ctx


def approval_context(
    *,
    plan: Plan,
    campaign: CampaignSpec | None = None,
    principal: Principal | None = None,
    est_usd: float | None = None,
    members_before: Sequence[str] = (),
    policies_before: PolicyBindings | None = None,
    params_before: Mapping[str, Any] | None = None,
    budget_before: Budget | None = None,
) -> Vars:
    """Variables for ``approval`` policies: ``plan`` sizes plus the campaign config the thresholds
    come from (``params``, ``campaign.budget``). ``members_before``, ``policies_before``,
    ``params_before`` and ``budget_before``: the ``members``, bindings, ``params`` and ``budget`` of
    the campaign as applied so far (``None``: a new campaign), for ``plan.members_added`` /
    ``plan.members_removed``, ``plan.policies_added`` / ``plan.policies_removed`` and
    ``plan.params_before`` / ``params_changed`` / ``budget_before`` / ``budget_changed``."""
    ctx: Vars = {
        "plan": plan_vars(
            plan,
            est_usd=est_usd,
            campaign=campaign,
            members_before=members_before,
            policies_before=policies_before,
            params_before=params_before,
            budget_before=budget_before,
        )
    }
    ctx.update(_campaign_and_params(campaign))
    if principal is not None:
        ctx["principal"] = principal_vars(principal)
    return ctx


def verdict_context(
    *,
    trial: Trial,
    to: Verdict,
    principal: Principal,
    reason: str | None = None,
    decision: Decision | str | None = None,
    evidence: Iterable[str] = (),
    task: TaskVersion | None = None,
    extra: Mapping[str, Any] | None = None,
    stage: str | None = None,
) -> Vars:
    """Variables for ``verdict`` policies (a proposed change of a trial's verdict, or its ratification:
    ``stage``, with the ratifier as ``principal``).

    ``extra`` (for example ``campaign``, ``params``, ``host`` or a richer ``arm``) is merged first; the
    variables that describe the proposal itself always win.
    """
    ctx: Vars = {"arm": arm_vars(trial.spec)}
    if trial.spec.campaign:
        ctx["campaign"] = {"name": trial.spec.campaign}
    ctx.update(extra or {})
    ctx.update(
        {
            "trial": trial_vars(trial),
            "transition": transition_vars(
                trial.verdict, to, reason=reason, decision=decision, evidence=evidence, stage=stage
            ),
            "principal": principal_vars(principal),
        }
    )
    if trial.outcome is not None:
        ctx["outcome"] = outcome_vars(trial.outcome)
    if trial.classification is not None:
        ctx["classification"] = classification_vars(trial.classification)
    if task is not None:
        ctx["task"] = task_vars(task)
    return ctx


def confirm_context(
    *,
    trial: Trial,
    to: Verdict,
    outcome: Outcome,
    classification: Classification,
    extra: Mapping[str, Any] | None = None,
) -> Vars:
    """Variables for ``confirm`` policies: may the outcome-derived verdict ``to`` be ratified at once?"""
    ctx: Vars = {
        "arm": arm_vars(trial.spec),
        "task": {"name": trial.spec.task, "version": trial.spec.task_version},
    }
    if trial.spec.campaign:
        ctx["campaign"] = {"name": trial.spec.campaign}
    ctx.update(extra or {})
    ctx.update(
        {
            "trial": trial_vars(trial),
            "transition": transition_vars(trial.verdict, to, reason=classification.reason),
            "outcome": outcome_vars(outcome),
            "classification": classification_vars(classification),
        }
    )
    return ctx
