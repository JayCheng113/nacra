"""Policy: CEL engine, hook evaluation, verdict state machine, approval classes, stop_when.

Owner: policy. Implements ``PolicyEngine`` (:class:`CelPolicyEngine`) and ``VerdictMachine``
(:class:`PolicyVerdictMachine`) from :mod:`nacra.core.interfaces`.

Ships mechanisms only: no thresholds, qualification rules, placement rules or model names. Users
write ``policies/<name>.cel`` (see :mod:`nacra.policy.files`) and bind them in ``campaign.yaml``;
:mod:`nacra.policy.context` builds the CEL variables of the verdict, confirm and approval hooks;
the control plane builds a reduced context for placement, qualify, ``stop_when`` and ``tasks.expr``
itself (INTERFACES section 6 lists what each hook gets).

How the pieces fit (``nacra.control.wiring`` calls :func:`create_policy_engine` and
:func:`create_verdict_machine`; the placement and stop contexts below are this module's library
helpers, which have more fields than the control plane passes)::

    engine = create_policy_engine(cfg)
    available = {p.name: p for p in engine.load_dir(cfg.policies_dir)}
    warnings = engine.validate_campaign(spec, available)          # at campaign_apply
    bound = engine.resolve(spec.policies, available)

    check = engine.placement(
        bound[PolicyHook.PLACEMENT], placement_context(task=version, host=host, trial=trial, campaign=spec)
    )
    approval = engine.approval(bound[PolicyHook.APPROVAL], approval_context(plan=plan, campaign=spec))
    stop = engine.stop(
        spec.stop_when, bound[PolicyHook.QUALIFY], arm_stats, qualify_context(task=version, campaign=spec)
    )
    machine = PolicyVerdictMachine(engine, context=lambda trial: {"params": spec.params, ...})
"""

from nacra.policy.context import (
    approval_context,
    arm_vars,
    campaign_vars,
    classification_vars,
    confirm_context,
    host_vars,
    outcome_vars,
    placement_context,
    plan_vars,
    principal_vars,
    qualify_context,
    task_vars,
    transition_vars,
    trial_vars,
    verdict_context,
)
from nacra.policy.engine import BOOL_HOOKS, CelPolicyEngine
from nacra.policy.factories import create_policy_engine, create_verdict_machine
from nacra.policy.files import (
    format_policy_file,
    load_policy_dir,
    load_policy_file,
    make_policy,
    parse_policy_text,
    policy_hash,
)
from nacra.policy.results import ApprovalDecision, DecidedResult, PlacementCheck, StopDecision
from nacra.policy.verdicts import (
    RULE_DECISION,
    RULE_EVIDENCE,
    RULE_RATIFY_ROLE,
    RULE_REWARD,
    RULE_TRANSITION,
    ContextProvider,
    PolicyVerdictMachine,
    derive_verdict,
)

__all__ = [
    "BOOL_HOOKS",
    "RULE_DECISION",
    "RULE_EVIDENCE",
    "RULE_RATIFY_ROLE",
    "RULE_REWARD",
    "RULE_TRANSITION",
    "ApprovalDecision",
    "CelPolicyEngine",
    "ContextProvider",
    "DecidedResult",
    "PlacementCheck",
    "PolicyVerdictMachine",
    "StopDecision",
    "approval_context",
    "arm_vars",
    "campaign_vars",
    "classification_vars",
    "confirm_context",
    "create_policy_engine",
    "create_verdict_machine",
    "derive_verdict",
    "format_policy_file",
    "host_vars",
    "load_policy_dir",
    "load_policy_file",
    "make_policy",
    "outcome_vars",
    "parse_policy_text",
    "placement_context",
    "plan_vars",
    "policy_hash",
    "principal_vars",
    "qualify_context",
    "task_vars",
    "transition_vars",
    "trial_vars",
    "verdict_context",
]
