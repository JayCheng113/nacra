"""Factories the control plane uses to build this module's components (``nacra.control.wiring``)."""

from __future__ import annotations

from nacra.core.config import LimitConfig, NacraConfig
from nacra.core.interfaces import PolicyEngine
from nacra.policy.cel import CelLimits
from nacra.policy.engine import CelPolicyEngine
from nacra.policy.verdicts import ContextProvider, PolicyVerdictMachine

__all__ = ["cel_limits", "create_policy_engine", "create_verdict_machine"]


def create_policy_engine(cfg: NacraConfig | None = None) -> CelPolicyEngine:
    """The ``PolicyEngine`` of a control plane, with the CEL resource bounds of ``cfg.limits``
    (``policy_max_nodes``, ``policy_macro_depth``, ``policy_eval_steps``, ``policy_eval_timeout_s``);
    policies come from ``cfg.policies_dir`` through ``load_dir``."""
    if cfg is None:
        return CelPolicyEngine()
    return CelPolicyEngine(limits=cel_limits(cfg.limits))


def cel_limits(limits: LimitConfig) -> CelLimits:
    """The :class:`~nacra.policy.cel.CelLimits` that ``limits.policy_*`` configure."""
    return CelLimits(
        max_nodes=limits.policy_max_nodes,
        max_macro_depth=limits.policy_macro_depth,
        max_steps=limits.policy_eval_steps,
        timeout_s=limits.policy_eval_timeout_s,
    )


def create_verdict_machine(
    cfg: NacraConfig | None = None,
    engine: PolicyEngine | None = None,
    *,
    context: ContextProvider | None = None,
) -> PolicyVerdictMachine:
    """The ``VerdictMachine`` of a control plane, evaluating policies with ``engine``.

    ``context`` optionally supplies extra CEL variables per trial (campaign ``params``, task labels,
    ...) to verdict and confirm policies.
    """
    del cfg
    return PolicyVerdictMachine(engine, context=context)
