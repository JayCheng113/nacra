"""Result models of the policy engine beyond :class:`~nacra.core.models.PolicyResult`.

They are plain data (pydantic), so the control plane can put them into events, plans and placement
explanations as they are. Each carries the hashes of the policies it evaluated.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from nacra.core.models import ApprovalClass, PolicyResult
from nacra.core.types import Digest, NacraModel

__all__ = ["ApprovalDecision", "DecidedResult", "PlacementCheck", "StopDecision"]


class PlacementCheck(NacraModel):
    """Placement policies for one (trial, host) pair. Without policies every host is eligible."""

    eligible: bool
    violated: list[str] = Field(default_factory=list)  # policies that were false or failed
    reasons: list[str] = Field(default_factory=list)  # one per violation: the fix, or the error
    results: list[PolicyResult] = Field(default_factory=list)

    @property
    def policy_hashes(self) -> list[str]:
        return [r.hash for r in self.results]


class ApprovalDecision(NacraModel):
    """Approval class of a plan: the strictest class the approval policies returned.

    A policy that fails or returns something other than ``auto``/``controller``/``owner`` counts as
    ``owner`` (fail closed). Without approval policies the class is ``controller``.
    """

    approval: ApprovalClass
    policies: list[str] = Field(default_factory=list)  # policies that set this class (Plan.approval_policies)
    results: list[PolicyResult] = Field(default_factory=list)

    @property
    def policy_hashes(self) -> list[str]:
        return [r.hash for r in self.results]


class DecidedResult(NacraModel):
    """Can the result of the qualify policies still change, whatever the remaining trials return?

    Each remaining trial of an arm (``ArmStats.remaining``: pending, stale, infra or not yet run)
    may end as a genuine pass, a genuine fail, or uncounted (counted as ``void``); ``decided`` is true
    when the qualify result is the same in every such final state.

    * ``referenced``: arms whose statistics the qualify policies read (every arm, if a policy calls
      ``arm()`` with a computed name).
    * ``settled``: referenced arms whose remaining trials cannot change the result, whatever the
      other arms' trials return. ``stop_when: decided`` may stop these arms. Arms the policies do not
      read are never settled (their trials are not about qualification).
    * ``exhaustive`` is false when a search budget was exceeded; the answer is then conservative
      (an arm is reported settled, or the result decided, only when that is certain).
    * A policy error in any reachable final state means not decided: a broken policy never stops
      trials.
    """

    decided: bool
    qualified: bool | None = None  # the value the qualify result is decided to (None if not decided)
    referenced: list[str] = Field(default_factory=list)
    settled: list[str] = Field(default_factory=list)
    exhaustive: bool = True
    scenarios: int = Field(default=0, ge=0)  # combinations of outcomes examined
    evaluations: int = Field(default=0, ge=0)  # CEL evaluations used
    policy_hashes: list[Digest] = Field(default_factory=list)


class StopDecision(NacraModel):
    """What ``stop_when`` says for one task of a campaign right now.

    * ``complete``: never stops early (``stop=False``).
    * ``decided``: ``stop`` when the qualify result is decided; ``stop_arms`` are the settled arms
      (possibly some arms before the whole result is decided).
    * ``expr``: ``stop`` when the CEL expression is true; then every arm stops. An error never stops.
    """

    mode: Literal["complete", "decided", "expr"]
    stop: bool
    stop_arms: list[str] = Field(default_factory=list)
    qualified: bool | None = None
    reason: str = ""
    error: str | None = None
    decided: DecidedResult | None = None
    policy_hashes: list[Digest] = Field(default_factory=list)
