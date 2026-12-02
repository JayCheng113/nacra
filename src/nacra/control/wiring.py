"""Service construction: find the other modules' implementations and build :class:`Components`.

Modules never import each other's internals; the daemon wires them here through the public names each
module exports from its package (``docs/INTERFACES.md`` rule 2). For each component the first name that
exists is used:

=============  ======================================================================================
component      looked up on the package (first match wins)
=============  ======================================================================================
``tasks``      ``nacra.tasks.open_task_store(cfg)``
``policy``     ``nacra.policy.create_policy_engine(cfg)``, else ``nacra.policy.CelPolicyEngine()``
``verdicts``   ``nacra.policy.create_verdict_machine(cfg, engine, context=...)``, else
               ``nacra.policy.PolicyVerdictMachine(engine)``; ``context`` gives verdict and confirm
               policies the trial's ``campaign`` and ``params``
``blobs``      ``nacra.store.open_blob_store(cfg)`` (the hot tier)
``bundles``    ``nacra.store.open_bundle_reader(cfg, blobs, committed_attempt=..., committed_ref=...)``
``catalog``    ``nacra.store.open_catalog(cfg)``
``mcp``        ``nacra.mcp.create_http_app(plane)``, mounted at ``/mcp``
=============  ======================================================================================

A missing module or name leaves that component unset (operations that need it answer ``unavailable``)
and is logged, so the control plane still starts while modules are being integrated.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from nacra.control.plane import Components
from nacra.core.config import NacraConfig
from nacra.core.models import Trial

if TYPE_CHECKING:
    from nacra.control.plane import ControlPlane
    from nacra.core.bundle import BundleRef

__all__ = [
    "FACTORIES",
    "build_components",
    "build_mounts",
    "committed_attempt_of",
    "committed_ref_of",
    "trial_context_of",
]

log = logging.getLogger("nacra.control.wiring")

FACTORIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "tasks": ("nacra.tasks", ("open_task_store",)),
    "policy": ("nacra.policy", ("create_policy_engine", "CelPolicyEngine")),
    "verdicts": ("nacra.policy", ("create_verdict_machine", "PolicyVerdictMachine")),
    "blobs": ("nacra.store", ("open_blob_store",)),
    "bundles": ("nacra.store", ("open_bundle_reader",)),
    "catalog": ("nacra.store", ("open_catalog",)),
    "mcp": ("nacra.mcp", ("create_http_app",)),
}

CommittedAttempt = Callable[[str], "int | None"]
CommittedRef = Callable[[str], "BundleRef | None"]
TrialContext = Callable[[Trial], Mapping[str, Any]]


def _lookup(component: str) -> tuple[str, Callable[..., Any]] | None:
    module_name, names = FACTORIES[component]
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        log.warning("component %s: module %s cannot be imported", component, module_name)
        return None
    for name in names:
        found = getattr(module, name, None)
        if callable(found):
            return name, found
    log.warning("component %s: %s exports none of %s; it stays unavailable", component, module_name, names)
    return None


def _accepts(func: Callable[..., Any], name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def build_components(
    cfg: NacraConfig,
    *,
    committed_attempt: CommittedAttempt | None = None,
    trial_context: TrialContext | None = None,
    committed_ref: CommittedRef | None = None,
) -> Components:
    """Instantiate every component whose module provides it.

    ``committed_attempt(trial_id)`` lets the bundle reader find the attempt whose bundle was committed,
    ``committed_ref(trial_id)`` that bundle's ref (so the reader can check the index digest);
    ``trial_context(trial)`` supplies extra CEL variables to verdict and confirm policies.
    """
    components = Components()
    if (found := _lookup("tasks")) is not None:
        components.tasks = found[1](cfg)
        components.tasks.init()
    if (found := _lookup("policy")) is not None:
        name, make = found
        components.policy = make(cfg) if name.startswith("create_") else make()
    if components.policy is not None and (found := _lookup("verdicts")) is not None:
        name, make = found
        if not name.startswith("create_"):
            components.verdicts = make(components.policy)
        elif trial_context is not None and _accepts(make, "context"):
            components.verdicts = make(cfg, components.policy, context=trial_context)
        else:
            components.verdicts = make(cfg, components.policy)
    if (found := _lookup("blobs")) is not None:
        components.blobs = found[1](cfg)
    if components.blobs is not None and (found := _lookup("bundles")) is not None:
        make = found[1]
        extra: dict[str, Any] = {}
        if committed_attempt is not None and _accepts(make, "committed_attempt"):
            extra["committed_attempt"] = committed_attempt
        if committed_ref is not None and _accepts(make, "committed_ref"):
            extra["committed_ref"] = committed_ref
        components.bundles = make(cfg, components.blobs, **extra)
    if (found := _lookup("catalog")) is not None:
        components.catalog = found[1](cfg)
    return components


def build_mounts(plane: ControlPlane) -> dict[str, Any]:
    """Sub-apps of nacrad: the MCP server at ``/mcp`` when the mcp module provides it."""
    found = _lookup("mcp")
    return {"/mcp": found[1](plane)} if found is not None else {}


def committed_attempt_of(plane_ref: Callable[[], ControlPlane | None]) -> CommittedAttempt:
    """A resolver over the plane's projections (late-bound: the plane is built after its components)."""

    def resolve(trial_id: str) -> int | None:
        plane = plane_ref()
        if plane is None:
            return None
        trial = plane.repo.trial(trial_id)
        return trial.bundle.attempt if trial is not None and trial.bundle is not None else None

    return resolve


def committed_ref_of(plane_ref: Callable[[], ControlPlane | None]) -> CommittedRef:
    """The committed ``BundleRef`` of a trial from the plane's projections (late-bound)."""

    def resolve(trial_id: str) -> BundleRef | None:
        plane = plane_ref()
        if plane is None:
            return None
        trial = plane.repo.trial(trial_id)
        return trial.bundle if trial is not None else None

    return resolve


def trial_context_of(plane_ref: Callable[[], ControlPlane | None]) -> TrialContext:
    """Extra CEL variables of a trial for verdict and confirm policies: its campaign and ``params``.

    The campaign variables use the policy module's public ``campaign_vars`` when it exports one, so every
    hook sees the same shape.
    """
    try:
        shape: Callable[[Any], Mapping[str, Any]] | None = getattr(
            importlib.import_module("nacra.policy"), "campaign_vars", None
        )
    except ImportError:
        shape = None

    def provide(trial: Trial) -> Mapping[str, Any]:
        plane = plane_ref()
        if plane is None or not trial.spec.campaign:
            return {}
        record = plane.repo.campaign(trial.spec.campaign)
        if record is None:
            return {}
        campaign = dict(shape(record.spec)) if shape is not None else {"name": record.spec.name}
        return {"campaign": campaign, "params": dict(record.spec.params)}

    return provide
