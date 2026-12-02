"""Fixtures for the policy module tests (models only; no other module is needed)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from nacra.core.ids import digest_json
from nacra.core.models import (
    Decision,
    DecisionState,
    EvidenceKind,
    HarnessSpec,
    Outcome,
    Policy,
    PolicyHook,
    Principal,
    Role,
    TaskSubtree,
    TaskVersion,
    Trial,
    TrialSpec,
    TrialState,
    Verdict,
)
from nacra.policy import CelPolicyEngine, PolicyVerdictMachine, make_policy

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
VERSION = "a" * 40
OTHER_VERSION = "b" * 40
COMMIT = "c" * 40


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def engine() -> CelPolicyEngine:
    return CelPolicyEngine()


@pytest.fixture
def machine(engine: CelPolicyEngine) -> PolicyVerdictMachine:
    return PolicyVerdictMachine(engine)


@pytest.fixture
def policy() -> Callable[..., Policy]:
    """``policy(name, hook, source, **kwargs)`` -> a hashed Policy."""

    def make(name: str, hook: PolicyHook | str, source: str, **kwargs: Any) -> Policy:
        return make_policy(name, hook, source, **kwargs)

    return make


@pytest.fixture
def carol() -> Principal:
    """A second human owner."""
    return Principal(user="carol", role=Role.OWNER)


@pytest.fixture
def task_version() -> Callable[..., TaskVersion]:
    def make(
        author: Principal | None = None, *, id: str = VERSION, labels: dict[str, str] | None = None
    ) -> TaskVersion:
        return TaskVersion(
            id=id,
            task="toy",
            commit=COMMIT,
            subtrees={s: None for s in TaskSubtree},
            labels=labels or {},
            author=author,
            created_at=NOW,
        )

    return make


@pytest.fixture
def make_trial() -> Callable[..., Trial]:
    def make(
        verdict: Verdict = Verdict.PENDING,
        *,
        id: str = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E",
        kind: EvidenceKind = EvidenceKind.AGENT,
        outcome: Outcome | None = None,
        reward: float | None = None,
        launched_by: Principal | None = None,
        campaign: str | None = "example",
        state: TrialState | None = None,  # default: committed with an outcome, else queued
    ) -> Trial:
        spec = TrialSpec(
            campaign=campaign,
            arm="model-a",
            task="toy",
            task_version=VERSION,
            dep_key=digest_json({"kind": kind.value}),
            kind=kind,
            harness=HarnessSpec(kind="command", command=["python3", "agent.py"]),
            model="model-a",
        )
        return Trial(
            id=id,
            spec=spec,
            key=spec.key(),
            launched_by=launched_by or Principal(user="alice", role=Role.CONTROLLER),
            state=state or (TrialState.QUEUED if outcome is None else TrialState.COMMITTED),
            verdict=verdict,
            reward=reward if verdict.carries_reward else None,
            outcome=outcome,
            created_at=NOW,
            updated_at=NOW,
        )

    return make


@pytest.fixture
def decision() -> Callable[..., Decision]:
    def make(
        state: DecisionState = DecisionState.RATIFIED, *, id: str = "D-1", scope: str = "global"
    ) -> Decision:
        return Decision(
            id=id,
            text="The verifier accepted a shortcut; void its passes.",
            scope=scope,
            state=state,
            proposed_by=Principal(
                user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
            ),
            ratified_by=Principal(user="carol", role=Role.OWNER) if state is DecisionState.RATIFIED else None,
            created_at=NOW,
            ratified_at=NOW if state is DecisionState.RATIFIED else None,
        )

    return make
