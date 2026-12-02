"""Dep keys and STALE determination.

Each piece of evidence (a trial) records the ``dep_key`` of the task version it ran against: the
hash of exactly the subtrees its kind depends on (:data:`nacra.core.models.DEP_SUBTREES`):

* oracle = environment + tests + solution + other
* nop    = environment + tests + other
* agent  = instruction + environment + tests + task.toml + other

``other`` is every top-level entry outside the five named subtrees (for example the program a
``command`` harness runs); unknown files may affect any evidence, so every kind depends on it.

When the head of a task moves, evidence whose dep key differs from the new version's dep key for
its kind no longer describes the task. Counted (GENUINE_*) evidence then becomes STALE (the policy
module's ``VerdictMachine.mark_stale`` records it); unfinished trials are outdated and should be
re-planned. Editing ``solution/`` keeps agent evidence; editing ``tests/`` or a top-level file outside
the named subtrees makes every kind stale.
"""

from __future__ import annotations

from collections.abc import Iterable

from nacra.core.models import (
    DEP_SUBTREES,
    REWARD_VERDICTS,
    EvidenceKind,
    TaskSubtree,
    TaskVersion,
    Trial,
)

__all__ = [
    "affected_kinds",
    "changed_subtrees",
    "dep_keys",
    "is_current",
    "outdated_trials",
    "stale_trials",
]


def dep_keys(version: TaskVersion) -> dict[EvidenceKind, str]:
    """The dep key of ``version`` for every kind of evidence."""
    return {kind: version.dep_key(kind) for kind in EvidenceKind}


def changed_subtrees(a: TaskVersion, b: TaskVersion) -> set[TaskSubtree]:
    """Subtrees whose ids differ between two versions (added or removed subtrees count)."""
    return {s for s in TaskSubtree if a.subtrees.get(s) != b.subtrees.get(s)}


def affected_kinds(changed: Iterable[TaskSubtree]) -> set[EvidenceKind]:
    """Kinds of evidence whose dep key changes when ``changed`` subtrees change."""
    changed = set(changed)
    return {kind for kind, deps in DEP_SUBTREES.items() if changed.intersection(deps)}


def is_current(trial: Trial, version: TaskVersion) -> bool:
    """True if the trial's evidence still applies to ``version`` (same task and dep key)."""
    spec = trial.spec
    return spec.task == version.task and spec.dep_key == version.dep_key(spec.kind)


def stale_trials(trials: Iterable[Trial], version: TaskVersion) -> list[Trial]:
    """Trials of ``version.task`` with a counted (GENUINE_*) verdict whose dep key no longer matches.

    These are exactly the trials the control plane hands to ``VerdictMachine.mark_stale`` when the
    task head moves to ``version``.
    """
    return [
        t
        for t in trials
        if t.spec.task == version.task and t.verdict in REWARD_VERDICTS and not is_current(t, version)
    ]


def outdated_trials(trials: Iterable[Trial], version: TaskVersion) -> list[Trial]:
    """Unfinished trials of ``version.task`` that run against an older dep key (to re-plan)."""
    return [
        t for t in trials if t.spec.task == version.task and not t.terminal and not is_current(t, version)
    ]
