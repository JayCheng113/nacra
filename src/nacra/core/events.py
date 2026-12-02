"""Catalog of event kinds.

Every mutation appends exactly one event (plus projection updates) in the same transaction. Kinds are
dotted ``<entity>.<verb>`` strings; ``events_wait(kinds=[...])`` filters by exact kind or by prefix
(``"trial."`` matches every trial event). Payloads (``Event.data``) are secret-free and small; they
reference entities by id rather than embedding large objects.

Only the scaffold owner adds kinds here; modules emit them through the control plane's event log.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["EventKind", "kind_matches"]


class EventKind(StrEnum):
    # system
    # data: version, restart (bool), lease_grace_s (the grace of leases up to the trial TTL),
    # leases_extended, and for a restart under restart grace last_activity (the last sign of life
    # before it, null when none was recorded), outage_s (from last_activity to the restart) and
    # credited_s (what longer leases were extended by: outage_s less the up-time it can hold after
    # the last liveness tick, all of it after a clean stop; null: one TTL each)
    SYSTEM_STARTED = "system.started"
    SYSTEM_PAUSED = "system.paused"  # data: reason
    SYSTEM_RESUMED = "system.resumed"

    # campaigns, controller, plans
    # campaign.planned / campaign.applied also carry prune_plans_before (stored plans to prune)
    CAMPAIGN_PLANNED = "campaign.planned"  # data: plan_id, spec_hash, create, cancel, approval
    CAMPAIGN_APPLIED = "campaign.applied"  # data: plan_id, spec_hash, created, cancelled
    CAMPAIGN_PAUSED = "campaign.paused"
    CAMPAIGN_RESUMED = "campaign.resumed"
    CAMPAIGN_DECIDED = "campaign.decided"  # data: task, task_version, qualified, cancelled, arms
    CONTROLLER_ACQUIRED = "controller.acquired"  # subject: campaign; data: lease_id, epoch, holder
    CONTROLLER_RELEASED = "controller.released"
    CONTROLLER_EXPIRED = "controller.expired"
    PLAN_APPROVED = "plan.approved"  # data: plan_id, approved_by

    # trials
    TRIAL_CREATED = "trial.created"  # data: key, arm, task, task_version, kind, index
    TRIAL_LEASED = "trial.leased"  # data: host, lease_id, epoch, attempt, account
    TRIAL_PHASE = "trial.phase"  # data: phase (only on phase changes, never per heartbeat)
    TRIAL_COMMITTED = "trial.committed"  # data: bundle, outcome, classification, record, stale
    TRIAL_QUARANTINED = "trial.quarantined"  # data: findings count and rules (never values)
    TRIAL_REQUEUED = "trial.requeued"  # data: attempt, reason ("lease_lost" | "infra:<reason>")
    TRIAL_CANCELLED = "trial.cancelled"  # data: reason
    TRIAL_FAILED = "trial.failed"  # data: reason

    # verdicts
    VERDICT_PROPOSED = "verdict.proposed"  # data: record (VerdictRecord)
    VERDICT_RATIFIED = "verdict.ratified"  # data: record, stale (STALE records it owes, if any)
    VERDICT_STALE = "verdict.stale"  # data: trial ids, task, new version, changed subtrees

    # tasks and workspaces
    TASK_VERSION_CREATED = "task.version_created"  # data: version, commit, subtrees, origin, stale
    TASK_HEAD_MOVED = "task.head_moved"  # data: from, to, commit
    TASK_LABELS_SET = "task.labels_set"
    WORKSPACE_OPENED = "workspace.opened"
    WORKSPACE_COMMITTED = "workspace.committed"  # data: WorkspaceCommit
    WORKSPACE_CLOSED = "workspace.closed"
    WORKSPACE_REBASED = "workspace.rebased"  # data: WorkspaceRebase
    WORKSPACE_EXPIRED = "workspace.expired"  # system: its task-edit lease lapsed; the files stay

    # policies and decisions
    POLICY_SET = "policy.set"  # data: name, hook, hash, previous_hash
    POLICY_DELETED = "policy.deleted"
    DECISION_PROPOSED = "decision.proposed"
    DECISION_RATIFIED = "decision.ratified"
    DECISION_REJECTED = "decision.rejected"

    # agent coordination
    WORK_CREATED = "work.created"
    WORK_CLAIMED = "work.claimed"
    WORK_RELEASED = "work.released"  # lease expired or released without result
    WORK_COMPLETED = "work.completed"
    JOURNAL_NOTE = "journal.note"
    JOURNAL_CHECKPOINT = "journal.checkpoint"

    # hosts and accounts
    HOST_REGISTERED = "host.registered"
    HOST_FACTS = "host.facts"  # data: facts digest and the fields that changed
    HOST_DRAINING = "host.draining"  # host_drain (the host keeps its liveness: offline stays offline)
    HOST_RESUMED = "host.resumed"  # host_resume; data: state (active, or offline when not seen lately)
    HOST_OFFLINE = "host.offline"
    HOST_ONLINE = "host.online"  # its worker called again; data: drained (it stays drained)
    # host_forget of an offline host without trial leases: data host, name, last_seen, registered_by
    # (its row is dropped; its worker's next registration creates a new host)
    HOST_FORGOTTEN = "host.forgotten"
    ACCOUNT_SET = "account.set"  # data: name, provider, max_concurrency (never credential values)
    ACCOUNT_COOLDOWN = "account.cooldown"  # data: name, until, reason

    # users and tokens (so these projections, too, can be rebuilt from the log)
    USER_CREATED = "user.created"  # data: user (User)
    TOKEN_CREATED = "token.created"  # noqa: S105 (an event kind) data: token (TokenInfo; digest only)
    TOKEN_REVOKED = "token.revoked"  # noqa: S105 (an event kind) data: token (tok_ id), user, subtree (derived tok_ ids)

    # rollout store (system events; subject: the object key or the trial id concerned)
    # data: what, digest, quarantined, trials (committed refs), found_by, reason (the failure's)
    STORE_CORRUPT = "store.corrupt"
    STORE_REPAIRED = "store.repaired"  # data: found_by (a later verification passed)
    CATALOG_REBUILT = "catalog.rebuilt"  # data: trials, verdicts, by


def kind_matches(kind: str, patterns: list[str] | tuple[str, ...]) -> bool:
    """True if ``kind`` equals a pattern or starts with a pattern ending in ``.``; empty = all."""
    if not patterns:
        return True
    return any(kind == p or (p.endswith(".") and kind.startswith(p)) for p in patterns)
