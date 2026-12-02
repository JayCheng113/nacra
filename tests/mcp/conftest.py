"""Fakes for the MCP tests: a small stateful control plane behind ``ControlAPI``.

``FakePlane`` holds the shared state (op ledger, controller leases, recorded calls); ``FakeControl`` is a
``ControlAPI`` view of it bound to one principal, as the real provider returns for a token. Only the
methods the MCP tools call are implemented; anything else raises ``NotImplementedError``.
"""

from __future__ import annotations

import base64
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import BaseModel

from nacra.core.api import (
    EventPage,
    Mutation,
    PlacementRequest,
    QueryResult,
    RolloutChunk,
    TaskDetail,
)
from nacra.core.errors import (
    CampaignControlled,
    Conflict,
    NotFound,
    OpIdReused,
    PolicyDenied,
    Unauthorized,
)
from nacra.core.ids import digest_json, new_id
from nacra.core.models import (
    ApprovalClass,
    Brief,
    CampaignSpec,
    Decision,
    Event,
    HarnessSpec,
    HostPlacement,
    JournalNote,
    Lease,
    LeaseKind,
    PlacementExplanation,
    Plan,
    PlannedTrial,
    Policy,
    Principal,
    Role,
    Task,
    TaskSubtree,
    TaskVersion,
    Trial,
    TrialSpec,
    TrialState,
    Verdict,
    VerdictRecord,
    Workspace,
    WorkspaceCommit,
    event_hash,
)
from nacra.mcp.caller import Caller
from nacra.policy.files import make_policy

NOW = datetime(2026, 1, 1, tzinfo=UTC)
OID_A = "a" * 40
OID_B = "b" * 40
OID_C = "c" * 40

TOKENS: dict[str, Principal] = {
    "sk-test-FAKE-alice-agent": Principal(
        user="alice", role=Role.CONTROLLER, harness="claude-code", token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D"
    ),
    "sk-test-FAKE-bob-agent": Principal(
        user="bob", role=Role.AUDITOR, token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E"
    ),
    "sk-test-FAKE-carol-agent": Principal(
        user="carol", role=Role.CONTROLLER, token_id="tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F"
    ),
}


def make_lease(holder: Principal, resource: str, kind: LeaseKind = LeaseKind.CONTROLLER) -> Lease:
    return Lease(
        id=new_id("ls"),
        kind=kind,
        resource=resource,
        holder=holder,
        epoch=1,
        ttl_s=300,
        acquired_at=NOW,
        renewed_at=NOW,
        expires_at=NOW + timedelta(seconds=300),
    )


def make_event(seq: int, kind: str, principal: Principal, subject: str | None = None) -> Event:
    fields: dict[str, Any] = {
        "seq": seq,
        "kind": kind,
        "ts": NOW,
        "op_id": None,
        "principal": principal,
        "subject": subject,
        "campaign": None,
        "data": {},
        "prev_hash": None,
    }
    return Event(**fields, hash=event_hash(**fields))


def make_trial(n: int, principal: Principal, campaign: str = "example") -> Trial:
    spec = TrialSpec(
        campaign=campaign,
        arm="model-a",
        task="hello",
        task_version=OID_A,
        dep_key=digest_json(["dep", n]),
        index=n,
        harness=HarnessSpec(kind="command", command=["python3", "agent.py"]),
    )
    return Trial(
        id=f"tr_01JD3Z7K2M8Q4W5X6Y7Z{n:06d}",
        spec=spec,
        key=spec.key(),
        launched_by=principal,
        state=TrialState.QUEUED,
        created_at=NOW,
        updated_at=NOW,
    )


def make_version(task: str = "hello", author: Principal | None = None) -> TaskVersion:
    return TaskVersion(
        id=OID_A,
        task=task,
        commit=OID_B,
        subtrees={TaskSubtree.TESTS: OID_C},
        labels={"suite": "toy"},
        author=author,
        created_at=NOW,
    )


@dataclass
class FakePlane:
    """Shared state of the fake control plane."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    ledger: dict[tuple[str, str], tuple[str, Mutation[Any]]] = field(default_factory=dict)
    controllers: dict[str, Lease] = field(default_factory=dict)
    verdicts: dict[str, Verdict] = field(
        default_factory=lambda: {"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C": Verdict.GENUINE_PASS}
    )
    brief_factory: Callable[[Principal], Brief] | None = None
    events: list[Event] = field(default_factory=list)
    rollout_size: int = 10
    rollout_data: str | None = None
    rollout_encoding: str = "utf-8"
    rollout_ranged: bool = False  # honour offset/limit (bytes) like the real service
    rollout_attempt: int = 3  # the attempt a read without one reads (the committed one)
    query_rows: int = 3
    query_cell: str = "GENUINE_PASS"
    trials: list[Trial] = field(default_factory=list)
    plans: dict[str, CampaignSpec] = field(default_factory=dict)
    released: list[str] = field(default_factory=list)
    revoked: set[str] = field(default_factory=set)
    fail_with: BaseException | None = None
    seq: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def for_token(self, caller: Caller) -> FakeControl:
        if caller.token is None:
            raise Unauthorized("missing token")
        principal = TOKENS.get(caller.token.get_secret_value())
        if principal is None:
            raise Unauthorized("unknown token")
        update: dict[str, Any] = {}
        if caller.session is not None:
            update["agent_session"] = caller.session
        if caller.harness is not None:
            update["harness"] = caller.harness
        return FakeControl(self, principal.model_copy(update=update), caller)

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for method, kwargs in self.calls if method == name]


class FakeControl:
    """``ControlAPI`` bound to one principal."""

    def __init__(self, plane: FakePlane, principal: Principal, caller: Caller | None = None) -> None:
        self.plane = plane
        self.principal = principal
        self.caller = caller

    def __getattr__(self, name: str) -> Any:
        raise NotImplementedError(f"FakeControl.{name}")

    # ----------------------------------------------------------------------------- helpers

    def _record(self, name: str, **kwargs: Any) -> None:
        if self.plane.fail_with is not None:
            raise self.plane.fail_with
        self.plane.calls.append((name, kwargs))

    def _mutate(
        self, op_id: str, body: dict[str, Any], make: Callable[[], BaseModel | list[str]]
    ) -> Mutation[Any]:
        digest = digest_json(body)
        key = (self.principal.user, op_id)
        with self.plane.lock:
            stored = self.plane.ledger.get(key)
            if stored is not None:
                if stored[0] != digest:
                    raise OpIdReused(op_id)
                return stored[1].model_copy(update={"replayed": True})
            result = make()
            self.plane.seq += 1
            mutation = Mutation[Any](op_id=op_id, seq=self.plane.seq, result=result)
            self.plane.ledger[key] = (digest, mutation)
            return mutation

    # -------------------------------------------------------------------------------- reads

    def whoami(self) -> Principal:
        return self.principal

    def brief(self, scope: str = "all", budget_tokens: int = 2000) -> Brief:
        self._record("brief", scope=scope, budget_tokens=budget_tokens)
        if self.plane.brief_factory is not None:
            return self.plane.brief_factory(self.principal)
        mine = [ls for ls in self.plane.controllers.values() if ls.holder == self.principal]
        others = [ls for ls in self.plane.controllers.values() if ls.holder != self.principal]
        return Brief(
            scope=scope,
            cursor=self.plane.seq,
            generated_at=NOW,
            progress={"example": {"total": 2, "states": {"queued": 2}, "verdicts": {"PENDING": 2}}},
            my_leases=mine,
            others_leases=others,
        )

    def events_wait(
        self,
        since_seq: int,
        kinds: Sequence[str] = (),
        timeout_s: float = 30,
        limit: int = 200,
        linger_s: float = 0,
    ) -> EventPage:
        self._record(
            "events_wait",
            since_seq=since_seq,
            kinds=list(kinds),
            timeout_s=timeout_s,
            limit=limit,
            linger_s=linger_s,
        )
        events = [e for e in self.plane.events if e.seq > since_seq][:limit]
        return EventPage(
            events=events, next_seq=events[-1].seq if events else since_seq, timed_out=not events
        )

    def task_get(self, task: str, version: str | None = None) -> TaskDetail:
        self._record("task_get", task=task, version=version)
        if task != "hello":
            raise NotFound("task", task)
        t = Task(name=task, head=OID_A, head_commit=OID_B, created_at=NOW, updated_at=NOW)
        return TaskDetail(task=t, version=make_version(task), is_head=version is None)

    def explain_placement(
        self, trial: str | None = None, request: PlacementRequest | None = None
    ) -> PlacementExplanation:
        self._record("explain_placement", trial=trial, request=request)
        host = HostPlacement(
            host="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", name="box-1", eligible=False, violated=["timing"]
        )
        return PlacementExplanation(trial=trial, task=request.task if request else "hello", hosts=[host])

    def results_query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        self._record("results_query", sql=sql, max_rows=max_rows)
        rows = [[i, self.plane.query_cell, 1.0] for i in range(self.plane.query_rows)]
        return QueryResult(columns=["i", "verdict", "reward"], rows=rows, elapsed_ms=1.5)

    def task_list(self, labels: dict[str, str] | None = None) -> list[Task]:
        self._record("task_list", labels=labels)
        task = Task(
            name="hello",
            head=OID_A,
            head_commit=OID_B,
            labels={"suite": "toy"},
            created_at=NOW,
            updated_at=NOW,
        )
        if labels and any(task.labels.get(k) != v for k, v in labels.items()):
            return []
        return [task]

    def policy_list(self) -> list[Policy]:
        self._record("policy_list")
        return [make_policy("confirm_completed", "confirm", 'outcome.status == "completed"', fix="ratify")]

    def trial_list(
        self,
        campaign: str | None = None,
        state: str | None = None,
        verdict: Verdict | None = None,
        limit: int = 200,
        after: str | None = None,
    ) -> list[Trial]:
        self._record("trial_list", campaign=campaign, state=state, verdict=verdict, limit=limit, after=after)
        found = [
            t
            for t in self.plane.trials
            if (campaign is None or t.spec.campaign == campaign) and (state is None or t.state.value == state)
        ]
        if after is not None:
            found = found[[t.id for t in found].index(after) + 1 :]
        return found[:limit]

    def rollout_read(
        self, trial: str, path: str, offset: int = 0, limit: int = 65536, attempt: int | None = None
    ) -> RolloutChunk:
        self._record("rollout_read", trial=trial, path=path, offset=offset, limit=limit, attempt=attempt)
        data = (
            self.plane.rollout_data if self.plane.rollout_data is not None else "x" * self.plane.rollout_size
        )
        if self.plane.rollout_ranged:
            raw = data.encode()
            part = raw[offset : offset + limit]
            return RolloutChunk(
                trial=trial,
                path=path,
                offset=offset,
                size=len(raw),
                encoding="base64",
                data=base64.b64encode(part).decode(),
                eof=offset + len(part) >= len(raw),
                next_offset=offset + len(part),
                attempt=attempt or self.plane.rollout_attempt,
            )
        return RolloutChunk(
            trial=trial,
            path=path,
            offset=offset,
            size=len(data),
            encoding=self.plane.rollout_encoding,  # type: ignore[arg-type]
            data=data,
            eof=True,
            attempt=attempt or self.plane.rollout_attempt,
        )

    # ---------------------------------------------------------------------------- mutations

    def controller_acquire(self, campaign: str, op_id: str) -> Mutation[Lease]:
        self._record("controller_acquire", campaign=campaign, op_id=op_id)

        def make() -> Lease:
            held = self.plane.controllers.get(campaign)
            if held is not None and held.holder != self.principal:
                raise CampaignControlled(campaign, held.holder.label)
            lease = held or make_lease(self.principal, f"campaign:{campaign}")
            self.plane.controllers[campaign] = lease
            return lease

        return self._mutate(op_id, {"campaign": campaign}, make)

    def workspace_open(self, task: str, op_id: str) -> Mutation[Workspace]:
        self._record("workspace_open", task=task, op_id=op_id)

        def make() -> Workspace:
            return Workspace(
                id=new_id("ws"),
                task=task,
                base_commit=OID_B,
                base_version=OID_A,
                path="/tmp/nacra-test/ws",
                holder=self.principal,
                lease_id=new_id("ls"),
                opened_at=NOW,
            )

        return self._mutate(op_id, {"task": task}, make)

    def workspace_commit(
        self, workspace: str, message: str, if_base: str, op_id: str
    ) -> Mutation[WorkspaceCommit]:
        self._record("workspace_commit", workspace=workspace, message=message, if_base=if_base, op_id=op_id)
        if if_base != OID_B:
            raise Conflict("task head moved", current=OID_C, expected=if_base, preview="<<<<<<< ours")

        def make() -> WorkspaceCommit:
            return WorkspaceCommit(
                workspace=workspace,
                task="hello",
                commit=OID_C,
                version=OID_C,
                previous_version=OID_A,
                changed=[TaskSubtree.TESTS],
                invalidated=["tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"],
            )

        return self._mutate(op_id, {"workspace": workspace, "message": message, "if_base": if_base}, make)

    def controller_release(self, campaign: str, lease_id: str, op_id: str) -> Mutation[None]:
        self._record("controller_release", campaign=campaign, lease_id=lease_id, op_id=op_id)

        def make() -> None:
            held = self.plane.controllers.get(campaign)
            if held is None or held.id != lease_id:
                raise NotFound("controller lease", lease_id)
            del self.plane.controllers[campaign]
            self.plane.released.append(lease_id)

        return self._mutate(op_id, {"campaign": campaign, "lease_id": lease_id}, make)

    def workspace_close(self, workspace: str, op_id: str) -> Mutation[None]:
        self._record("workspace_close", workspace=workspace, op_id=op_id)
        return self._mutate(op_id, {"workspace": workspace}, lambda: None)

    def journal_append(
        self, text: str, op_id: str, campaign: str | None = None, kind: str = "note"
    ) -> Mutation[JournalNote]:
        self._record("journal_append", text=text, op_id=op_id, campaign=campaign, kind=kind)

        def make() -> JournalNote:
            return JournalNote(
                id=new_id("jn"), campaign=campaign, kind=kind, author=self.principal, text=text, ts=NOW
            )

        return self._mutate(op_id, {"text": text, "campaign": campaign, "kind": kind}, make)

    def campaign_apply(
        self, spec: CampaignSpec | None, op_id: str, dry_run: bool = True, plan_id: str | None = None
    ) -> Mutation[Plan]:
        self._record("campaign_apply", spec=spec, op_id=op_id, dry_run=dry_run, plan_id=plan_id)
        if spec is None:
            if plan_id not in self.plane.plans:
                raise NotFound("plan", str(plan_id))
            spec = self.plane.plans[plan_id]

        def make() -> Plan:
            create = [
                PlannedTrial(
                    arm=arm.name,
                    task="hello",
                    task_version=OID_A,
                    kind=arm.kinds[0],
                    index=i,
                    key=digest_json([arm.name, i]),
                )
                for arm in spec.arms
                for i in range(arm.k)
            ]
            plan_ref = plan_id or new_id("pl")
            self.plane.plans[plan_ref] = spec
            return Plan(
                id=plan_ref,
                campaign=spec.name,
                spec_hash=spec.spec_hash(),
                create=create,
                approval=ApprovalClass.CONTROLLER,
                created_at=NOW,
                expires_at=NOW + timedelta(seconds=600),
                created_by=self.principal,
                applied=not dry_run,
            )

        body = {"spec": spec.spec_hash(), "dry_run": dry_run, "plan_id": plan_id}
        return self._mutate(op_id, body, make)

    def trial_cancel(self, ids: Sequence[str], reason: str, op_id: str) -> Mutation[list[str]]:
        self._record("trial_cancel", ids=list(ids), reason=reason, op_id=op_id)
        return self._mutate(op_id, {"ids": list(ids), "reason": reason}, lambda: list(ids))

    def trial_retry(
        self, ids: Sequence[str], reason: str, op_id: str, quarantined: bool = False
    ) -> Mutation[list[str]]:
        self._record("trial_retry", ids=list(ids), reason=reason, op_id=op_id, quarantined=quarantined)
        args = {"ids": list(ids), "reason": reason, "quarantined": quarantined}
        return self._mutate(op_id, args, lambda: list(ids))

    def verdict_propose(
        self,
        trial: str,
        verdict: Verdict,
        op_id: str,
        reason: str | None = None,
        evidence: Sequence[str] = (),
        decision: str | None = None,
        supersedes: Verdict | None = None,
    ) -> Mutation[VerdictRecord]:
        self._record(
            "verdict_propose",
            trial=trial,
            verdict=verdict,
            op_id=op_id,
            reason=reason,
            evidence=list(evidence),
            decision=decision,
            supersedes=supersedes,
        )
        current = self.plane.verdicts.get(trial)
        if current is None:
            raise NotFound("trial", trial)
        if current is Verdict.GENUINE_PASS and verdict is Verdict.VOID and decision is None:
            raise PolicyDenied(
                rule="core.verdict.decision",
                fix="propose a decision with decision_propose and wait for a human to ratify it",
            )

        def make() -> VerdictRecord:
            return VerdictRecord(
                trial=trial,
                verdict=verdict,
                reason=reason,
                previous=current,
                proposed_by=self.principal,
                decision=decision,
                evidence=list(evidence),
                at=NOW,
            )

        body = {
            "trial": trial,
            "verdict": verdict,
            "reason": reason,
            "evidence": list(evidence),
            "decision": decision,
        }
        return self._mutate(op_id, body, make)

    def decision_propose(
        self,
        text: str,
        op_id: str,
        scope: str = "global",
        links: Sequence[str] = (),
        supersedes: str | None = None,
    ) -> Mutation[Decision]:
        self._record(
            "decision_propose", text=text, op_id=op_id, scope=scope, links=list(links), supersedes=supersedes
        )

        def make() -> Decision:
            return Decision(
                id=f"D-{self.plane.seq + 1}",
                text=text,
                scope=scope,
                links=list(links),
                proposed_by=self.principal,
                supersedes=supersedes,
                created_at=NOW,
            )

        return self._mutate(op_id, {"text": text, "scope": scope, "links": list(links)}, make)


def journal_note(author: Principal, text: str) -> JournalNote:
    return JournalNote(id=new_id("jn"), kind="checkpoint", author=author, text=text, ts=NOW)


@pytest.fixture
def plane() -> FakePlane:
    return FakePlane()


@pytest.fixture
def agent_principal() -> Principal:
    return TOKENS["sk-test-FAKE-alice-agent"].model_copy(
        update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"}
    )


@pytest.fixture
def control(plane: FakePlane, agent_principal: Principal) -> FakeControl:
    return FakeControl(plane, agent_principal)


class Factories:
    """Model factories for the tests (conftest modules are not importable by name)."""

    now = NOW
    oid_a = OID_A
    oid_b = OID_B
    oid_c = OID_C
    tokens = TOKENS
    lease = staticmethod(make_lease)
    event = staticmethod(make_event)
    trial = staticmethod(make_trial)
    note = staticmethod(journal_note)
    version = staticmethod(make_version)
    control = FakeControl
    plane = FakePlane


@pytest.fixture
def fx() -> Factories:
    return Factories()
