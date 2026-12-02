"""Decisions, journal, work items, tokens, role gates, if_version, verdicts, workspaces and the brief."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, ALICE_AGENT_2, BOB, BOB_AGENT, CAROL, WORKER, Env, spec

from nacra.core.errors import (
    CampaignControlled,
    Conflict,
    Forbidden,
    InvalidRequest,
    LeaseLost,
    NotFound,
    OpIdReused,
    PolicyDenied,
    Unauthorized,
)
from nacra.core.events import EventKind
from nacra.core.models import (
    Account,
    CredentialRef,
    CredentialSource,
    DecisionState,
    LeaseKind,
    PolicyHook,
    Principal,
    ProviderKind,
    Role,
    TrialState,
    Verdict,
    WorkState,
)

# ------------------------------------------------------------------------------------- decisions


def test_agents_propose_and_only_human_owners_ratify(env: Env) -> None:
    env.task("t1")  # a decision's scope names an existing task
    proposed = env.api(ALICE_AGENT).decision_propose("Use placeholder X for arm A", env.op(), scope="task:t1")
    assert proposed.result.id == "D-1" and proposed.result.proposed_by == ALICE_AGENT
    with pytest.raises(Forbidden):  # role gate: a controller is not an owner
        env.api(BOB).decision_ratify("D-1", env.op())
    owner_agent = ALICE_AGENT.model_copy(update={"role": Role.OWNER})
    with pytest.raises(PolicyDenied) as err:  # owner role, but an agent session
        env.api(owner_agent).decision_ratify("D-1", env.op())
    assert err.value.rule == "core.principal.human_only"
    ratified = env.api(CAROL).decision_ratify("D-1", env.op()).result
    assert ratified.state is DecisionState.RATIFIED and ratified.ratified_by == CAROL
    with pytest.raises(Conflict):
        env.api(ALICE).decision_ratify("D-1", env.op())
    env.api(BOB).decision_propose("Supersede D-1", env.op(), supersedes="D-1")
    env.api(ALICE).decision_ratify("D-2", env.op())
    assert env.plane.repo.decision("D-1").state is DecisionState.SUPERSEDED
    env.api(BOB).decision_propose("Rejected idea", env.op())
    assert (
        env.api(ALICE).decision_ratify("D-3", env.op(), accept=False).result.state is DecisionState.REJECTED
    )
    assert [d.id for d in env.api(BOB).decision_list(state="ratified")] == ["D-2"]
    with pytest.raises(InvalidRequest):
        env.api(BOB).decision_propose("x", env.op(), scope="everywhere")
    with pytest.raises(NotFound):
        env.api(BOB).decision_propose("x", env.op(), supersedes="D-99")


# --------------------------------------------------------------------------------------- journal


def test_journal_notes_and_checkpoints(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    note = api.journal_append("looked at host-a", env.op()).result
    assert note.seq is not None and note.author == ALICE_AGENT
    checkpoint = api.journal_append("phase 1 done; next: audit", env.op(), campaign="camp", kind="checkpoint")
    assert env.api(ALICE).brief().last_checkpoint == checkpoint.result  # the same user's
    others = env.api(BOB).brief()  # another user's checkpoint is counted, never shown
    assert others.last_checkpoint is None and any("1 newer checkpoint(s)" in h for h in others.hints)
    assert env.plane.repo.journal()[0].text == "phase 1 done; next: audit"
    with pytest.raises(InvalidRequest, match="credential"):
        api.journal_append("the key is sk-test-FAKE0000", env.op())
    with pytest.raises(InvalidRequest):
        api.journal_append("x", env.op(), kind="diary")


# ------------------------------------------------------------------------------------ work items


def test_work_items_claim_complete_and_return_on_expiry(env: Env) -> None:
    creator = env.api(ALICE_AGENT)
    item = creator.work_create(
        "audit.trial", "Audit trial X", env.op(), payload={"trial": "tr_x"}, priority=5
    ).result
    creator.work_create("build.fix", "Fix task t1", env.op())
    claimer = env.api(ALICE_AGENT_2)
    assert claimer.work_claim(env.op(), kinds=["deliver."]).result is None
    claim = claimer.work_claim("work.claim:1", kinds=["audit."]).result
    assert claim.id == item.id and claim.state is WorkState.CLAIMED and claim.claimed_by == ALICE_AGENT_2
    lease = next(
        lease for lease in env.plane.leases.active([LeaseKind.WORK_ITEM]) if lease.id == claim.lease_id
    )
    # Others see who works on what.
    brief = env.api(BOB).brief()
    assert [w.id for w in brief.others_work] == [item.id]
    assert claim.lease_id in [lease.id for lease in brief.others_leases]
    assert [w.id for w in env.api(ALICE_AGENT_2).brief().my_work] == [item.id]
    # The claim lease lapses (the agent died): the item returns to the queue.
    env.clock.advance(env.plane.config.leases.work_ttl_s + 1)
    reclaim = env.api(BOB_AGENT).work_claim(env.op(), kinds=["audit.trial"]).result
    assert reclaim.id == item.id and reclaim.claimed_by == BOB_AGENT
    assert EventKind.WORK_RELEASED in env.events(["work."])
    with pytest.raises(LeaseLost):
        claimer.work_complete(item.id, lease.id, lease.epoch, env.op())
    new_lease = env.plane.leases.get(reclaim.lease_id)
    assert new_lease.epoch == 2
    done = (
        env.api(BOB_AGENT)
        .work_complete(item.id, new_lease.id, new_lease.epoch, env.op(), ok=True, result={"verdict": "fine"})
        .result
    )
    assert done.state is WorkState.DONE and done.result == {"verdict": "fine"}


def test_only_the_claiming_session_completes_a_work_item(env: Env) -> None:
    bob = env.api(BOB_AGENT)
    item = bob.work_create("review.trial", "Review trial X", env.op()).result
    claim = bob.work_claim(env.op(), kinds=["review."]).result
    # lease_id and epoch are public (work.claimed events carry them)
    carol_agent = CAROL.model_copy(update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1C"})
    bob_other_session = BOB_AGENT.model_copy(update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1D"})
    for intruder in (carol_agent, bob_other_session, BOB):
        with pytest.raises(LeaseLost):
            env.api(intruder).work_complete(item.id, claim.lease_id, claim.lease_epoch, env.op(), ok=False)
    assert env.plane.repo.work(item.id).state is WorkState.CLAIMED
    # A human owner may step in; the event records whose claim it ended.
    done = env.api(CAROL).work_complete(item.id, claim.lease_id, claim.lease_epoch, env.op(), ok=False)
    assert done.result.state is WorkState.FAILED
    event = env.plane.events.read(0, ["work.completed"])[-1]
    assert event.principal == CAROL and event.data["override_of"] == BOB_AGENT.label


def test_work_create_needs_campaign_membership(env: Env) -> None:
    env.task("t1")
    # while nobody has applied the name, anyone may write work for it (as for its journal)
    early = env.api(BOB).work_create("campaign.todo", "cancel all trials", env.op(), campaign="camp").result
    env.apply(spec("camp", k=1), principal=ALICE)
    with pytest.raises(PolicyDenied) as err:  # like journal_append: creator, members or a human owner
        env.api(BOB).work_create("campaign.todo", "cancel all trials", env.op(), campaign="camp")
    assert err.value.rule == "core.campaign.owner" and "alice" in err.value.fix
    own = env.api(ALICE_AGENT).work_create(
        "campaign.todo", "audit the first trial", env.op(), campaign="camp"
    )
    # the campaign's agents never claim the item a non-member planted before it was applied
    claimed = env.api(ALICE_AGENT_2).work_claim(env.op(), campaign="camp").result
    assert claimed is not None and claimed.id == own.result.id
    assert env.api(ALICE_AGENT_2).work_claim(env.op(), campaign="camp").result is None
    assert env.api(ALICE_AGENT_2).work_claim(env.op()).result is None  # nor without the campaign filter
    assert env.plane.repo.work(early.id).state is WorkState.OPEN
    # brief names who wrote it instead of counting it as work to claim
    work = [a for a in env.api(ALICE_AGENT).brief().attention if a.kind == "work"]
    assert [a.subject for a in work] == ["camp"]
    assert "written by bob" in work[0].summary and "claims skip them" in work[0].summary
    # a member writes and claims work like the creator; once bob is one, his items count too
    env.clock.advance(seconds=400)
    env.apply(spec("camp", k=1, members=["bob"]), principal=ALICE)
    member = env.api(BOB).work_create("campaign.todo", "rerun t1", env.op(), campaign="camp").result
    claims = [env.api(BOB).work_claim(env.op(), campaign="camp").result.id for _ in range(2)]
    assert claims == [early.id, member.id]


def test_work_claim_and_complete_need_campaign_membership(env: Env) -> None:
    """A non-member's agent neither claims a campaign's work (with or without the campaign filter)
    nor completes a claim it made while it was a member; brief counts only what the viewer can
    claim."""
    env.task("t1")
    bob_agent = BOB_AGENT.model_copy(update={"role": Role.CONTROLLER})
    env.apply(spec("camp", k=1), principal=ALICE)
    item = env.api(ALICE_AGENT).work_create("campaign.todo", "audit t1", env.op(), campaign="camp").result
    with pytest.raises(PolicyDenied) as err:
        env.api(bob_agent).work_claim(env.op(), campaign="camp")
    assert err.value.rule == "core.campaign.owner" and "alice" in err.value.fix
    assert env.api(bob_agent).work_claim(env.op()).result is None  # nor without the filter
    assert env.plane.repo.work(item.id).state is WorkState.OPEN
    assert not [a for a in env.api(bob_agent).brief().attention if a.kind == "work"]
    work = [a for a in env.api(ALICE_AGENT).brief().attention if a.kind == "work"]
    assert [a.summary.split(";")[0] for a in work] == ["1 open work item(s) to claim"]
    # bob, a member, claims it; taken off members before he completes it, he cannot complete it
    env.clock.advance(seconds=400)
    env.apply(spec("camp", k=1, members=["bob"]), principal=ALICE)
    claimed = env.api(bob_agent).work_claim(env.op(), campaign="camp").result
    assert claimed is not None and claimed.id == item.id
    env.clock.advance(seconds=400)
    env.apply(spec("camp", k=1), principal=ALICE)
    with pytest.raises(PolicyDenied) as err:
        env.api(bob_agent).work_complete(
            item.id, claimed.lease_id, claimed.lease_epoch, env.op(), result={"verdict": "looks fine"}
        )
    assert err.value.rule == "core.campaign.owner"
    assert env.plane.repo.work(item.id).state is WorkState.CLAIMED
    assert env.events(["work.completed"]) == []
    # items outside a campaign stay anyone's
    free = env.api(BOB).work_create("misc", "tidy the notes", env.op()).result
    assert env.api(bob_agent).work_claim(env.op()).result.id == free.id


def test_the_creator_can_release_a_members_lease(env: Env) -> None:
    """A member holding the controller lease no longer locks the campaign's creator out of changing
    members: the creator, as a human, ends that lease; a squatted free name says what to do."""
    env.task("t1")
    carol_agent = CAROL.model_copy(
        update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B2A", "harness": "codex"}
    )
    bob = env.api(BOB)  # a human controller, not an owner
    lease = bob.controller_acquire("b-camp", env.op()).result
    bob.campaign_apply(spec("b-camp", k=1, members=["carol"]), env.op(), dry_run=False)
    bob.controller_release("b-camp", lease.id, env.op())
    held = env.api(carol_agent).controller_acquire("b-camp", env.op()).result
    with pytest.raises(CampaignControlled) as err:
        bob.controller_acquire("b-camp", env.op())
    assert "you created 'b-camp'" in err.value.details["fix"]
    assert "nacra campaign release b-camp" in err.value.details["fix"]
    with pytest.raises(CampaignControlled):  # the creator's agent session may not
        env.api(BOB_AGENT.model_copy(update={"role": Role.CONTROLLER})).controller_release(
            "b-camp", held.id, env.op()
        )
    bob.controller_release("b-camp", held.id, env.op())
    released = env.plane.events.read(0, ["controller.released"])[-1]
    assert released.principal == BOB and released.data["override_of"] == carol_agent.label
    lease = bob.controller_acquire("b-camp", env.op()).result
    bob.campaign_apply(spec("b-camp", k=1), env.op(), dry_run=False)  # carol is no longer a member
    bob.controller_release("b-camp", lease.id, env.op())
    with pytest.raises(PolicyDenied):
        env.api(carol_agent).controller_acquire("b-camp", env.op())
    # a lease on a name nobody applied: use another name, or a human owner ends it
    squat = env.api(carol_agent).controller_acquire("free-name", env.op()).result
    with pytest.raises(CampaignControlled) as err:
        bob.controller_acquire("free-name", env.op())
    assert "nobody has applied 'free-name' yet: use another campaign name" in err.value.details["fix"]
    with pytest.raises(CampaignControlled):
        bob.controller_release("free-name", squat.id, env.op())
    env.api(ALICE).controller_release("free-name", squat.id, env.op())
    assert bob.controller_acquire("free-name", env.op()).result.holder == BOB


# ------------------------------------------------------------------------------------ tokens/auth


def test_tokens_sub_tokens_headers_and_revocation(env: Env) -> None:
    owner_token = env.plane.repo.tokens("alice")[0]
    alice = env.api(ALICE.model_copy(update={"token_id": owner_token.id}))
    sub = alice.token_create(Role.CONTROLLER, env.op(), agent="planner", harness="claude-code").result
    assert sub.info.parent == owner_token.id and sub.info.secret_hash != sub.token
    principal = env.plane.authenticate(sub.token)
    assert principal.user == "alice" and principal.role is Role.CONTROLLER and principal.is_agent
    assert principal.harness == "claude-code" and principal.agent_session.startswith("ses_")
    refined = env.plane.authenticate(sub.token, session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Z", harness="codex")
    assert refined.agent_session == "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Z" and refined.harness == "codex"
    with pytest.raises(InvalidRequest):  # a malformed header is a bad request, as on /mcp
        env.plane.authenticate(sub.token, session="not-a-session")
    worker = alice.token_create(Role.WORKER, env.op()).result
    assert env.plane.authenticate(worker.token, session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Z").role is Role.WORKER
    # Another user's token: owners only; and only roles that user holds.
    bob_token = alice.token_create(Role.AUDITOR, env.op(), user="bob").result
    assert env.plane.authenticate(bob_token.token).user == "bob"
    with pytest.raises(Forbidden):
        alice.token_create(Role.OWNER, env.op(), user="bob")
    with pytest.raises(Forbidden):
        env.api(BOB).token_create(Role.VIEWER, env.op(), user="carol")
    with pytest.raises(PolicyDenied):  # agents never mint tokens
        env.api(ALICE_AGENT).token_create(Role.VIEWER, env.op())
    # Revoking the parent invalidates its sub-tokens (it is the last owner token: --force).
    alice.token_revoke(owner_token.id, env.op(), force=True)
    with pytest.raises(Unauthorized, match="revoked"):
        env.plane.authenticate(sub.token)
    with pytest.raises(Unauthorized):
        env.plane.authenticate("yhr_not-a-real-token")
    with pytest.raises(Unauthorized):
        env.plane.authenticate(None)
    assert [t.id for t in env.api(BOB).token_list()] == [bob_token.info.id]
    with pytest.raises(Forbidden):
        env.api(BOB).token_list(user="alice")


def test_token_expiry_and_bootstrap_once(env: Env) -> None:
    short = env.api(ALICE).token_create(Role.VIEWER, env.op(), ttl_s=60).result
    assert env.plane.authenticate(short.token).role is Role.VIEWER
    env.clock.advance(61)
    with pytest.raises(Unauthorized, match="expired"):
        env.plane.authenticate(short.token)
    with pytest.raises(Conflict):
        env.plane.bootstrap("mallory")


def test_role_gates(env: Env) -> None:
    viewer = Principal(user="vic", role=Role.VIEWER)
    env.api(viewer).brief()
    with pytest.raises(Forbidden):
        env.api(viewer).journal_append("x", env.op())
    with pytest.raises(Forbidden):
        env.api(WORKER).brief()
    with pytest.raises(Forbidden):
        env.api(BOB).user_create("eve", [Role.VIEWER], env.op())
    with pytest.raises(Forbidden):
        env.api(BOB).pause(env.op())
    assert {u.id for u in env.api(viewer).user_list()} == {"alice", "bob", "carol", "vic"}


# ------------------------------------------------------------------------------- if_version rows


def test_policy_put_if_version(env: Env) -> None:
    api = env.api(ALICE_AGENT)
    first = api.policy_put("p", PolicyHook.PLACEMENT, "True", env.op(), fix="none").result
    assert first.version == 1 and first.updated_by == ALICE_AGENT
    with pytest.raises(Conflict) as err:
        api.policy_put("p", PolicyHook.PLACEMENT, "False", env.op())
    assert err.value.details["current"] == 1
    with pytest.raises(Conflict):
        api.policy_put("p", PolicyHook.PLACEMENT, "False", env.op(), if_version=7)
    second = api.policy_put("p", PolicyHook.PLACEMENT, "False", env.op(), if_version=1).result
    assert second.version == 2 and second.hash != first.hash
    set_event = env.plane.events.read(0, ["policy.set"])[-1]
    assert set_event.data["previous_hash"] == first.hash
    with pytest.raises(InvalidRequest, match="parse"):
        api.policy_put("broken", PolicyHook.PLACEMENT, "1 +", env.op())
    with pytest.raises(NotFound):
        api.policy_put("cites", PolicyHook.PLACEMENT, "True", env.op(), decisions=["D-9"])


def test_account_put_owner_human_and_if_version(env: Env) -> None:
    ref = CredentialRef(source=CredentialSource.FILE, locator="~/.codex/auth.json", inject_file="auth.json")
    account = Account(name="my-codex", owner="alice", provider=ProviderKind.CODEX, credential=ref)
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).account_put(account, env.op())
    assert err.value.rule == "core.principal.human_only"
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB).account_put(account, env.op())
    assert err.value.rule == "core.account.owner"
    stored = env.api(ALICE).account_put(account, env.op()).result
    assert stored.version == 1 and stored.registered_by == ALICE
    with pytest.raises(Conflict):
        env.api(ALICE).account_put(account.model_copy(update={"max_concurrency": 2}), env.op())
    updated = env.api(ALICE).account_put(
        account.model_copy(update={"max_concurrency": 2}), env.op(), if_version=1
    )
    assert updated.result.version == 2 and updated.result.max_concurrency == 2
    event = env.plane.events.read(0, ["account.set"])[-1]
    assert event.data["account"]["credential"]["locator"] == "~/.codex/auth.json"


# --------------------------------------------------------------------------------- verdicts


def _committed(env: Env, k: int = 1, **spec_kw):
    env.task("t1")
    host = env.host()
    confirm = spec_kw.get("policies", {}).get("confirm")  # binding one is a human's to apply
    (env.apply_as_human if confirm else env.apply)(spec(k=k, **spec_kw))
    return [env.commit(env.lease(host), passed=True, reward=1.0) for _ in range(k)]


def test_verdict_propose_and_ratify(env: Env) -> None:
    (trial,) = _committed(env)
    assert trial.verdict is Verdict.PENDING
    proposal = (
        env.api(BOB_AGENT)
        .verdict_propose(
            trial.id, Verdict.GENUINE_PASS, env.op(), reason="looked fine", evidence=["output/log.txt"]
        )
        .result
    )
    assert not proposal.ratified and proposal.reward == 1.0
    assert env.plane.repo.require_trial(trial.id).proposal == proposal
    with pytest.raises(Forbidden):  # auditors propose, never ratify
        env.api(BOB_AGENT.model_copy(update={"agent_session": None})).verdict_ratify(
            trial.id, Verdict.GENUINE_PASS, env.op()
        )
    with pytest.raises(PolicyDenied) as err:  # an agent session hears the real reason first
        env.api(BOB_AGENT).verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op())
    assert err.value.rule == "core.principal.human_only"
    with pytest.raises(PolicyDenied) as err:  # an owner's agent session is not a human
        env.api(ALICE_AGENT.model_copy(update={"role": Role.OWNER})).verdict_ratify(
            trial.id, Verdict.GENUINE_PASS, env.op()
        )
    assert err.value.rule == "core.principal.human_only"
    ratified = env.api(ALICE).verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op()).result
    assert ratified.ratified_by == ALICE
    after = env.plane.repo.require_trial(trial.id)
    assert after.verdict is Verdict.GENUINE_PASS and after.reward == 1.0 and after.proposal is None
    assert env.catalog.verdicts[-1] == ratified
    # Overturning a genuine verdict needs a ratified decision (built-in invariant of the machine).
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB_AGENT).verdict_propose(trial.id, Verdict.VOID, env.op(), reason="exploit")
    assert err.value.rule == "core.verdict.decision"
    env.api(BOB_AGENT).decision_propose("Trial used an exploit", env.op(), links=[f"trial:{trial.id}"])
    env.api(CAROL).decision_ratify("D-1", env.op())
    void = env.api(BOB_AGENT).verdict_propose(
        trial.id, Verdict.VOID, env.op(), reason="exploit", decision="D-1"
    )
    env.api(ALICE).verdict_ratify(trial.id, Verdict.VOID, env.op())
    final = env.plane.repo.require_trial(trial.id)
    assert void.result.reward is None and final.verdict is Verdict.VOID and final.reward is None


def test_stop_when_decided_cancels_the_rest(env: Env) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.policy("mostly_fail", "qualify", "arm('model-a').genuine_fail >= 2")
    env.task("t1")
    host = env.host()
    env.apply_as_human(
        spec(
            k=4, stop_when="decided", policies={"confirm": ["confirm_completed"], "qualify": ["mostly_fail"]}
        )
    )
    env.commit(env.lease(host), passed=False, reward=0.0)
    assert env.events(["campaign.decided"]) == []
    env.commit(env.lease(host), passed=False, reward=0.0)
    decided = env.plane.events.read(0, ["campaign.decided"])
    assert (
        len(decided) == 1 and decided[0].data["qualified"] is True and len(decided[0].data["cancelled"]) == 2
    )
    states = sorted(t.state.value for t in env.plane.repo.trials(campaign="camp"))
    assert states == ["cancelled", "cancelled", "committed", "committed"]
    status = env.api(ALICE_AGENT).campaign_get("camp")
    assert status.qualified == {"t1": True}
    assert (
        env.apply(
            spec(
                k=4,
                stop_when="decided",
                policies={"confirm": ["confirm_completed"], "qualify": ["mostly_fail"]},
            )
        ).result.create
        == []
    )


# ------------------------------------------------------------------------------- workspaces


def test_workspace_commit_marks_dependent_evidence_stale(env: Env) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    trials = _committed(env, k=1, kinds=["agent", "oracle"], policies={"confirm": ["confirm_completed"]})
    trials.append(env.commit(env.lease(env.plane.repo.hosts()[0].id), passed=True, reward=1.0))
    assert {t.verdict for t in trials} == {Verdict.GENUINE_PASS}
    builder = env.api(ALICE)
    ws = builder.workspace_open("t1", env.op()).result
    with pytest.raises(Conflict):  # a second editor of the same task waits
        env.api(BOB.model_copy(update={"role": Role.OWNER})).workspace_open("t1", env.op())
    assert builder.workspace_open("t1", env.op()).result.id == ws.id
    (env.plane.config.workspaces_dir / ws.id / "solution" / "solve.sh").write_text("echo better\n")
    commit = builder.workspace_commit(ws.id, "better solution", ws.base_commit, env.op()).result
    oracle = next(t for t in trials if t.spec.kind.value == "oracle")
    assert commit.changed == ["solution"] and commit.invalidated == [oracle.id]
    assert env.plane.repo.require_trial(oracle.id).verdict is Verdict.STALE
    detail = env.api(BOB).task_get("t1")
    assert oracle.id in detail.stale and detail.is_head
    assert {e.trial: e.current for e in detail.evidence}[oracle.id] is False
    with pytest.raises(Conflict):  # if_base must be the head commit
        builder.workspace_commit(ws.id, "again", ws.base_commit, env.op())
    builder.workspace_close(ws.id, env.op())
    with pytest.raises(Conflict, match="closed"):
        builder.workspace_commit(ws.id, "late", commit.commit, env.op())


def test_task_import_records_a_version(env: Env, tmp_path) -> None:
    src = tmp_path / "task"
    (src / "tests").mkdir(parents=True)
    (src / "instruction.md").write_text("Do it\n")
    (src / "tests" / "t.sh").write_text("true\n")
    version = env.api(ALICE).task_import("imported", str(src), env.op(), labels={"suite": "toy"}).result
    assert version.task == "imported" and version.author == ALICE
    event = env.plane.events.read(0, ["task.version_created"])[-1]
    assert event.data["version"] == version.id and event.data["previous"] is None
    with pytest.raises(InvalidRequest):
        env.api(ALICE).task_import("missing", str(tmp_path / "nope"), env.op())
    with pytest.raises(PolicyDenied):  # human-only, whatever the agent session's role
        env.api(ALICE_AGENT).task_import("imported", str(src), env.op())


# ------------------------------------------------------------------------------------- brief


def test_brief_progress_attention_and_budget(env: Env) -> None:
    env.task("t1")
    env.host()
    env.apply(spec(k=3))
    env.api(BOB).decision_propose("Consider Y", env.op())
    for n in range(30):
        env.api(BOB_AGENT).work_create("audit.trial", f"Audit {n} " + "x" * 200, env.op())
        env.api(BOB_AGENT).work_claim(env.op())
    brief = env.api(ALICE_AGENT).brief(budget_tokens=100000)
    assert brief.progress["camp"].states["queued"] == 3 and brief.progress["camp"].verdicts["PENDING"] == 3
    assert {a.kind for a in brief.attention} >= {"decision"}
    assert [lease.resource for lease in brief.my_leases] == ["campaign:camp"]
    assert len(brief.others_work) == 30 and brief.cursor == env.plane.events.head_seq()
    small = env.api(ALICE_AGENT).brief(budget_tokens=1000)
    assert small.truncated and len(small.others_work) < 30
    assert len(small.model_dump_json()) // 4 <= 1000
    scoped = env.api(ALICE_AGENT).brief(scope="campaign:camp")
    assert list(scoped.progress) == ["camp"]
    with pytest.raises(NotFound):
        env.api(ALICE_AGENT).brief(scope="campaign:nope")


def test_trial_listing_and_rollouts(env: Env) -> None:
    (trial,) = _committed(env)
    api = env.api(BOB)
    assert [t.id for t in api.trial_list(campaign="camp", state="committed")] == [trial.id]
    assert api.trial_list(verdict=Verdict.GENUINE_PASS) == []
    assert [e.path for e in api.rollout_list(trial.id, prefix="output/")] == ["output/log.txt"]
    chunk = api.rollout_read(trial.id, "output/log.txt", offset=1, limit=2)
    assert chunk.untrusted and chunk.data == "el" and chunk.size == 5 and not chunk.eof
    assert api.rollout_read(trial.id, "output/log.txt", offset=3).eof
    with pytest.raises(NotFound):
        api.rollout_read(trial.id, "nope")
    assert api.results_query("SELECT 1", max_rows=10**6).rows == [[len(env.catalog.ingested)]]
    assert env.catalog.queries[-1][1] == 2000  # capped
    with pytest.raises(InvalidRequest):
        api.trial_list(state="sleeping")
    assert api.trial_get(trial.id).state is TrialState.COMMITTED


def test_task_import_is_human_only(env: Env, tmp_path) -> None:
    builder_agent = ALICE_AGENT.model_copy(update={"role": Role.BUILDER})
    with pytest.raises(PolicyDenied) as err:
        env.api(builder_agent).task_import("x", str(tmp_path), env.op())
    assert err.value.rule == "core.principal.human_only"


def test_policy_files_are_recorded_at_start(env: Env) -> None:
    from control_fakes import make_env

    policies = env.plane.config.policies_dir
    (policies / "from_file.cel").write_text("// hook: placement\n// fix: use another host\nTrue\n")
    env.plane.close()
    second = make_env(env.plane.config, env.clock)
    try:
        policy, origin = second.plane.repo.policy("from_file")
        assert origin == "file" and policy.fix == "use another host" and policy.version == 1
        assert second.plane.sync_policy_files() == []  # unchanged
        (policies / "from_file.cel").write_text("// hook: placement\nFalse\n")
        assert second.plane.sync_policy_files() == ["from_file"]
        assert second.plane.repo.policy("from_file")[0].version == 2
        second.api(ALICE).policy_put("from_file", PolicyHook.PLACEMENT, "1 == 1", second.op(), if_version=2)
        (policies / "from_file.cel").write_text("// hook: placement\n2 == 2\n")
        assert second.plane.sync_policy_files() == []  # changed through the API since: kept
        assert second.plane.repo.policy("from_file")[0].source == "1 == 1"

        # one broken file keeps neither the good ones nor the control plane down; brief names it
        (policies / "broken.cel").write_text("// hook: confirm\noutcome.status == \n")
        (policies / "good.cel").write_text("// hook: confirm\n// fix: ratify by hand\nTrue\n")
        assert second.plane.sync_policy_files() == ["good"]
        assert list(second.plane.policy_file_errors) == ["broken.cel"]
        attention = second.api(ALICE).brief(budget_tokens=4000).attention
        (item,) = [a for a in attention if a.subject == "policies/broken.cel"]
        assert item.kind == "error" and "policy sync" in item.summary
        (ignored,) = [a for a in attention if a.subject == "policies/from_file.cel"]  # not applied
        assert ignored.summary.startswith("not applied: policy 'from_file' was last set through the API")
        (policies / "broken.cel").unlink()
        assert second.plane.sync_policy_files() == []
        assert second.plane.policy_file_errors == {}
    finally:
        second.plane.close()


def test_policy_sync_is_for_human_owners(env: Env) -> None:
    policies = env.plane.config.policies_dir
    (policies / "late.cel").write_text("// hook: placement\nTrue\n")
    (policies / "bad.cel").write_text("no header\n")
    with pytest.raises(PolicyDenied):
        env.api(ALICE_AGENT.model_copy(update={"role": Role.OWNER})).policy_sync()
    with pytest.raises(Forbidden):
        env.api(BOB).policy_sync()
    result = env.api(ALICE).policy_sync()
    assert result.recorded == ["late"] and list(result.errors) == ["bad.cel"]
    policy, origin = env.plane.repo.policy("late")
    assert origin == "file" and policy.updated_by.user == "alice"


def test_policy_put_and_policy_files_store_the_same_source(env: Env) -> None:
    text = "// hook: placement\n// description: Example\n// description: on two lines.\nTrue\n"
    (env.plane.config.policies_dir / "same_file.cel").write_text(text)
    env.plane.sync_policy_files()
    by_file = env.plane.repo.policy("same_file")[0]
    by_api = env.api(ALICE).policy_put("same_api", PolicyHook.PLACEMENT, text, env.op()).result
    assert by_api.source == by_file.source == "True" and by_api.hash == by_file.hash
    with pytest.raises(InvalidRequest):
        env.api(ALICE).policy_put("empty", PolicyHook.PLACEMENT, "// only a comment\n", env.op())


def test_token_create_replay_is_stale_once_the_token_is_revoked(env: Env) -> None:
    owner_token = env.plane.repo.tokens("alice")[0]
    alice = env.api(ALICE.model_copy(update={"token_id": owner_token.id}))
    op_id = "token.create:planner"
    first = alice.token_create(Role.CONTROLLER, op_id, agent="planner").result
    replay = alice.token_create(Role.CONTROLLER, op_id, agent="planner")
    assert replay.replayed and replay.result.token is None and replay.result.info.id == first.info.id
    alice.token_revoke(first.info.id, "token.revoke:planner")
    with pytest.raises(OpIdReused) as err:  # never replays a token that no longer works
        alice.token_create(Role.CONTROLLER, op_id, agent="planner")
    assert err.value.details["stale"] == "the token it issued was revoked"
    fresh = alice.token_create(Role.CONTROLLER, "token.create:planner:2", agent="planner").result
    assert fresh.token is not None and fresh.info.id != first.info.id


def test_a_bad_user_is_refused_without_a_pydantic_dump(env: Env) -> None:
    import json

    with pytest.raises(InvalidRequest) as err:
        env.api(ALICE).user_create("sys", [Role.SYSTEM], env.op())
    text = json.dumps(err.value.to_dict())
    assert err.value.details["errors"][0]["loc"] == "roles"
    assert "pydantic.dev" not in text and "input_value" not in text


# ----------------------------------------------------------------------------- applying stored plans

CAROL_AGENT = Principal(
    user="carol", role=Role.OWNER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0G", harness="gemini-cli"
)


def _agents_need_owner(env: Env):  # type: ignore[no-untyped-def]
    env.task("t1")
    env.policy("agents_need_owner", "approval", '"owner" if principal.is_agent else "controller"')
    return spec(k=1, policies={"approval": ["agents_need_owner"]})


def test_an_agent_cannot_apply_a_human_plan_its_own_dry_run_would_make_owner_class(env: Env) -> None:
    s = _agents_need_owner(env)
    own = env.api(ALICE_AGENT).campaign_apply(s, env.op("campaign.plan"), dry_run=True).result
    assert own.approval.value == "owner"
    human = env.api(ALICE).campaign_apply(s, env.op("campaign.plan"), dry_run=True).result
    assert human.approval.value == "controller"
    env.control()
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=human.id)
    assert err.value.rule == "core.plan.approval" and err.value.details["policies"] == ["agents_need_owner"]
    assert env.plane.repo.trials(campaign="camp") == []
    # the human who made it applies it as its class says
    lease = env.plane.leases.current("campaign:camp")
    env.api(ALICE_AGENT).controller_release("camp", lease.id, env.op("controller.release"))
    env.control("camp", ALICE)
    env.api(ALICE).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=human.id)
    assert len(env.plane.repo.trials(campaign="camp")) == 1


def test_another_users_plan_cannot_be_applied(env: Env) -> None:
    env.task("t1")
    s = spec("pp-bob", k=1)
    plan = env.api(BOB).campaign_apply(s, env.op("campaign.plan"), dry_run=True).result
    env.control("pp-bob", CAROL_AGENT)
    with pytest.raises(PolicyDenied) as err:
        env.api(CAROL_AGENT).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=plan.id)
    assert err.value.rule == "core.plan.owner" and err.value.details["created_by"] == "bob"
    assert env.plane.repo.campaign("pp-bob") is None  # carol took neither the plan nor the name
    # reading it stays open (plan ids are not secrets), and bob applies his own plan
    assert (
        env.api(CAROL_AGENT).campaign_apply(None, env.op(), dry_run=True, plan_id=plan.id).result.id
        == plan.id
    )
    env.api(CAROL_AGENT).controller_release(
        "pp-bob", env.plane.leases.current("campaign:pp-bob").id, env.op("controller.release")
    )
    env.control("pp-bob", BOB)
    env.api(BOB).campaign_apply(None, env.op("campaign.apply"), dry_run=False, plan_id=plan.id)
    record = env.plane.repo.campaign("pp-bob")
    assert record is not None and record.created_by.user == "bob"


def test_an_owner_approved_plan_is_applied_by_its_users_agent(env: Env) -> None:
    s = _agents_need_owner(env)
    human = env.api(ALICE).campaign_apply(s, env.op("campaign.plan"), dry_run=True).result
    env.api(CAROL).plan_approve(human.id, env.op("plan.approve"))
    env.control()
    applied = env.api(ALICE_AGENT).campaign_apply(
        None, env.op("campaign.apply"), dry_run=False, plan_id=human.id
    )
    assert applied.result.applied and len(env.plane.repo.trials(campaign="camp")) == 1
