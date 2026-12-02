"""Worker side: trial leases, heartbeats, stale epochs, requeue, commit, quarantine, accounts, placement."""

from __future__ import annotations

from datetime import timedelta

import pytest
from control_fakes import ALICE, ALICE_AGENT, BOB, CAROL, WORKER, Env, host_facts, make_env, spec

from nacra.core.bundle import ScrubFinding, ScrubReport, UploadKind, UploadObject
from nacra.core.errors import Conflict, Forbidden, InvalidRequest, LeaseLost, OpIdReused, PolicyDenied
from nacra.core.events import EventKind
from nacra.core.ids import digest_bytes
from nacra.core.models import (
    Account,
    Classification,
    ClassKind,
    CredentialRef,
    CredentialSource,
    DiskKind,
    HostState,
    LeaseKind,
    Outcome,
    OutcomeStatus,
    Principal,
    ProviderKind,
    Role,
    TrialPhase,
    TrialState,
    Verdict,
)

INFRA_RETRY = Classification(kind=ClassKind.INFRA, reason="image-pull", retryable=True)
BOB_WORKER = Principal(user="bob", role=Role.WORKER)
ALICE_OTHER_WORKER = WORKER.model_copy(update={"token_id": "tok_01JD3Z7K2M8Q4W5X6Y7Z8A9B1A"})


def _setup(env: Env, k: int = 1, **spec_kw) -> str:
    env.task("t1")
    host = env.host()
    confirm = spec_kw.get("policies", {}).get("confirm")  # binding one is a human's to apply
    (env.apply_as_human if confirm else env.apply)(spec(k=k, **spec_kw))
    return host


def test_lease_heartbeat_and_phase_events(env: Env) -> None:
    host = _setup(env)
    assignment = env.lease(host)
    assert assignment is not None
    trial = assignment.trial
    assert trial.state is TrialState.LEASED and trial.host == host and trial.lease_epoch == 1
    assert assignment.heartbeat_s == 15 and assignment.lease.ttl_s == 75
    assert assignment.task_archive == f"/v1/tasks/t1/archive?version={trial.spec.task_version}"
    assert env.lease(host) is None  # one slot only
    api = env.api(WORKER)
    env.clock.advance(10)
    lease = api.heartbeat(trial.id, assignment.lease.id, 1, phase=TrialPhase.RUNNING)
    assert lease.expires_at == env.clock.now() + timedelta(seconds=75)
    api.heartbeat(trial.id, assignment.lease.id, 1, phase=TrialPhase.RUNNING)  # no new event
    api.heartbeat(trial.id, assignment.lease.id, 1, phase=TrialPhase.UPLOADING)
    assert env.events(["trial.phase"]) == [EventKind.TRIAL_PHASE] * 2
    assert env.plane.repo.require_trial(trial.id).state is TrialState.UPLOADING
    with pytest.raises(LeaseLost):
        api.heartbeat(trial.id, assignment.lease.id, 2)
    assert api.task_archive("t1", trial.spec.task_version).startswith(b"environment/")


def test_expired_lease_requeues_and_fences_the_old_holder(env: Env) -> None:
    host = _setup(env)
    first = env.lease(host)
    env.clock.advance(76)
    second = env.lease(host)
    assert second is not None and second.trial.id == first.trial.id
    assert second.trial.attempt == 2 and second.lease.epoch == 2
    assert [h.reason for h in second.trial.history] == ["lease_lost"]
    requeued = env.plane.events.read(0, ["trial.requeued"])[0]
    assert requeued.principal.role is Role.SYSTEM and requeued.data["attempt"] == 2
    with pytest.raises(LeaseLost) as err:
        env.api(WORKER).heartbeat(first.trial.id, first.lease.id, first.lease.epoch)
    assert err.value.details["current_epoch"] == 2
    with pytest.raises(LeaseLost):
        env.commit(first)  # a host that woke up from sleep cannot report twice


def test_commit_with_confirm_policy_ratifies_and_rewards_only_genuine(env: Env) -> None:
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    host = _setup(env, k=2, policies={"confirm": ["confirm_completed"]})
    passed = env.commit(env.lease(host), passed=True, reward=1.0)
    assert passed.state is TrialState.COMMITTED
    assert passed.verdict is Verdict.GENUINE_PASS and passed.reward == 1.0 and passed.proposal is None
    void = env.commit(
        env.lease(host),
        reward=0.0,
        classification=Classification(kind=ClassKind.VOID, reason="verifier-crash"),
    )
    assert void.verdict is Verdict.VOID and void.reward is None  # absent, never 0
    assert env.blobs.exists(passed.bundle.key)
    committed_rows = [t.id for t in env.catalog.ingested if t.state is TrialState.COMMITTED]
    assert committed_rows == [passed.id, void.id]
    assert {t.state for t in env.catalog.ingested[:2]} == {TrialState.QUEUED}  # ingested at apply
    assert len(env.catalog.verdicts) == 2
    committed = env.plane.events.read(0, ["trial.committed"])
    assert committed[0].data["record"]["confirm_policy"] == "confirm_completed"


def test_commit_without_confirm_policy_leaves_a_proposal(env: Env) -> None:
    host = _setup(env)
    trial = env.commit(env.lease(host))
    assert trial.verdict is Verdict.PENDING and trial.reward is None
    assert trial.proposal is not None and trial.proposal.verdict is Verdict.GENUINE_PASS


def test_commit_verifies_digests_and_replays(env: Env) -> None:
    host = _setup(env)
    assignment = env.lease(host)
    ref = env.upload(assignment)
    env.blobs.objects[ref.key] = b"corrupted"
    api = env.api(WORKER)
    kwargs = dict(
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
        classification=Classification(kind=ClassKind.OK),
        bundle=ref,
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
    )
    with pytest.raises(Conflict, match="digest"):
        api.commit_trial(assignment.trial.id, assignment.lease.id, 1, op_id="trial.commit:x", **kwargs)
    with pytest.raises(InvalidRequest):
        env.api(WORKER).commit_trial(
            assignment.trial.id,
            assignment.lease.id,
            1,
            op_id="trial.commit:y",
            **{
                **kwargs,
                "scrub": ScrubReport(clean=False, findings=[ScrubFinding(path="a", rule="regex:x")]),
            },
        )
    ref = env.upload(assignment)
    kwargs["bundle"] = ref
    done = api.commit_trial(assignment.trial.id, assignment.lease.id, 1, op_id="trial.commit:x", **kwargs)
    assert done.result.state is TrialState.COMMITTED
    retry = api.commit_trial(assignment.trial.id, assignment.lease.id, 1, op_id="trial.commit:x", **kwargs)
    assert retry.replayed and retry.result == done.result  # a lost response is safe to retry


def test_an_outcome_over_the_size_limit_is_refused(env: Env) -> None:
    host = _setup(env)
    assignment = env.lease(host)
    ref = env.upload(assignment)
    huge = Outcome(status=OutcomeStatus.COMPLETED, reward=1.0, blob="x" * (65 * 1024))
    with pytest.raises(InvalidRequest, match="outcome_max_bytes") as err:
        env.api(WORKER).commit_trial(
            assignment.trial.id,
            assignment.lease.id,
            1,
            outcome=huge,
            classification=Classification(kind=ClassKind.OK),
            bundle=ref,
            scrub=ScrubReport(clean=True),
            facts_digest=host_facts().digest(),
            op_id="trial.commit:huge",
        )
    assert err.value.details["field"] == "outcome"
    assert env.plane.repo.require_trial(assignment.trial.id).state is TrialState.LEASED


def test_infra_retry_keeps_the_attempt_bundle_then_gives_up(env: Env) -> None:
    host = _setup(env, max_attempts=2)
    first = env.lease(host)
    requeued = env.commit(first, classification=INFRA_RETRY)
    assert requeued.state is TrialState.QUEUED and requeued.attempt == 2
    assert requeued.history[0].reason == "infra:image-pull" and requeued.history[0].bundle.attempt == 1
    second = env.lease(host)
    assert second.trial.attempt == 2
    final = env.commit(second, classification=INFRA_RETRY)
    # out of attempts it gives up like a lost lease: failed (retryable with trial_retry), never committed
    assert final.state is TrialState.FAILED and final.attempt == 2 and final.bundle is None
    assert final.proposal.verdict is Verdict.INFRA and final.proposal.reward is None
    assert [h.reason for h in final.history] == ["infra:image-pull", "infra:image-pull"]
    assert final.history[-1].bundle.key.endswith("/a2/bundle.tar.zst")


def test_quarantine_and_release(env: Env) -> None:
    host = _setup(env, k=3)
    api = env.api(WORKER)
    a = env.lease(host)
    finding = ScrubFinding(path="output/log.txt", rule="canary:account:x:env:KEY:raw", offset=10)
    q = api.quarantine_trial(
        a.trial.id, a.lease.id, 1, ScrubReport(clean=False, findings=[finding]), env.op()
    )
    assert q.result.state is TrialState.QUARANTINED
    event = env.plane.events.read(0, ["trial.quarantined"])[0]
    assert event.data["rules"] == [finding.rule] and event.data["findings"] == 1
    b = env.lease(host)
    released = api.release_trial(b.trial.id, b.lease.id, 1, INFRA_RETRY, env.op()).result
    assert released.state is TrialState.QUEUED and released.history[0].reason == "released:image-pull"
    c = env.lease(host)
    failed = api.release_trial(
        c.trial.id,
        c.lease.id,
        c.lease.epoch,
        Classification(kind=ClassKind.VOID, reason="bad-task"),
        env.op(),
    ).result
    assert failed.state is TrialState.FAILED
    with pytest.raises(LeaseLost):
        api.heartbeat(c.trial.id, c.lease.id, c.lease.epoch)


def test_store_unavailable_releases_show_up_in_the_brief(env: Env) -> None:
    host = _setup(env)
    assert not [i for i in env.api(ALICE).brief().attention if i.subject == "store"]
    a = env.lease(host)
    store_down = Classification(kind=ClassKind.INFRA, reason="store-unavailable", retryable=True)
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, store_down, env.op())
    items = [i for i in env.api(ALICE).brief().attention if i.subject == "store"]
    assert len(items) == 1 and items[0].kind == "error" and "store-unavailable" in items[0].summary


def test_cancel_running_trial_fences_the_worker(env: Env) -> None:
    host = _setup(env)
    a = env.lease(host)
    cancelled = env.api(ALICE_AGENT).trial_cancel([a.trial.id], "not needed", env.op()).result
    assert cancelled == [a.trial.id]
    with pytest.raises(LeaseLost):
        env.api(WORKER).heartbeat(a.trial.id, a.lease.id, 1)
    assert env.api(ALICE_AGENT).trial_cancel([a.trial.id], "again", env.op()).result == []


def test_placement_policy_and_explain(env: Env) -> None:
    env.policy(
        "timing_needs_ssd",
        "placement",
        "task.labels.get('timing') != 'sensitive' or host.facts.work_disk.kind == 'ssd'",
        fix="run timing-sensitive tasks on an SSD host",
    )
    env.tasks.commit_files("t1", {"instruction.md": "x", "tests/t.sh": "y"}, labels={"timing": "sensitive"})
    hdd = env.host("hdd-host", disk=DiskKind.HDD)
    env.apply(spec(policies={"placement": ["timing_needs_ssd"]}))
    assert env.lease(hdd) is None
    trial = env.plane.repo.trials(campaign="camp")[0]
    explanation = env.api(ALICE_AGENT).explain_placement(trial=trial.id)
    (placement,) = explanation.hosts
    assert not placement.eligible and placement.violated == ["timing_needs_ssd"]
    assert "SSD" in placement.reasons[0] and explanation.would_choose is None
    ssd = env.host("ssd-host", disk=DiskKind.SSD)
    explanation = env.api(ALICE_AGENT).explain_placement(trial=trial.id)
    assert explanation.would_choose == ssd and len(explanation.policy_hashes) == 1
    assert env.lease(ssd).trial.id == trial.id


def test_draining_host_and_pause_stop_new_leases(env: Env) -> None:
    host = _setup(env, k=2)
    env.api(ALICE).host_drain(host, env.op())
    assert env.plane.repo.require_host(host).state is HostState.DRAINING
    assert env.lease(host) is None
    other = env.host("host-b")
    env.api(ALICE).pause(env.op(), reason="maintenance")
    assert env.lease(other) is None
    assert env.api(ALICE_AGENT).brief().paused
    with pytest.raises(Exception, match="paused"):
        env.apply(spec(k=3))
    env.api(ALICE).resume(env.op())
    assert env.lease(other) is not None


def test_a_lease_poll_retried_with_its_op_id_gets_its_lease_back(env: Env) -> None:
    """r6-soak-2: a lease poll the worker gave up on (a read timeout during a stall) may have been
    granted a trial; its retry sends the same op_id and gets that lease back, credentials and all,
    while the worker has not renewed it. Once renewed (the worker has it), or for another host,
    the op_id hands nothing back."""
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    env.api(ALICE).account_put(
        Account(name="mine", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    env.task("t1")
    host = env.host(slots=2)
    other = env.host("host-b")
    env.apply(spec(k=2, accounts=["mine"], budget={"max_concurrent": 1}))
    worker = env.api(WORKER)
    first = worker.lease_trial(host, timeout_s=0, op_id="trial.lease:p1")  # its answer is lost
    assert first is not None
    stored = env.plane.db.query_one("SELECT response FROM ops WHERE op_id = 'trial.lease:p1'")
    assert stored is not None and "MY_PROVIDER_KEY" not in stored["response"]  # no credential kept
    again = worker.lease_trial(host, free_slots=2, timeout_s=0, op_id="trial.lease:p1")
    assert again is not None and again.lease == first.lease and again.trial.id == first.trial.id
    assert again.credentials == first.credentials and again.canary_names == first.canary_names
    assert worker.lease_trial(host, timeout_s=0, op_id="trial.lease:p2") is None  # nothing else free
    assert env.events(["trial.leased"]) == ["trial.leased"]  # one grant
    with pytest.raises(OpIdReused):
        worker.lease_trial(other, timeout_s=0, op_id="trial.lease:p1")
    env.clock.advance(1)
    worker.heartbeat(first.trial.id, first.lease.id, first.lease.epoch)  # the worker has it now
    assert worker.lease_trial(host, timeout_s=0, op_id="trial.lease:p1") is None
    env.commit(first)
    second = worker.lease_trial(host, timeout_s=0, op_id="trial.lease:p1")  # leases anew under it
    assert second is not None and second.trial.id != first.trial.id
    again = worker.lease_trial(host, timeout_s=0, op_id="trial.lease:p1")
    assert again is not None and again.lease == second.lease


def test_account_slots_and_cooldown(env: Env) -> None:
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    env.api(ALICE).account_put(
        Account(name="mine", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    env.task("t1")
    host = env.host(slots=3)
    env.apply(spec(k=3, accounts=["mine"]))
    first = env.lease(host)
    (credential,) = first.credentials
    assert credential.account == "mine" and credential.owner == "alice"
    assert credential.credential.locator == "MY_PROVIDER_KEY"
    assert first.canary_names == ["account:mine:env:PROVIDER_KEY"]
    assert env.lease(host) is None  # max_concurrency 1 for the account
    env.commit(first)
    assert env.plane.leases.active([LeaseKind.ACCOUNT]) == []  # the slot is free again at once
    first = env.lease(host)
    assert first is not None and first.credentials[0].lease.epoch == 2
    until = env.clock.now() + timedelta(hours=1)
    quota = Classification(kind=ClassKind.INFRA, reason="quota", retryable=True, account_cooldown_until=until)
    env.commit(first, classification=quota)
    assert env.plane.repo.account("mine").cooldown_until == until
    assert env.lease(host) is None  # cooling down
    assert any(a.kind == "cooldown" for a in env.api(ALICE_AGENT).brief().attention)
    env.clock.advance(3601)
    assert env.lease(host) is not None


def test_budget_max_concurrent(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=4)
    env.apply(spec(k=3, budget={"max_concurrent": 2}))
    assert env.lease(host) and env.lease(host)
    assert env.lease(host) is None


def test_worker_role_and_host_ownership(env: Env) -> None:
    host = _setup(env)
    with pytest.raises(Forbidden):
        env.api(ALICE_AGENT).lease_trial(host, timeout_s=0)
    other_worker = Principal(user="bob", role=Role.WORKER)
    with pytest.raises(Conflict, match="another user"):
        env.api(other_worker).register_host(host_facts("host-a"), env.op())
    facts = host_facts("host-a", disk=DiskKind.HDD)
    updated = env.api(WORKER).report_facts(host, facts)
    assert updated.facts.work_disk.kind is DiskKind.HDD and updated.last_seen is not None
    env.api(WORKER).report_facts(host, facts)
    assert env.events(["host.facts"]) == [EventKind.HOST_FACTS]


def test_restart_grants_lease_grace(env: Env) -> None:
    host = _setup(env)
    assignment = env.lease(host)
    env.plane.close()
    env.clock.advance(600)  # control plane down for ten minutes; the worker kept running
    restarted = make_env(env.plane.config, env.clock)
    try:
        started = restarted.plane.started_event
        assert started.data["restart"] is True and started.data["leases_extended"] >= 1
        lease = restarted.api(WORKER).heartbeat(assignment.trial.id, assignment.lease.id, 1)
        assert lease.epoch == 1
        restarted.clock.advance(76)
        assert restarted.lease(host) is not None  # now it really expired and was requeued
        assert restarted.plane.repo.require_trial(assignment.trial.id).attempt == 2
    finally:
        restarted.plane.close()


def test_lease_trial_long_poll_wakes_on_new_work(env: Env) -> None:
    import threading
    import time

    env.task("t1")
    host = env.host()
    env.control()
    result = {}

    def poll() -> None:
        result["assignment"] = env.api(WORKER).lease_trial(host, timeout_s=5)

    thread = threading.Thread(target=poll)
    thread.start()
    time.sleep(0.1)
    env.api(ALICE_AGENT).campaign_apply(spec(k=1), env.op(), dry_run=False)
    thread.join(timeout=5)
    assert result["assignment"] is not None


def test_workers_act_only_for_their_users_hosts(env: Env) -> None:
    host = _setup(env)
    bob_worker = Principal(user="bob", role=Role.WORKER)
    with pytest.raises(Forbidden):
        env.api(bob_worker).lease_trial(host, timeout_s=0)
    with pytest.raises(Forbidden):
        env.api(bob_worker).report_facts(host, host_facts("host-a"))


def test_heartbeat_messages_never_carry_credentials(env: Env) -> None:
    host = _setup(env)
    a = env.lease(host)
    env.api(WORKER).heartbeat(
        a.trial.id, a.lease.id, 1, phase=TrialPhase.RUNNING, message="key sk-test-FAKE1234"
    )
    (event,) = env.plane.events.read(0, ["trial.phase"])
    assert event.data["message"] == "[redacted]"


# ================================================================ only the lease holder writes


def test_only_the_lease_holder_writes_under_a_trial_lease(env: Env) -> None:
    host = _setup(env)
    a = env.lease(host)
    trial, lease = a.trial, a.lease
    data = b"forged bundle"
    objects = [UploadObject(kind=UploadKind.BUNDLE, digest=digest_bytes(data), size=len(data))]
    (target,) = env.api(WORKER).upload_targets(trial.id, lease.id, lease.epoch, objects)
    ref = env.upload(a)  # the holder's real upload, which an intruder tries to commit
    commit = dict(
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
        classification=Classification(kind=ClassKind.OK),
        bundle=ref,
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
    )
    finding = ScrubFinding(path="output/log.txt", rule="regex:x")
    # Another user's worker, and the same user's worker with another token, know the public fencing
    # pair (trial.leased events show it) but hold nothing.
    for intruder in (BOB_WORKER, ALICE_OTHER_WORKER):
        api = env.api(intruder)
        with pytest.raises(LeaseLost) as err:
            api.heartbeat(trial.id, lease.id, lease.epoch, phase=TrialPhase.RUNNING)
        assert "current_epoch" not in err.value.details or err.value.details["current_epoch"] is None
        with pytest.raises(LeaseLost):
            api.upload_targets(trial.id, lease.id, lease.epoch, objects)
        with pytest.raises(LeaseLost):
            api.put_upload(target, data)
        with pytest.raises(LeaseLost):  # what the HTTP route asks before it reads a body
            api.check_upload(target.url.rsplit("/", 1)[1])
        with pytest.raises(LeaseLost):
            api.commit_trial(trial.id, lease.id, lease.epoch, op_id=env.op(), **commit)
        with pytest.raises(LeaseLost):
            api.release_trial(trial.id, lease.id, lease.epoch, INFRA_RETRY, env.op())
        with pytest.raises(LeaseLost):
            api.quarantine_trial(
                trial.id, lease.id, lease.epoch, ScrubReport(clean=False, findings=[finding]), env.op()
            )
    after = env.plane.repo.require_trial(trial.id)
    assert after.state is TrialState.LEASED and after.version == trial.version and after.attempt == 1
    assert env.events(["trial.phase"]) == []
    done = env.api(WORKER).commit_trial(trial.id, lease.id, lease.epoch, op_id=env.op(), **commit).result
    assert done.state is TrialState.COMMITTED


def test_an_upload_stream_is_never_spooled_past_its_announced_size(env: Env) -> None:
    host = _setup(env)
    a = env.lease(host)
    data = b"0123456789"
    objects = [UploadObject(kind=UploadKind.BUNDLE, digest=digest_bytes(data), size=len(data))]
    (target,) = env.api(WORKER).upload_targets(a.trial.id, a.lease.id, a.lease.epoch, objects)
    checked = env.api(WORKER).check_upload(target.url.rsplit("/", 1)[1])
    assert checked.size == len(data) and checked.target.key == target.key

    class Endless:  # a non-seekable stream far longer than announced
        reads = 0

        def read(self, n: int = -1) -> bytes:
            Endless.reads += 1
            return b"\0" * (1 << 20)

        def seekable(self) -> bool:
            return False

    with pytest.raises(InvalidRequest) as err:
        env.api(WORKER).put_upload(target, Endless())  # type: ignore[arg-type]
    assert err.value.details["expected_size"] == len(data) and Endless.reads == 1
    env.api(WORKER).put_upload(target, data)
    assert env.blobs.objects[target.key] == data


def test_trial_lease_pair_is_shown_only_to_the_holders_user_and_owners(env: Env) -> None:
    host = _setup(env)
    a = env.lease(host)
    assert env.api(ALICE_AGENT).trial_get(a.trial.id).lease_id == a.lease.id  # alice's own worker
    assert env.api(CAROL).trial_get(a.trial.id).lease_epoch == a.lease.epoch  # an owner
    hidden = env.api(BOB).trial_get(a.trial.id)
    assert hidden.lease_id is None and hidden.lease_epoch is None and hidden.host == host
    assert [t.lease_id for t in env.api(BOB).trial_list(campaign="camp")] == [None]


def test_worker_route_events_record_the_host(env: Env) -> None:
    host = _setup(env, k=3)
    api = env.api(WORKER)
    a = env.lease(host)
    api.heartbeat(a.trial.id, a.lease.id, a.lease.epoch, phase=TrialPhase.RUNNING)
    env.commit(a)
    b = env.lease(host)
    api.release_trial(b.trial.id, b.lease.id, b.lease.epoch, INFRA_RETRY, env.op())
    c = env.lease(host)
    finding = ScrubFinding(path="output/log.txt", rule="regex:x")
    api.quarantine_trial(
        c.trial.id, c.lease.id, c.lease.epoch, ScrubReport(clean=False, findings=[finding]), env.op()
    )
    kinds = [
        "host.registered",
        "trial.leased",
        "trial.phase",
        "trial.committed",
        "trial.requeued",
        "trial.quarantined",
    ]
    events = env.plane.events.read(0, kinds, 1000)
    assert {e.kind for e in events} == set(kinds)
    for event in events:
        assert event.principal.host == host and event.principal.user == "alice", event.kind
    assert env.plane.repo.require_host(host).registered_by.host == host


# ================================================================ draining is the host owner's call


def test_only_the_hosts_user_or_a_human_owner_drains_and_resumes_it(env: Env) -> None:
    env.task("t1")
    env.apply(spec("bobs", k=2), principal=BOB)
    host = env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op()).result.id
    carol_agent = CAROL.model_copy(update={"agent_session": "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B1F"})
    for call in (env.api(carol_agent).host_drain, env.api(ALICE_AGENT).host_resume):
        with pytest.raises(PolicyDenied) as err:
            call(host, env.op())
        assert err.value.rule == "core.host.owner" and "bob" in err.value.fix
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    bob = env.api(BOB)
    assert bob.host_drain(host, env.op()).result.state is HostState.DRAINING
    assert env.lease(host, worker=BOB_WORKER) is None
    # a re-register keeps a drain, and a resume undoes it for good
    env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op())
    assert env.plane.repo.require_host(host).state is HostState.DRAINING
    assert bob.host_resume(host, env.op()).result.state is HostState.ACTIVE
    assert env.events(["host.resumed"]) == [EventKind.HOST_RESUMED]
    env.api(BOB_WORKER).register_host(host_facts("bob-host", disk=DiskKind.HDD), env.op())
    assert env.plane.repo.require_host(host).state is HostState.ACTIVE
    assert env.lease(host, worker=BOB_WORKER) is not None
    assert env.api(CAROL).host_drain(host, env.op()).result.state is HostState.DRAINING  # a human owner


# ================================================================ token caps


def _capped(env: Env, parent: Principal | None = None, **caps) -> Principal:
    if parent is None:
        bootstrap = next(t for t in env.plane.repo.tokens("alice") if t.role is Role.OWNER)
        parent = ALICE.model_copy(update={"token_id": bootstrap.id})
    issued = env.api(parent).token_create(Role.CONTROLLER, env.op(), **caps).result
    return env.plane.authenticate(issued.token)


def _commit_with_cost(env: Env, assignment, usd: float | None) -> None:  # type: ignore[no-untyped-def]
    ref = env.upload(assignment)
    metrics = {} if usd is None else {"cost_usd": usd}
    env.api(WORKER).commit_trial(
        assignment.trial.id,
        assignment.lease.id,
        assignment.lease.epoch,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0, metrics=metrics),
        classification=Classification(kind=ClassKind.OK),
        bundle=ref,
        scrub=ScrubReport(clean=True),
        facts_digest=host_facts().digest(),
        op_id=env.op(),
    )


def test_max_concurrent_trials_caps_the_token_and_its_sub_tokens(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=4)
    human = _capped(env, max_concurrent_trials=1)  # a human token of alice, capped at 1
    agent = _capped(env, parent=human, agent="planner", harness="claude-code")
    assert env.plane.repo.token(agent.token_id).max_concurrent_trials == 1
    env.apply(spec("by-agent", k=3), principal=agent)
    env.apply(spec("by-human", k=2), principal=human)
    first = env.lease(host)
    assert first is not None and env.lease(host) is None  # three free slots, but the cap is 1
    env.commit(first)
    second = env.lease(host)
    assert second is not None and env.lease(host) is None
    # an uncapped launcher is not held back by someone else's cap
    env.apply(spec("free", k=1))
    assert env.lease(host).trial.launched_by == ALICE_AGENT


def test_max_usd_per_day_counts_the_cost_adapters_report(env: Env) -> None:
    env.task("t1")
    host = env.host(slots=2)
    agent = _capped(env, max_usd_per_day=1.0)
    created = env.plane.events.read(0, ["token.created"])[-1]
    assert created.data["token"]["max_usd_per_day"] == 1.0
    env.apply(spec(k=5), principal=agent)
    _commit_with_cost(env, env.lease(host), 0.6)
    _commit_with_cost(env, env.lease(host), None)  # no cost reported: not counted (best-effort)
    _commit_with_cost(env, env.lease(host), 0.6)
    assert env.lease(host) is None  # 1.2 USD reported in the last 24 hours
    env.clock.advance(86401)
    assert env.lease(host) is not None


def test_a_campaign_budget_max_usd_holds_its_queued_trials_once_reported_costs_reach_it(env: Env) -> None:
    """A1: budget.max_usd was accepted and never enforced. The cost its trials' adapters report
    (outcome.metrics.cost_usd of every attempt that ended, a total, not a window) now holds the
    campaign's queued trials once it reaches the budget: no new lease, a held item in brief and
    core.budget.usd on every host in explain_placement. Another campaign runs on; raising the
    budget lets the held trials run. A run that reports no cost counts as nothing."""
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=5, budget={"max_usd": 1.0}))
    _commit_with_cost(env, env.lease(host), 0.6)
    _commit_with_cost(env, env.lease(host), None)  # no cost reported: not counted
    env.clock.advance(86401)  # a total, not the token caps' 24 hours
    _commit_with_cost(env, env.lease(host), 0.6)
    env.apply(spec("other", k=1))
    other = env.lease(host)
    assert other is not None and other.trial.spec.campaign == "other"  # not held by camp's budget
    assert env.lease(host) is None  # camp reported 1.2 USD: its two queued trials wait
    held = [a for a in env.api(ALICE).brief().attention if a.kind == "held" and a.subject == "camp"]
    assert (
        len(held) == 1
        and "2 queued trial(s) of camp are held by its budget (core.budget.usd)" in held[0].summary
    )
    assert "reported 1.2 USD" in held[0].summary and "budget.max_usd is 1" in held[0].summary
    queued = next(t for t in env.plane.repo.trials(campaign="camp") if t.state is TrialState.QUEUED)
    explained = env.api(ALICE).explain_placement(trial=queued.id)
    assert explained.would_choose is None
    assert all("core.budget.usd" in h.violated and not h.eligible for h in explained.hosts)
    env.apply(spec(k=5, budget={"max_usd": 5.0}))  # the budget is raised
    again = env.lease(host)
    assert again is not None and again.trial.spec.campaign == "camp"


def test_a_campaign_budget_max_usd_comes_with_a_best_effort_warning(env: Env) -> None:
    """A1 follow-up: like a token's max_usd_per_day, a campaign's budget.max_usd bounds only what
    adapters report for ended attempts, so its dry run and its apply say it is best-effort; a spec
    without it gets no such warning."""
    env.task("t1")
    env.control("camp")
    api = env.api(ALICE_AGENT)
    planned = api.campaign_apply(spec(k=1, budget={"max_usd": 2.0}), env.op("campaign.apply"))
    notes = [w for w in planned.result.warnings if w.startswith("budget.max_usd ")]
    assert len(notes) == 1 and "best-effort" in notes[0] and "outcome.metrics.cost_usd" in notes[0]
    applied = env.apply(spec(k=1, budget={"max_usd": 2.0}))
    assert any(w.startswith("budget.max_usd ") for w in applied.result.warnings)
    plain = api.campaign_apply(spec("plain", k=1), env.op("campaign.apply"))
    assert not any("budget.max_usd" in w for w in plain.result.warnings)


def test_a_usd_cap_on_a_new_token_comes_with_a_warning(env: Env) -> None:
    minted = env.api(ALICE).token_create(Role.VIEWER, env.op(), max_usd_per_day=5)
    assert any("best-effort" in w for w in minted.warnings)
    assert not env.api(ALICE).token_create(Role.VIEWER, env.op(), max_concurrent_trials=2).warnings


# ------------------------------------------------------------------- blob I/O outside transactions


def _blocking(env: Env, attr: str, target: object) -> tuple[object, object]:
    """Make ``target.attr`` wait on an event; returns (entered, release) events."""
    import threading

    entered, release = threading.Event(), threading.Event()
    original = getattr(target, attr)

    def blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        entered.set()
        assert release.wait(10), "test never released the blocked store call"
        return original(*args, **kwargs)

    setattr(target, attr, blocked)
    return entered, release


@pytest.mark.parametrize("stage", ["upload_targets", "commit"])
def test_a_stalled_blob_store_never_blocks_other_routes(env: Env, stage: str) -> None:
    import threading
    import time

    from nacra.core.bundle import UploadKind, UploadObject
    from nacra.core.ids import digest_bytes

    host = _setup(env)
    assignment = env.lease(host)
    assert assignment is not None
    trial, lease = assignment.trial, assignment.lease
    api = env.api(WORKER)
    errors: list[BaseException] = []
    if stage == "upload_targets":
        entered, release = _blocking(env, "exists", env.blobs)
        cas = UploadObject(kind=UploadKind.CAS, digest=digest_bytes(b"big"), size=3)

        def work() -> None:
            try:
                api.upload_targets(trial.id, lease.id, lease.epoch, [cas])
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

    else:
        entered, release = _blocking(env, "verify", env.bundles)

        def work() -> None:
            try:
                env.commit(assignment)
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(5)
        start = time.monotonic()
        api.heartbeat(trial.id, lease.id, lease.epoch, phase=TrialPhase.UPLOADING)
        assert env.api(ALICE).trial_get(trial.id).id == trial.id
        assert env.api(ALICE).brief().cursor > 0
        assert time.monotonic() - start < 1.0
    finally:
        release.set()
        thread.join(10)
    assert not errors
    if stage == "commit":
        assert env.plane.repo.require_trial(trial.id).state is TrialState.COMMITTED


def test_commit_checks_the_lease_again_after_verifying(env: Env) -> None:
    import threading

    host = _setup(env)
    assignment = env.lease(host)
    assert assignment is not None
    entered, release = _blocking(env, "verify", env.bundles)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            env.commit(assignment)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    assert entered.wait(5)
    env.clock.advance(76)  # the lease lapses while the bundle is being re-hashed
    env.plane.sweep()
    release.set()
    thread.join(10)
    assert len(errors) == 1 and isinstance(errors[0], LeaseLost)
    assert env.plane.repo.require_trial(assignment.trial.id).state is TrialState.QUEUED


def test_a_corrupt_cas_blob_is_reported_and_cleared_when_repaired(env: Env, monkeypatch) -> None:
    from nacra.core.bundle import cas_key
    from nacra.core.ids import digest_bytes

    shared = digest_bytes(b"shared blob")
    host = _setup(env, k=2)
    first = env.lease(host)
    assert first is not None
    original_upload = env.upload

    def upload_with_cas(assignment, payload=None, worker=WORKER):  # type: ignore[no-untyped-def]
        return original_upload(assignment, payload, worker).model_copy(update={"cas": [shared]})

    monkeypatch.setattr(env, "upload", upload_with_cas)
    committed = env.commit(first)
    assert committed.state is TrialState.COMMITTED

    second = env.lease(env.host("host-b"))
    assert second is not None
    original_verify = env.bundles.verify
    calls = {"n": 0}

    def corrupt_once(ref):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise Conflict(
                "CAS blob does not match its digest (moved to quarantine; upload it again)",
                reason="cas_mismatch",
                digest=shared,
                key=cas_key(shared),
                quarantined="quarantine/" + cas_key(shared),
            )
        return original_verify(ref)

    monkeypatch.setattr(env.bundles, "verify", corrupt_once)
    with pytest.raises(Conflict) as err:
        env.commit(second)
    assert err.value.details["reason"] == "cas_mismatch"
    (corrupt,) = env.plane.events.read(0, ["store.corrupt"])
    assert corrupt.principal.role is Role.SYSTEM and corrupt.subject == cas_key(shared)
    assert corrupt.data["trials"] == [first.trial.id] and corrupt.data["trials_total"] == 1
    items = [a for a in env.api(ALICE).brief().attention if a.kind == "store"]
    assert len(items) == 1 and items[0].subject == cas_key(shared)

    # the worker uploads the blob again and commits within the same attempt
    assert env.commit(second).state is TrialState.COMMITTED
    assert env.plane.repo.require_trial(second.trial.id).attempt == 1
    assert [e.kind for e in env.plane.events.read(0, ["store."])] == ["store.corrupt", "store.repaired"]
    assert not [a for a in env.api(ALICE).brief().attention if a.kind == "store"]


def test_applied_trials_are_in_the_catalog_before_they_are_leased(env: Env) -> None:
    env.task("t1")
    env.host()
    env.apply(spec(k=3))
    queued = env.plane.repo.trials(campaign="camp")
    assert len(queued) == 3 and env.plane.catalog_backlog() == 0
    assert sorted(t.id for t in env.catalog.ingested) == sorted(t.id for t in queued)
    assert {t.state for t in env.catalog.ingested} == {TrialState.QUEUED}


def test_put_upload_writes_nothing_and_a_commit_still_refuses_a_missing_object(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """put_upload stores the bytes and opens no database transaction (nothing read uploads.done);
    a commit naming an object that never reached the store is still refused."""
    host = _setup(env)
    a = env.lease(host)
    data = b"bundle bytes"
    objects = [UploadObject(kind=UploadKind.BUNDLE, digest=digest_bytes(data), size=len(data))]
    (target,) = env.api(WORKER).upload_targets(a.trial.id, a.lease.id, a.lease.epoch, objects)
    db = env.plane.db
    calls: list[int] = []
    real_tx = db.tx

    def counting_tx(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real_tx(*args, **kwargs)

    monkeypatch.setattr(db, "tx", counting_tx)
    env.api(WORKER).put_upload(target, data)
    monkeypatch.undo()
    assert calls == [] and env.blobs.objects[target.key] == data
    ref = env.upload(a)
    del env.blobs.objects[ref.key]  # the object is gone from the store
    with pytest.raises(Conflict):
        env.api(WORKER).commit_trial(
            a.trial.id,
            a.lease.id,
            a.lease.epoch,
            outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
            classification=Classification(kind=ClassKind.OK),
            bundle=ref,
            scrub=ScrubReport(clean=True),
            facts_digest=host_facts().digest(),
            op_id=env.op(),
        )


def test_an_adapters_host_local_release_is_uncounted_and_avoids_the_host(env: Env) -> None:
    """Item I2: an adapter that declares its refusal host-local (``host-local:<reason>``, set by
    the worker) gets the host-local treatment: no attempt used, backoff, the host avoided, at most
    ``leases.host_local_releases_max`` times in a row."""
    host = _setup(env)
    a = env.lease(host)
    declared = Classification(
        kind=ClassKind.INFRA, reason="host-local:pinned-version-missing", retryable=True
    )
    trial = env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, declared, env.op()).result
    assert trial.state is TrialState.QUEUED and trial.attempt == 2 and trial.attempt_base == 1
    assert (
        trial.history[-1].counted is False
        and trial.history[-1].reason == "released:host-local:pinned-version-missing"
    )
    assert env.lease(host) is None  # backed off and kept away from that host
    explained = env.api(ALICE).explain_placement(trial=trial.id)
    assert {"core.backoff", "core.avoid"} <= set(explained.hosts[0].violated)
    # a reason the worker rewrote (the adapter named a core host-local one) counts as usual
    other = env.host("host-b")
    env.clock.advance(3600)
    b = env.lease(other)
    claimed = Classification(kind=ClassKind.INFRA, reason="adapter:work-dir-full", retryable=True)
    after = env.api(WORKER).release_trial(b.trial.id, b.lease.id, b.lease.epoch, claimed, env.op()).result
    assert after.history[-1].counted is True


def test_a_pinned_version_the_hosts_adapter_does_not_list_is_placed_elsewhere(env: Env) -> None:
    """Item I2: a host whose adapter for the kind runs only the versions it lists (capability
    ``exact-versions`` in its facts) is refused for a trial pinned to another version
    (``core.harness.version``); without that capability the list is informational."""
    env.task("t1")
    facts = host_facts("exact-host").model_copy(
        update={
            "adapters": ["command"],
            "harness_versions": {"command": ["1.0"]},
            "adapter_capabilities": {"command": ["cancel", "exact-versions"]},
        }
    )
    exact = env.api(WORKER).register_host(facts, env.op("host.register"), slots=1).result.id
    campaign = spec(k=1)
    campaign.arms[0].harness.version = "2.0"
    env.apply(campaign)
    assert env.lease(exact) is None
    trial = env.plane.repo.trials(campaign="camp")[0]
    (placement,) = env.api(ALICE_AGENT).explain_placement(trial=trial.id).hosts
    assert placement.violated == ["core.harness.version"] and "1.0" in placement.reasons[0]
    loose = facts.model_copy(update={"host": "loose-host", "adapter_capabilities": {"command": ["cancel"]}})
    other = env.api(WORKER).register_host(loose, env.op("host.register"), slots=1).result.id
    assert env.lease(other).trial.id == trial.id


def test_a_release_keeps_the_attempts_log_bundle(env: Env) -> None:
    """Item I3: release_trial takes the released attempt's small log bundle, verified like a
    commit's, kept in the attempt record; a bundle of another attempt or one missing from the store
    is refused, and a release without one is unchanged."""
    host = _setup(env)
    a = env.lease(host)
    infra = Classification(kind=ClassKind.INFRA, reason="env-start", retryable=True)
    ref = env.upload(a)
    wrong = ref.model_copy(update={"attempt": 2})
    with pytest.raises(InvalidRequest):
        env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), bundle=wrong)
    gone = ref.model_copy(update={"digest": digest_bytes(b"never uploaded")})
    with pytest.raises(Conflict):
        env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), bundle=gone)
    trial = (
        env.api(WORKER)
        .release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op(), detail="no server", bundle=ref)
        .result
    )
    record = trial.history[-1]
    assert trial.state is TrialState.QUEUED and record.bundle == ref and record.detail == "no server"
    assert record.reason == "released:env-start" and record.counted


def test_a_genuine_outcome_without_a_reward_comes_with_a_warning(env: Env) -> None:
    """Item I4: a completed ok outcome that sets passed but no reward proposes a GENUINE_* verdict
    that reward averages leave out: the commit says so (a warning, never a decision)."""
    host = _setup(env, k=2)
    trial = env.commit(env.lease(host), passed=True, reward=None)
    (warning,) = trial.outcome_warnings
    assert "without a reward" in warning
    graded = env.commit(env.lease(host), passed=True, reward=1.0)
    assert graded.outcome_warnings == []


def test_a_dry_run_warns_when_account_slots_throttle_below_max_concurrent(env: Env) -> None:
    """Item I5: an arm whose accounts run fewer trials at once (max_concurrency, default 1) than
    budget.max_concurrent asks for is named in the plan's warnings."""
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    env.api(ALICE).account_put(
        Account(name="mine", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    env.task("t1")
    env.control("camp")
    throttled = spec(k=4, accounts=["mine"], budget={"max_concurrent": 4})
    plan = env.api(ALICE_AGENT).campaign_apply(throttled, env.op("campaign.apply"), dry_run=True).result
    (warning,) = [w for w in plan.warnings if "account slot" in w]
    assert "at most 1 trial(s) at once" in warning and "max_concurrent 4" in warning
    enough = spec(k=4, accounts=["mine"], budget={"max_concurrent": 1})
    plan = env.api(ALICE_AGENT).campaign_apply(enough, env.op("campaign.apply"), dry_run=True).result
    assert not [w for w in plan.warnings if "account slot" in w]
