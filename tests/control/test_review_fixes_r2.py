"""Regression tests for the second review round of the control plane: the home format, token
subtrees, required policies, fair queue scans outside the write lock, retries through the verdict
machine, token digests in events and the placement variables a launcher needs."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from control_fakes import (
    ALICE,
    ALICE_AGENT,
    BOB,
    WORKER,
    Env,
    host_facts,
    make_env,
    spec,
)

from nacra.cli.runtime import DefaultRuntime
from nacra.control import service as service_module
from nacra.control.daemon import Daemon, main
from nacra.control.db import HOME_FORMAT, Database, HomeFormatError
from nacra.control.plane import Components, ControlPlane
from nacra.control.ports import address_in_use
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig, PolicyConfig
from nacra.core.errors import Conflict, PolicyDenied, Unauthorized
from nacra.core.models import PolicyBindings, PolicyHook, Principal, Role, Trial, TrialState, Verdict
from nacra.policy import CelPolicyEngine

BOB_WORKER = Principal(user="bob", role=Role.WORKER)
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"


# ================================================================ home format


def _make_old_home(config: NacraConfig, clock: FakeClock, found: int | None = None) -> None:
    """A home as an earlier development version left it: ``meta`` without ``home_format`` (or with
    another format)."""
    env = make_env(config, clock)
    env.plane.bootstrap("alice")
    env.plane.close()
    conn = sqlite3.connect(config.db_path)
    if found is None:
        conn.execute("DELETE FROM meta WHERE key = 'home_format'")
    else:
        conn.execute("UPDATE meta SET value = ? WHERE key = 'home_format'", (str(found),))
    conn.commit()
    conn.close()


def test_a_new_home_records_the_current_format(config: NacraConfig, clock: FakeClock) -> None:
    env = make_env(config, clock)
    try:
        assert env.plane.db.home_format == HOME_FORMAT == 2
    finally:
        env.plane.close()
    # and opens again
    Database(config.db_path).close()


def test_a_home_of_an_older_format_is_refused_with_what_to_do(config: NacraConfig, clock: FakeClock) -> None:
    _make_old_home(config, clock)
    with pytest.raises(HomeFormatError) as err:
        ControlPlane(config, Components(), clock=clock)
    message = str(err.value)
    assert err.value.found == 1 and "older development version" in message
    assert "nacra init" in message and "export" in message
    # nothing was changed: the refused home still has no format row
    conn = sqlite3.connect(config.db_path)
    assert conn.execute("SELECT value FROM meta WHERE key = 'home_format'").fetchone() is None
    conn.close()


def test_a_home_of_a_newer_format_is_refused_too(config: NacraConfig, clock: FakeClock) -> None:
    _make_old_home(config, clock, found=HOME_FORMAT + 1)
    with pytest.raises(HomeFormatError, match="newer version"):
        ControlPlane(config, Components(), clock=clock)


def test_nacrad_refuses_to_start_on_an_older_home(
    config: NacraConfig, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    _make_old_home(config, clock)
    with pytest.raises(HomeFormatError):
        Daemon(config)  # before it builds the task store, catalog or blob store
    port = 7733
    while address_in_use("127.0.0.1", port):
        port += 1
    with caplog.at_level(logging.ERROR, logger="nacra.control.daemon"):
        assert main(["--home", str(config.home), "--port", str(port)]) == 1
    assert any("home format 1" in r.getMessage() and "nacra init" in r.getMessage() for r in caplog.records)


def test_nacra_init_on_an_older_home_is_a_conflict_not_a_traceback(
    config: NacraConfig, clock: FakeClock
) -> None:
    _make_old_home(config, clock)
    with pytest.raises(Conflict) as err:
        DefaultRuntime().bootstrap(config, user="alice", display_name="")
    assert err.value.details["reason"] == "home_format" and err.value.details["current"] == 1


# ================================================================ token subtrees


def _bob_capped(env: Env, **caps: int) -> tuple[str, Principal]:
    issued = env.api(ALICE).token_create(Role.CONTROLLER, env.op("tok"), user="bob", **caps).result
    assert issued.token is not None
    return issued.info.id, env.plane.authenticate(issued.token)


def test_a_token_minted_by_a_capped_token_shares_its_cap(env: Env) -> None:
    env.task("t1")
    capped_id, bob1 = _bob_capped(env, max_concurrent_trials=1)
    minted = env.api(bob1).token_create(Role.CONTROLLER, env.op("tok2")).result
    assert minted.info.minted_by == capped_id and minted.info.parent is None
    assert minted.info.max_concurrent_trials == 1  # never looser than its parent
    bob2 = env.plane.authenticate(minted.token)
    assert bob2.is_human  # a minted token is a human token, not an agent sub-token
    grandchild = env.api(bob2).token_create(Role.CONTROLLER, env.op("tok3")).result
    bob3 = env.plane.authenticate(grandchild.token)
    host = (
        env.api(WORKER)
        .register_host(host_facts("host-a"), env.op("host.register"), slots=8, accepts=["*"])
        .result.id
    )
    for name, who in (("c1", bob1), ("c2", bob2), ("c3", bob3)):
        env.api(who).controller_acquire(name, env.op("ctl"))
        env.api(who).campaign_apply(spec(name, k=2), env.op("apply"), dry_run=False)
    leased = []
    while (assignment := env.lease(host)) is not None:
        leased.append(assignment)
    assert len(leased) == 1  # one cap for the whole subtree, not one per token
    queued = [t for t in env.plane.repo.trials() if t.state is TrialState.QUEUED]
    assert len(queued) == 5


def test_revoking_a_capped_token_revokes_the_tokens_it_minted(env: Env) -> None:
    capped_id, bob1 = _bob_capped(env, max_concurrent_trials=3)
    minted = env.api(bob1).token_create(Role.VIEWER, env.op("tok2")).result
    bob2 = env.plane.authenticate(minted.token)
    grandchild = env.api(bob2).token_create(Role.VIEWER, env.op("tok3")).result
    env.api(ALICE).token_revoke(capped_id, env.op("revoke"))
    for issued in (minted, grandchild):
        with pytest.raises(Unauthorized):
            env.plane.authenticate(issued.token)
        info = env.plane.repo.token(issued.info.id)
        assert info is not None and info.revoked  # token_list shows it revoked too
    (event,) = env.plane.events.read(0, ["token.revoked"])
    assert sorted(event.data["subtree"]) == sorted([minted.info.id, grandchild.info.id])


def test_an_uncapped_owner_token_mints_independent_tokens(env: Env) -> None:
    """Rotating an owner token (mint a new one, revoke the old) keeps working: a token minted by an
    uncapped token is not its child."""
    first = env.api(ALICE).token_create(Role.OWNER, env.op("tok")).result
    owner = env.plane.authenticate(first.token)
    second = env.api(owner).token_create(Role.OWNER, env.op("tok2")).result
    assert second.info.minted_by is None
    env.api(ALICE).token_revoke(first.info.id, env.op("revoke"))
    assert env.plane.authenticate(second.token).user == "alice"


def test_the_last_owner_guard_does_not_count_tokens_revoked_with_it(env: Env) -> None:
    for token in env.plane.repo.tokens("alice"):  # the bootstrap token
        env.api(ALICE).token_revoke(token.id, env.op("revoke"), force=True)
    capped = env.api(ALICE).token_create(Role.OWNER, env.op("tok"), max_concurrent_trials=5).result
    owner = env.plane.authenticate(capped.token)
    env.api(owner).token_create(Role.OWNER, env.op("tok2"))  # its child: revoked with it
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE).token_revoke(capped.info.id, env.op("revoke"))
    assert err.value.rule == "core.token.last_owner"


# ================================================================ policies.required is human-only


@pytest.fixture
def required_env(config: NacraConfig, clock: FakeClock) -> Iterator[Env]:
    required = PolicyBindings(placement=["sandbox_only"], qualify=["enough"])
    environment = make_env(config.model_copy(update={"policies": PolicyConfig(required=required)}), clock)
    environment.plane.bootstrap("alice")
    yield environment
    environment.plane.close()


def test_agents_cannot_create_a_required_policy(required_env: Env) -> None:
    env = required_env
    for name, hook in (("sandbox_only", PolicyHook.PLACEMENT), ("enough", PolicyHook.QUALIFY)):
        with pytest.raises(PolicyDenied) as err:
            env.api(ALICE_AGENT).policy_put(name, hook, "True", env.op())
        assert err.value.rule == "core.principal.human_only" and "policies.required" in err.value.message
    # under another hook too: the name is what the binding guards
    with pytest.raises(PolicyDenied):
        env.api(ALICE_AGENT).policy_put("sandbox_only", PolicyHook.QUALIFY, "True", env.op())
    assert env.plane.repo.policy("sandbox_only") is None


def test_agents_cannot_replace_a_required_policy_their_user_wrote(required_env: Env) -> None:
    env = required_env
    source = 'host.labels.get("sandbox") == "yes"'
    env.api(ALICE).policy_put("sandbox_only", PolicyHook.PLACEMENT, source, env.op())
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).policy_put("sandbox_only", PolicyHook.PLACEMENT, "True", env.op(), if_version=1)
    assert err.value.rule == "core.principal.human_only"
    policy, _ = env.plane.repo.policy("sandbox_only")
    assert policy.source == source and policy.version == 1
    # the human still can; and an unbound placement policy stays agent-writable
    env.api(ALICE).policy_put("sandbox_only", PolicyHook.PLACEMENT, "True", env.op(), if_version=1)
    assert env.api(ALICE_AGENT).policy_put("mine", PolicyHook.PLACEMENT, "True", env.op()).result.version == 1


# ================================================================ fair queue scans


def test_unplaceable_trials_beyond_the_scan_budget_never_starve_another_campaign(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small budgets stand for QUEUE_SCAN_MAX: 'big' (priority 10) has more queued trials than one
    poll examines and none of them can run on this host; 'small' must still be leased."""
    monkeypatch.setattr(service_module, "QUEUE_SCAN_MAX", 40, raising=False)
    monkeypatch.setattr(service_module, "QUEUE_SCAN_MIN", 8, raising=False)
    monkeypatch.setattr(service_module, "QUEUE_PAGE", 10, raising=False)  # the old scan's page
    env.task("t1")
    env.policy("never_here", "placement", "False")
    host = env.host("host-a", slots=4)
    env.apply(spec("big", k=120, priority=10, policies={"placement": ["never_here"]}))
    env.apply(spec("small", k=1, priority=0))
    assignment = env.lease(host)
    assert assignment is not None and assignment.trial.spec.campaign == "small"


def test_a_campaigns_trials_deeper_than_the_budget_are_reached_within_bounded_polls(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "QUEUE_SCAN_MAX", 20)
    monkeypatch.setattr(service_module, "QUEUE_SCAN_MIN", 4)
    env.task("t-bad")
    env.policy("not_bad", "placement", "task.name != 't-bad'")
    host = env.host("host-a", slots=4)
    campaign = spec("deep", k=50, policies={"placement": ["not_bad"]})
    env.apply(campaign)  # 50 trials of t-bad, none placeable
    env.task("t-good")
    env.apply(campaign)  # then 50 of t-good, created later: behind them in the queue
    polls = 0
    assignment = None
    while assignment is None and polls < 10:
        assignment = env.lease(host)
        polls += 1
    # 20 per poll: the head (10) every time, plus 10 more from where the last poll stopped
    assert assignment is not None and assignment.trial.spec.task == "t-good"
    assert polls <= 5
    # the head is still looked at first on every poll: a placeable trial there goes next
    second = env.lease(host)
    assert second is not None and second.trial.spec.task == "t-good"


def test_the_queue_scan_does_not_hold_the_write_lock(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=3))
    scheduler = env.plane.scheduler
    original = scheduler.place
    during: list[bool] = []
    threads: list[threading.Thread] = []

    def place(*args, **kwargs):  # type: ignore[no-untyped-def]
        if not threads:
            done = threading.Event()

            def write() -> None:
                with env.plane.db.tx() as conn:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('probe', '1')")
                done.set()

            other = threading.Thread(target=write, daemon=True)
            threads.append(other)
            other.start()
            during.append(done.wait(3))  # a writer blocked by the scan would finish only after it
        return original(*args, **kwargs)

    monkeypatch.setattr(scheduler, "place", place)
    assert env.lease(host) is not None
    threads[0].join(10)
    assert during == [True]  # another writer committed while the scan ran


def test_a_trial_taken_after_the_scan_is_rechecked_in_the_lease_transaction(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.task("t1")
    host = env.host(slots=2)
    env.apply(spec(k=2))
    first, second = env.plane.repo.trials(campaign="camp")
    original = service_module.ControlService._find_candidate
    cancelled: list[str] = []

    def find(self, host_id, free_slots):  # type: ignore[no-untyped-def]
        candidate = original(self, host_id, free_slots)
        if candidate is not None and not cancelled:
            # between the scan and the lease, another request cancels the trial it chose
            cancelled.append(candidate.trial.id)
            other = threading.Thread(
                target=lambda: env.api(ALICE_AGENT).trial_cancel(cancelled, "not needed", env.op())
            )
            other.start()
            other.join(timeout=10)
        return candidate

    monkeypatch.setattr(service_module.ControlService, "_find_candidate", find)
    assignment = env.lease(host)
    assert cancelled == [first.id]
    assert env.plane.repo.require_trial(first.id).state is TrialState.CANCELLED
    assert assignment is not None and assignment.trial.id == second.id


# ================================================================ trial_retry


def _lose_every_lease(env: Env, host: str, attempts: int) -> Trial:
    trial = None
    for _ in range(attempts):
        assignment = env.lease(host)
        assert assignment is not None
        trial = assignment.trial
        env.clock.advance(1)  # its worker started it (a lease never renewed lapses uncounted) ...
        env.api(WORKER).heartbeat(trial.id, assignment.lease.id, assignment.lease.epoch)
        env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)  # ... and then went away
        env.plane.sweep()
    assert trial is not None
    return env.plane.repo.require_trial(trial.id)


def test_trial_retry_checks_campaign_membership(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    failed = _lose_every_lease(env, host, attempts=1)
    lease = env.plane.leases.current("campaign:camp")
    env.api(ALICE_AGENT).controller_release("camp", lease.id, env.op())
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB).trial_retry([failed.id], "mine now", env.op())
    assert err.value.rule == "core.campaign.owner"


def test_a_removed_member_cannot_keep_renewing_the_controller_lease(env: Env) -> None:
    env.task("t1")
    host = env.host()
    api = env.api(ALICE)
    lease = api.controller_acquire("camp", env.op()).result
    api.campaign_apply(spec(k=1, max_attempts=1, members=["bob"]), env.op(), dry_run=False)
    api.controller_release("camp", lease.id, env.op())
    failed = _lose_every_lease(env, host, attempts=1)
    env.api(BOB).controller_acquire("camp", env.op())
    # bob is taken off the members while he holds the lease (the record as a later apply leaves it)
    with env.plane.db.tx() as conn:
        conn.execute(
            "UPDATE campaigns SET data = json_set(data, '$.spec.members', json('[]')) WHERE name = 'camp'"
        )
    before = env.plane.leases.current("campaign:camp")
    env.clock.advance(30)  # a renewal would move expires_at
    with pytest.raises(PolicyDenied) as err:
        env.api(BOB).trial_retry([failed.id], "still mine", env.op())
    assert err.value.rule == "core.campaign.owner"
    assert env.plane.leases.current("campaign:camp").expires_at == before.expires_at  # not renewed


def _failed_infra(env: Env, *, ratify: bool) -> Trial:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    failed = _lose_every_lease(env, host, attempts=1)
    if ratify:  # a human decides the failure is infrastructure
        env.api(ALICE).verdict_ratify(failed.id, Verdict.INFRA, env.op())
        failed = env.plane.repo.require_trial(failed.id)
        assert failed.verdict is Verdict.INFRA and failed.verdict_by is not None
        assert failed.verdict_by.user == "alice" and failed.verdict_by.is_human
    return failed


def test_an_agent_cannot_retry_away_an_infra_verdict_a_human_ratified(env: Env) -> None:
    failed = _failed_infra(env, ratify=True)
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).trial_retry([failed.id], "run it again", env.op())
    assert err.value.rule == "core.verdict.ratify_role" and err.value.details["trial"] == failed.id
    assert env.plane.repo.require_trial(failed.id).state is TrialState.FAILED
    # a human owner may
    lease = env.plane.leases.current("campaign:camp")
    env.api(ALICE_AGENT).controller_release("camp", lease.id, env.op())
    assert env.api(ALICE).trial_retry([failed.id], "the infra is fixed", env.op()).result == [failed.id]
    again = env.plane.repo.require_trial(failed.id)
    assert again.state is TrialState.QUEUED and again.verdict is Verdict.PENDING
    assert again.verdict_by is not None and again.verdict_by.role is Role.SYSTEM


def test_retry_runs_the_campaigns_verdict_policies_at_stage_retry(env: Env) -> None:
    env.policy("confirm_all", "confirm", "True")
    env.policy(
        "owner_resets_infra",
        "verdict",
        "transition.stage != 'retry' or not principal.is_agent",
        fix="ask a human owner to retry it",
    )
    env.task("t1")
    host = env.host()
    env.apply_as_human(
        spec(k=1, max_attempts=1, policies={"confirm": ["confirm_all"], "verdict": ["owner_resets_infra"]})
    )
    failed = _lose_every_lease(env, host, attempts=1)
    assert failed.verdict is Verdict.INFRA and failed.verdict_by.role is Role.SYSTEM  # a confirm policy
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).trial_retry([failed.id], "again", env.op())
    assert err.value.rule == "owner_resets_infra" and err.value.fix == "ask a human owner to retry it"


def test_an_agent_still_retries_a_system_ratified_infra_verdict(env: Env) -> None:
    env.policy("confirm_all", "confirm", "True")
    env.task("t1")
    host = env.host()
    env.apply_as_human(spec(k=1, max_attempts=1, policies={"confirm": ["confirm_all"]}))
    failed = _lose_every_lease(env, host, attempts=1)
    assert failed.verdict is Verdict.INFRA
    assert env.api(ALICE_AGENT).trial_retry([failed.id], "again", env.op()).result == [failed.id]
    assert env.plane.repo.require_trial(failed.id).verdict is Verdict.PENDING


# ================================================================ token digests in events


def test_events_wait_never_shows_a_tokens_digest(env: Env) -> None:
    issued = env.api(ALICE).token_create(Role.VIEWER, env.op("tok"), user="bob").result
    page = env.api(ALICE_AGENT).events_wait(0, kinds=["token.created"], timeout_s=0)
    assert page.events and all(e.data["token"]["secret_hash"] is None for e in page.events)
    assert issued.info.id in {e.data["token"]["id"] for e in page.events}
    # the log keeps it, so the tokens table rebuilds and the chain verifies
    stored = env.plane.events.read(0, ["token.created"])
    assert all(e.data["token"]["secret_hash"] for e in stored)
    assert env.api(ALICE).events_verify().ok
    assert env.plane.authenticate(issued.token).user == "bob"


# ================================================================ launcher-side placement


@pytest.fixture
def cel_env(env: Env, config: NacraConfig, clock: FakeClock) -> Env:
    components = Components(**{**env.plane.components.__dict__, "policy": CelPolicyEngine()})
    plane = ControlPlane(config, components, clock=clock)
    plane.start()
    env.plane = plane
    return env


def test_own_hosts_only_keeps_a_launchers_trials_off_other_users_hosts(cel_env: Env) -> None:
    env = cel_env
    env.task("t1")
    source = (EXAMPLES / "own_hosts_only.cel").read_text()
    env.api(ALICE).policy_put("own_hosts_only", PolicyHook.PLACEMENT, source, env.op())
    env.apply(spec(k=1, policies={"placement": ["own_hosts_only"]}))
    bobs = (
        env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op(), slots=2, accepts=["*"]).result.id
    )
    assert env.lease(bobs, worker=BOB_WORKER) is None  # bob's worker accepts alice, but she said no
    (trial,) = env.plane.repo.trials(campaign="camp")
    explained = {p.name: p for p in env.api(ALICE).explain_placement(trial=trial.id).hosts}
    assert explained["bob-host"].violated == ["own_hosts_only"]
    alices = env.host("alice-host")
    assignment = env.lease(alices)
    assert assignment is not None and assignment.trial.id == trial.id


def test_placement_policies_see_the_hosts_user_and_accepts(env: Env) -> None:
    env.task("t1")
    env.policy(
        "seen", "placement", "host.user == 'bob' and host.accepts == ['*'] and launcher.user == 'alice'"
    )
    env.apply(spec(k=1, policies={"placement": ["seen"]}))
    bobs = (
        env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op(), slots=2, accepts=["*"]).result.id
    )
    assert env.lease(bobs, worker=BOB_WORKER) is not None


# ================================================================ task-store maintenance


def test_task_maintenance_never_runs_inside_a_database_transaction(env: Env) -> None:
    calls: list[int] = []
    env.plane.components.tasks.maintain = lambda: calls.append(1) or True  # type: ignore[attr-defined]
    with env.plane.db.tx():
        assert env.plane.maintain_tasks() is False
    assert calls == []
    assert env.plane.maintain_tasks() is True and calls == [1]


# ================================================================ commit limits reach the worker


def test_an_assignment_carries_the_control_planes_outcome_limit(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    assert assignment.outcome_max_bytes == env.plane.config.limits.outcome_max_bytes
