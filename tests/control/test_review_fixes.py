"""Regression tests for reviewed control-plane findings: cross-user accounts, catalog freshness and
catch-up, op_id replay safety, the approval context, spec secrets and token minting bounds."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from control_fakes import (
    ALICE,
    ALICE_AGENT,
    ALICE_AGENT_2,
    BOB,
    CAROL,
    WORKER,
    Env,
    FakeCatalog,
    host_facts,
    spec,
)

from nacra.control.plane import Components, ControlPlane
from nacra.core.api import PlacementRequest
from nacra.core.clock import FakeClock
from nacra.core.config import ControlConfig, NacraConfig
from nacra.core.errors import Conflict, Forbidden, InvalidRequest, OpIdReused, PolicyDenied, Unauthorized
from nacra.core.models import (
    Account,
    ApprovalClass,
    CampaignSpec,
    CredentialRef,
    CredentialSource,
    PolicyHook,
    Principal,
    ProviderKind,
    Role,
    TrialState,
    Verdict,
)
from nacra.policy import CelPolicyEngine
from nacra.store.catalog import ParquetCatalog

BOB_WORKER = Principal(user="bob", role=Role.WORKER)
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"


def _account(env: Env, name: str = "mine", owner: Principal = ALICE) -> None:
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_KEY_VAR", inject_env="PROVIDER_KEY")
    env.api(owner).account_put(
        Account(name=name, owner=owner.user, provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )


# ================================================================ accounts never cross users


def test_a_trial_with_accounts_runs_only_on_its_owners_hosts(env: Env) -> None:
    env.task("t1")
    _account(env)
    env.apply(spec(k=1, accounts=["mine"]))
    bobs_host = env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op()).result.id
    # bob's worker would resolve the account's locator on bob's host, i.e. use bob's own credential
    assert env.lease(bobs_host, worker=BOB_WORKER) is None
    (trial,) = env.plane.repo.trials(campaign="camp")
    explained = env.api(ALICE).explain_placement(trial=trial.id)
    (bob,) = [h for h in explained.hosts if h.host == bobs_host]
    assert not bob.eligible and "core.account.owner" in bob.violated
    alices_host = env.host("alice-host")
    assignment = env.lease(alices_host)
    assert assignment is not None and assignment.credentials[0].owner == "alice"


def test_hosts_run_only_the_trials_of_users_their_worker_accepts(env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=2))  # alice's trials, no accounts
    bobs_host = env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op()).result.id
    assert env.lease(bobs_host, worker=BOB_WORKER) is None  # default: bob's own trials only
    trial = env.plane.repo.trials(campaign="camp")[0]
    (bob,) = env.api(ALICE).explain_placement(trial=trial.id).hosts
    assert bob.violated == ["core.host.accepts"] and "accept_from" in bob.reasons[0]
    hypothetical = env.api(ALICE).explain_placement(request=PlacementRequest(task="t1"))
    assert hypothetical.hosts[0].violated == ["core.host.accepts"]
    assert env.api(BOB).explain_placement(request=PlacementRequest(task="t1")).hosts[0].eligible
    # bob's worker opts in to alice's trials (accept_from: [alice]), or to anyone's ("*").
    for accepts in (["alice"], ["*"]):
        host = (
            env.api(BOB_WORKER)
            .register_host(host_facts("bob-host"), env.op(), slots=2, accepts=accepts)
            .result
        )
        assert host.id == bobs_host and host.accepts == accepts
        assert env.lease(bobs_host, worker=BOB_WORKER) is not None
    alices_host = env.host("alice-host")  # alice's own host always runs her trials
    env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op())  # back to the default
    assert env.plane.repo.require_host(bobs_host).accepts == []
    env.apply(spec(k=3))
    assert env.lease(bobs_host, worker=BOB_WORKER) is None
    assert env.lease(alices_host) is not None
    with pytest.raises(InvalidRequest):
        env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op(), accepts=["not a user"])


# ================================================================ catalog follows verdict changes


@pytest.fixture
def parquet(env: Env, tmp_path: Path) -> ParquetCatalog:
    catalog = ParquetCatalog(tmp_path / "catalog")
    env.plane.components.catalog = catalog
    return catalog


def _rows(catalog: ParquetCatalog, sql: str) -> list[list[Any]]:
    return catalog.query(sql).rows


def test_catalog_trials_view_follows_a_manual_ratify(env: Env, parquet: ParquetCatalog) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    trial = env.commit(env.lease(host))
    assert trial.verdict is Verdict.PENDING
    sql = f"select verdict, reward, state from trials where trial_id = '{trial.id}'"
    assert _rows(parquet, sql) == [["PENDING", None, "committed"]]
    env.api(ALICE).verdict_ratify(trial.id, Verdict.GENUINE_PASS, env.op())
    assert _rows(parquet, sql) == [["GENUINE_PASS", 1.0, "committed"]]
    verdicts = _rows(parquet, f"select verdict, ratified_by_user from verdicts where trial_id = '{trial.id}'")
    assert ["GENUINE_PASS", "alice"] in verdicts
    grouped = _rows(parquet, "select arm, verdict, count(*) from trials group by all")
    assert grouped == [["model-a", "GENUINE_PASS", 1]]


def test_catalog_follows_cancellations(env: Env, parquet: ParquetCatalog) -> None:
    env.task("t1")
    env.apply(spec(k=1))
    (trial,) = env.plane.repo.trials(campaign="camp")
    env.api(ALICE_AGENT).trial_cancel([trial.id], "not needed", env.op())
    assert _rows(parquet, f"select state from trials where trial_id = '{trial.id}'") == [["cancelled"]]


class FlakyCatalog(FakeCatalog):
    def __init__(self) -> None:
        super().__init__()
        self.broken = True

    def ingest(self, trial, index=None):  # type: ignore[no-untyped-def]
        if self.broken:
            raise OSError("disk full")
        super().ingest(trial, index)


def test_failed_catalog_writes_stay_queued_and_catch_up(env: Env) -> None:
    flaky = FlakyCatalog()
    env.plane.components.catalog = flaky
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    trial = env.commit(env.lease(host))
    assert flaky.ingested == [] and env.plane.catalog_backlog() >= 1
    flaky.broken = False
    env.plane.start()  # a restart (or the daemon's sweeper) writes the backlog
    # the rows queued at apply and at commit are both written, with the trial's current state
    assert {t.id for t in flaky.ingested} == {trial.id} and env.plane.catalog_backlog() == 0
    assert {t.state.value for t in flaky.ingested} == {"committed"}


# ================================================================ op_id replays that would lie


def test_a_released_controller_lease_is_never_replayed(env: Env) -> None:
    op = "controller.acquire:camp"
    a = env.api(ALICE_AGENT)
    grant = a.controller_acquire("camp", op).result
    assert a.controller_acquire("camp", op).replayed  # a retry while it holds: same grant
    a.controller_release("camp", grant.id, env.op())
    with pytest.raises(OpIdReused) as err:  # another session deriving the same op_id
        env.api(ALICE_AGENT_2).controller_acquire("camp", op)
    assert "stale" not in err.value.details
    with pytest.raises(OpIdReused) as err:  # the same session after its lease ended
        a.controller_acquire("camp", op)
    assert err.value.details["stale"] and err.value.details["fix"]
    fresh = env.api(ALICE_AGENT_2).controller_acquire("camp", "controller.acquire:camp:seq-9").result
    assert fresh.holder.agent_session == ALICE_AGENT_2.agent_session


def test_an_expired_or_applied_dry_run_is_never_replayed(env: Env) -> None:
    env.task("t1")
    api = env.api(ALICE_AGENT)
    env.control("camp")
    campaign = spec(k=1)
    first = api.campaign_apply(campaign, "campaign.plan:k").result
    assert api.campaign_apply(campaign, "campaign.plan:k").replayed
    env.clock.advance(env.plane.config.limits.plan_ttl_s + 1)
    with pytest.raises(OpIdReused) as err:
        api.campaign_apply(campaign, "campaign.plan:k")
    assert "expired" in err.value.details["stale"]
    env.control("camp")
    second = api.campaign_apply(campaign, "campaign.plan:k2").result
    assert second.id != first.id
    api.campaign_apply(campaign, "campaign.apply:k2", dry_run=False, plan_id=second.id)
    with pytest.raises(OpIdReused) as err:
        api.campaign_apply(campaign, "campaign.plan:k2")
    assert "applied" in err.value.details["stale"]
    assert api.campaign_apply(campaign, "campaign.apply:k2", dry_run=False, plan_id=second.id).replayed


def test_closed_workspaces_and_finished_claims_are_never_replayed(env: Env) -> None:
    env.task("t1")
    api = env.api(ALICE)
    ws = api.workspace_open("t1", "workspace.open:t1").result
    api.workspace_close(ws.id, env.op())
    with pytest.raises(OpIdReused) as err:
        api.workspace_open("t1", "workspace.open:t1")
    assert err.value.details["stale"]

    agent = env.api(ALICE_AGENT)
    agent.work_create("audit.trial", "look at it", env.op())
    item = agent.work_claim("work.claim:audit").result
    assert item is not None
    agent.work_complete(item.id, item.lease_id, 1, env.op())
    with pytest.raises(OpIdReused) as err:
        agent.work_claim("work.claim:audit")
    assert err.value.details["stale"]


# ================================================================ approval context (real CEL)


@pytest.fixture
def cel_env(env: Env, config: NacraConfig, clock: FakeClock) -> Env:
    """The same environment with the real CEL policy engine for approval policies."""
    components = Components(**{**env.plane.components.__dict__, "policy": CelPolicyEngine()})
    plane = ControlPlane(config, components, clock=clock)
    plane.start()
    env.plane = plane
    return env


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('has(plan.kinds) ? "owner" : "controller"', ApprovalClass.OWNER),
        ('"command" in plan.harnesses ? "owner" : "controller"', ApprovalClass.OWNER),
        ('plan.arms["model-a"] == 2 ? "auto" : "controller"', ApprovalClass.AUTO),
        ('campaign.budget.max_trials > 0 ? "auto" : "controller"', ApprovalClass.AUTO),
        ('plan.keep == 0 ? "auto" : "controller"', ApprovalClass.AUTO),
        ('"command" in campaign.harness_kinds ? "owner" : "auto"', ApprovalClass.OWNER),
    ],
)
def test_approval_policies_see_the_documented_variables(
    cel_env: Env, source: str, expected: ApprovalClass
) -> None:
    env = cel_env
    env.task("t1")
    env.api(ALICE).policy_put("gate", PolicyHook.APPROVAL, source, env.op())
    campaign = spec(k=2, policies={"approval": ["gate"]}, budget={"max_trials": 10})
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result
    assert plan.approval is expected and not [w for w in plan.warnings if "failed" in w]


def test_an_erroring_approval_policy_is_owner_class_and_says_why(cel_env: Env) -> None:
    env = cel_env
    env.task("t1")
    env.api(ALICE).policy_put("broken", PolicyHook.APPROVAL, 'plan.nope > 1 ? "owner" : "auto"', env.op())
    campaign = spec(k=1, policies={"approval": ["broken"]})
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result
    assert plan.approval is ApprovalClass.OWNER and plan.approval_policies == ["broken"]
    assert any(w.startswith("approval policy 'broken' failed") for w in plan.warnings)
    env.control("camp")
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).campaign_apply(campaign, env.op(), dry_run=False)
    assert err.value.details["policies"] == ["broken"] and err.value.details["policy_errors"]
    assert "broken" in err.value.message


def test_example_policy_gates_agent_command_harness_plans(cel_env: Env) -> None:
    env = cel_env
    env.task("t1")
    source = (EXAMPLES / "command_harness_needs_owner.cel").read_text()
    env.api(ALICE).policy_put("cmd", PolicyHook.APPROVAL, source, env.op())
    campaign = spec(k=1, policies={"approval": ["cmd"]})
    assert env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result.approval is ApprovalClass.OWNER
    assert env.api(ALICE).campaign_apply(campaign, env.op()).result.approval is ApprovalClass.CONTROLLER


# ================================================================ secrets in specs, token bounds


def test_campaign_specs_with_credential_values_are_refused(env: Env) -> None:
    env.task("t1")
    body = spec(k=1).model_dump(mode="json")
    body["arms"][0]["harness"]["command"] = ["run", "--auth", "sk-ant-api03-FAKEFAKEFAKEFAKEFAKE"]
    with pytest.raises(InvalidRequest, match="credential"):
        env.api(ALICE_AGENT).campaign_apply(CampaignSpec.model_validate(body), env.op())
    body = spec(k=1).model_dump(mode="json")
    body["arms"][0]["env"] = {"AUTH_HEADER": "Bearer sk-ant-api03-FAKEFAKEFAKEFAKEFAKE"}
    with pytest.raises(ValueError, match="secret"):
        CampaignSpec.model_validate(body)
    assert env.events(["campaign.planned"]) == []


def test_a_reduced_token_never_mints_a_broader_one(env: Env) -> None:
    alice = env.api(ALICE)
    viewer = alice.token_create(Role.VIEWER, env.op(), ttl_s=600).result.info
    as_viewer = env.api(Principal(user="alice", role=Role.VIEWER, token_id=viewer.id))
    with pytest.raises(Forbidden):
        as_viewer.token_create(Role.OWNER, env.op())
    minted = as_viewer.token_create(Role.VIEWER, env.op()).result.info
    assert minted.expires_at == viewer.expires_at  # never outlives its minter

    capped = alice.token_create(Role.CONTROLLER, env.op(), max_concurrent_trials=2, max_usd_per_day=5).result
    as_capped = env.api(Principal(user="alice", role=Role.CONTROLLER, token_id=capped.info.id))
    looser = as_capped.token_create(Role.CONTROLLER, env.op(), max_concurrent_trials=10, ttl_s=60).result
    assert looser.info.max_concurrent_trials == 2 and looser.info.max_usd_per_day == 5
    with pytest.raises(Forbidden):
        as_capped.token_create(Role.OWNER, env.op())


def test_quota_cooldowns_are_capped(env: Env) -> None:
    from nacra.core.models import Classification, ClassKind

    env.task("t1")
    _account(env)
    host = env.host()
    env.apply(spec(k=1, accounts=["mine"]))
    far = env.clock.now() + timedelta(days=30)
    quota = Classification(kind=ClassKind.INFRA, reason="quota", retryable=True, account_cooldown_until=far)
    env.commit(env.lease(host), classification=quota)
    account = env.plane.repo.account("mine")
    assert account is not None and account.cooldown_until is not None
    limit = timedelta(seconds=env.plane.config.limits.account_cooldown_max_s)
    assert account.cooldown_until <= env.clock.now() + limit


# ================================================================ who may write policies


def test_agents_never_write_the_policies_that_guard_their_own_actions(env: Env) -> None:
    env.api(ALICE).policy_put("needs_owner", PolicyHook.APPROVAL, '"owner"', env.op())
    agent = env.api(ALICE_AGENT)
    with pytest.raises(PolicyDenied) as err:
        agent.policy_put("needs_owner", PolicyHook.APPROVAL, '"auto"', env.op(), if_version=1)
    assert err.value.rule == "core.principal.human_only" and "nacra policy put" in err.value.fix
    with pytest.raises(PolicyDenied, match="human"):  # nor by moving it to an agent-writable hook
        agent.policy_put("needs_owner", PolicyHook.PLACEMENT, "True", env.op(), if_version=1)
    for hook in (PolicyHook.APPROVAL, PolicyHook.CONFIRM, PolicyHook.VERDICT):
        with pytest.raises(PolicyDenied) as err:
            agent.policy_put(f"new_{hook.value}", hook, "True", env.op())
        assert err.value.rule == "core.principal.human_only"
    assert env.plane.repo.policy("needs_owner")[0].version == 1
    assert {p.name for p in env.plane.repo.policies()} == {"needs_owner"}
    # placement and qualify policies stay agent-writable
    assert agent.policy_put("place", PolicyHook.PLACEMENT, "True", env.op()).result.version == 1
    assert (
        agent.policy_put("place", PolicyHook.PLACEMENT, "False", env.op(), if_version=1).result.version == 2
    )
    assert agent.policy_put("q", PolicyHook.QUALIFY, "True", env.op()).result.version == 1
    # Another user's policy needs that user or a human owner.
    bob = env.api(BOB)
    with pytest.raises(PolicyDenied) as err:
        bob.policy_put("needs_owner", PolicyHook.APPROVAL, '"auto"', env.op(), if_version=1)
    assert err.value.rule == "core.policy.owner" and "alice" in err.value.fix
    with pytest.raises(PolicyDenied, match="alice"):
        bob.policy_put("place", PolicyHook.PLACEMENT, "True", env.op(), if_version=2)
    assert bob.policy_put("bobs", PolicyHook.APPROVAL, '"owner"', env.op()).result.version == 1
    assert env.api(ALICE).policy_put("needs_owner", PolicyHook.APPROVAL, '"x"', env.op(), if_version=1).result
    # any human owner may replace any policy
    assert (
        env.api(CAROL).policy_put("place", PolicyHook.PLACEMENT, "1", env.op(), if_version=2).result.version
        == 3
    )


def test_policies_from_files_are_replaced_only_by_human_owners(env: Env) -> None:
    (env.plane.config.policies_dir / "from_file.cel").write_text("// hook: placement\nTrue\n")
    assert env.plane.sync_policy_files() == ["from_file"]
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).policy_put("from_file", PolicyHook.PLACEMENT, "False", env.op(), if_version=1)
    assert err.value.rule == "core.policy.owner" and "from_file.cel" in err.value.message
    assert (
        env.api(ALICE).policy_put("from_file", PolicyHook.PLACEMENT, "False", env.op(), if_version=1).result
    )


def test_human_only_policy_hooks_are_configurable(env: Env) -> None:
    config = env.plane.config
    env.plane.config = config.model_copy(update={"control": ControlConfig(human_only_policy_hooks=[])})
    assert (
        env.api(ALICE_AGENT).policy_put("gate", PolicyHook.APPROVAL, '"auto"', env.op()).result.version == 1
    )
    stricter = ControlConfig(human_only_policy_hooks=[PolicyHook.PLACEMENT, PolicyHook.APPROVAL])
    env.plane.config = config.model_copy(update={"control": stricter})
    with pytest.raises(PolicyDenied, match="placement"):
        env.api(ALICE_AGENT).policy_put("place", PolicyHook.PLACEMENT, "True", env.op())


# ================================================================ token administration


def test_the_last_owner_token_needs_force_and_can_be_recovered_locally(env: Env) -> None:
    (bootstrap,) = env.plane.repo.tokens("alice")
    alice = env.api(ALICE.model_copy(update={"token_id": bootstrap.id}))
    with pytest.raises(PolicyDenied) as err:
        alice.token_revoke(bootstrap.id, env.op())
    assert err.value.rule == "core.token.last_owner" and "--recover-owner" in err.value.fix
    agent = env.api(ALICE_AGENT.model_copy(update={"token_id": bootstrap.id}))  # the mcp shim's session
    with pytest.raises(PolicyDenied, match="human"):
        agent.token_revoke(bootstrap.id, env.op(), force=True)
    second = alice.token_create(Role.OWNER, env.op()).result
    alice.token_revoke(bootstrap.id, env.op())  # another owner token remains
    with pytest.raises(PolicyDenied):
        env.api(ALICE).token_revoke(second.info.id, env.op())
    env.api(ALICE).token_revoke(second.info.id, env.op(), force=True)
    with pytest.raises(Unauthorized):
        env.plane.authenticate(second.token)
    recovered = env.plane.recover_owner("alice")
    assert recovered.info.secret_hash is None and recovered.info.role is Role.OWNER
    assert env.plane.authenticate(recovered.token).user == "alice"
    created = env.plane.events.read(0, ["token.created"])[-1]
    assert created.data["recovery"] is True and created.principal.role is Role.SYSTEM
    with pytest.raises(InvalidRequest):
        env.plane.recover_owner("vic")  # not an owner


# ================================================================ revocation reaches what is in flight


def _minted(env: Env, role: Role, **kw: Any) -> tuple[Principal, str]:
    bootstrap = next(t for t in env.plane.repo.tokens("alice") if t.role is Role.OWNER and t.parent is None)
    alice = env.api(ALICE.model_copy(update={"token_id": bootstrap.id}))
    issued = alice.token_create(role, env.op(), **kw).result
    return env.plane.authenticate(issued.token), issued.info.id


def test_a_revoked_token_ends_its_long_poll(env: Env) -> None:
    import threading
    import time

    viewer, token_id = _minted(env, Role.VIEWER)
    outcome: dict[str, Any] = {}

    def poll() -> None:
        try:
            outcome["page"] = env.api(viewer).events_wait(env.plane.events.head_seq(), timeout_s=10)
        except Unauthorized as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=poll)
    started = time.monotonic()
    thread.start()
    time.sleep(0.2)
    env.api(ALICE).token_revoke(token_id, env.op())  # its own event wakes the poll
    thread.join(timeout=5)
    assert "page" not in outcome and "revoked" in outcome["error"].message
    assert time.monotonic() - started < 5


def test_revoking_a_token_releases_what_its_sessions_hold(env: Env) -> None:
    env.task("t1")
    agent, agent_token = _minted(env, Role.CONTROLLER, agent="planner", harness="claude-code")
    worker, worker_token = _minted(env, Role.WORKER)
    api = env.api(agent)
    api.controller_acquire("camp", env.op())
    api.campaign_apply(spec(k=1), env.op(), dry_run=False)
    item = api.work_create("audit.trial", "Audit", env.op()).result
    api.work_claim(env.op(), kinds=["audit."])
    host = env.api(worker).register_host(host_facts("w-host"), env.op()).result.id
    leased = env.api(worker).lease_trial(host, timeout_s=0)
    assert leased is not None
    env.api(ALICE).token_revoke(agent_token, env.op())
    # A rival takes the campaign at once instead of being told a dead session holds it.
    assert env.api(ALICE_AGENT_2).controller_acquire("camp", env.op()).result.epoch == 2
    assert env.plane.repo.work(item.id).state.value == "open"
    released = env.plane.events.read(0, ["controller.released", "work.released"])
    assert {e.data["reason"] for e in released} == {"token_revoked"}
    assert all(e.principal.role is Role.SYSTEM for e in released)
    env.api(ALICE).token_revoke(worker_token, env.op())
    trial = env.plane.repo.require_trial(leased.trial.id)
    assert trial.state.value == "queued" and trial.history[-1].reason == "token_revoked"
    with pytest.raises(Unauthorized):
        env.api(worker).lease_trial(host, timeout_s=0)


def test_the_catalog_counts_every_created_trial_after_apply(env: Env, parquet: ParquetCatalog) -> None:
    env.task("t1")
    env.host()
    env.apply(spec(k=4))
    assert _rows(parquet, "select count(*), min(state), max(state) from trials") == [[4, "queued", "queued"]]


def test_catalog_check_and_rebuild_restore_lost_parts(env: Env, parquet: ParquetCatalog) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=2))
    env.commit(env.lease(host))
    before = _rows(parquet, "select trial_id, state from trials order by 1")
    for part in (parquet.root / "trials").glob("part-*.parquet"):
        part.unlink()
    assert _rows(parquet, "select count(*) from trials") == [[0]]
    assert env.plane.check_catalog() == 2  # what a restart does: queue the trials the catalog lacks
    assert _rows(parquet, "select trial_id, state from trials order by 1") == before
    counts = env.api(ALICE).catalog_rebuild()
    assert counts.trials == 2 and counts.verdicts == len(env.plane.events.read(0, ["trial.committed"]))
    assert _rows(parquet, "select trial_id, state from trials order by 1") == before
    assert env.plane.events.read(0, ["catalog.rebuilt"])[0].principal.user == "alice"


def test_a_catalog_rebuild_keeps_the_verdicts_of_failed_trials(env: Env, parquet: ParquetCatalog) -> None:
    """A failed trial's INFRA proposal travels in its trial.failed event (whose ``record`` is an
    attempt record); the rebuild writes it again like the live catalog did."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    leased = env.lease(host)
    assert leased is not None
    env.clock.advance(1)  # its worker started it, then went away: the lapse counts
    env.api(WORKER).heartbeat(leased.trial.id, leased.lease.id, leased.lease.epoch)
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)
    env.plane.sweep()
    (trial,) = env.plane.repo.trials(campaign="camp")
    assert trial.state is TrialState.FAILED and trial.proposal is not None
    env.plane.flush_catalog()
    sql = "select trial_id, verdict, reason from verdicts order by all"
    before = _rows(parquet, sql)
    assert [trial.id, "INFRA", "lease_lost"] in before
    env.api(ALICE).catalog_rebuild()
    assert _rows(parquet, sql) == before


def test_flushes_wait_while_a_catalog_rebuild_runs(env: Env, parquet: ParquetCatalog, monkeypatch) -> None:
    env.task("t1")
    env.host()
    started, release = threading.Event(), threading.Event()
    original = parquet.rebuild

    def slow_rebuild(trials, verdicts):  # type: ignore[no-untyped-def]
        started.set()
        assert release.wait(10)
        return original(trials, verdicts)

    monkeypatch.setattr(parquet, "rebuild", slow_rebuild)
    worker = threading.Thread(target=lambda: env.api(ALICE).catalog_rebuild())
    worker.start()
    assert started.wait(5)
    env.apply(spec(k=2))  # its after-commit flush must not wait for the rebuild
    assert env.plane.catalog_backlog() == 2
    with pytest.raises(Conflict):
        env.api(ALICE).catalog_rebuild()
    release.set()
    worker.join(10)
    assert env.plane.flush_catalog() == 2 and env.plane.catalog_backlog() == 0
    assert _rows(parquet, "select count(*) from trials") == [[2]]
