"""Round 9, G1: ints above int64 and credential-bearing URLs refused at ingress (C01, C02), host-fact
labels and format characters checked (C21), and one unconvertible stored value contained to its
host/campaign pair (C01)."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, ALICE_AGENT, WORKER, Env, host_facts, spec

from nacra.control.plane import Components, ControlPlane
from nacra.control.service import _public_event
from nacra.core.clock import FakeClock
from nacra.core.config import NacraConfig
from nacra.core.errors import InvalidRequest
from nacra.core.models import Account, CredentialLease, Lease, LeaseKind, Principal, Role
from nacra.policy import CelPolicyEngine

BOB_WORKER = Principal(user="bob", role=Role.WORKER)
BIG = 10**30
KEY = "sk-proj-" + "Ab3dE" * 8


@pytest.fixture
def cel_env(env: Env, config: NacraConfig, clock: FakeClock) -> Env:
    components = Components(**{**env.plane.components.__dict__, "policy": CelPolicyEngine()})
    plane = ControlPlane(config, components, clock=clock)
    plane.start()
    env.plane = plane
    return env


# ===================================================================================== C01 ingress


@pytest.mark.parametrize(
    ("update", "field"),
    [
        ({"cpu_count": BIG}, "facts.cpu_count"),
        ({"mem_bytes": 10**40}, "facts.mem_bytes"),
        ({"cgroup_version": -(2**64)}, "facts.cgroup_version"),
        ({"probe_samples": 2**63}, "facts.probe_samples"),
    ],
)
def test_register_host_and_report_facts_refuse_ints_above_int64(env: Env, update: dict, field: str) -> None:
    facts = host_facts("ovf-host").model_copy(update=update)
    with pytest.raises(InvalidRequest) as caught:
        env.api(WORKER).register_host(facts, env.op("host.register"))
    assert caught.value.details["field"] == field and "64-bit" in caught.value.message
    assert env.plane.repo.host_by_name("ovf-host") is None
    host = env.host("good-host")
    with pytest.raises(InvalidRequest) as reported:
        env.api(WORKER).report_facts(host, host_facts("good-host").model_copy(update=update))
    assert reported.value.details["field"] == field


def test_register_host_refuses_disk_ints_and_slots_above_int64(env: Env) -> None:
    facts = host_facts("ovf-host")
    facts = facts.model_copy(update={"work_disk": facts.work_disk.model_copy(update={"free_bytes": BIG})})
    with pytest.raises(InvalidRequest) as caught:
        env.api(WORKER).register_host(facts, env.op("host.register"))
    assert caught.value.details["field"] == "facts.work_disk.free_bytes"
    with pytest.raises(InvalidRequest) as slots:
        env.api(WORKER).register_host(host_facts("ovf-host"), env.op("host.register"), slots=BIG)
    assert slots.value.details["field"] == "slots"
    # the largest int64 is a fact like any other
    top = host_facts("top-host").model_copy(update={"mem_bytes": 2**63 - 1})
    env.api(WORKER).register_host(top, env.op("host.register"))


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"params": {"X": BIG}}, "params.X"),
        ({"priority": BIG}, "priority"),
        ({"budget": {"max_trials": BIG}}, "budget.max_trials"),
    ],
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_campaign_apply_refuses_ints_above_int64(env: Env, extra: dict, field: str, dry_run: bool) -> None:
    env.task("t1")
    env.control("camp")
    bad = spec(k=1, **extra)
    with pytest.raises(InvalidRequest) as caught:
        env.api(ALICE_AGENT).campaign_apply(bad, env.op("campaign.apply"), dry_run=dry_run)
    assert caught.value.details["field"] == field and "64-bit" in caught.value.message
    assert env.plane.repo.campaign("camp") is None
    # a float param of the same size is fine (CEL double)
    env.api(ALICE_AGENT).campaign_apply(
        spec(k=1, params={"X": 1e30}), env.op("campaign.apply"), dry_run=dry_run
    )


def test_a_harness_option_above_int64_is_refused_with_its_path(env: Env) -> None:
    env.task("t1")
    env.control("camp")
    bad = spec(k=1)
    arm = bad.arms[0].model_copy(
        update={"harness": bad.arms[0].harness.model_copy(update={"options": {"n": BIG}})}
    )
    bad = bad.model_copy(update={"arms": [arm]})
    with pytest.raises(InvalidRequest) as caught:
        env.api(ALICE_AGENT).campaign_apply(bad, env.op("campaign.apply"), dry_run=True)
    assert caught.value.details["field"] == "arms[0].harness.options.n"


def test_work_item_priority_above_int64_is_invalid_not_an_internal_error(env: Env) -> None:
    with pytest.raises(InvalidRequest):
        env.api(ALICE).work_create("audit.trial", "look", env.op("work.create"), priority=BIG)


# ================================================================================ C01 containment


def _store_big(env: Env, table: str, path: str, key: str, value: str) -> None:
    """Write an int above int64 into a stored record, as a build before the ingress check did."""
    with env.plane.db.tx() as conn:
        conn.execute(
            f"UPDATE {table} SET data = json_set(data, ?, json(?)) WHERE {key} = ?",
            (path, str(BIG), value),
        )


def test_stored_overflowing_host_facts_refuse_only_that_host(cel_env: Env) -> None:
    env = cel_env
    env.task("t1")
    env.api(ALICE).policy_put("cpus", "placement", "host.facts.cpu_count >= 1", env.op("policy.put"))
    env.apply(spec(k=1, policies={"placement": ["cpus"]}))
    bobs = env.api(BOB_WORKER).register_host(host_facts("bob-host"), env.op(), accepts=["*"]).result.id
    _store_big(env, "hosts", "$.facts.cpu_count", "id", bobs)
    assert env.plane.repo.require_host(bobs).facts.cpu_count == BIG  # still loads
    assert env.lease(bobs, worker=BOB_WORKER) is None  # its own poll answers, refusing the pair
    env.api(ALICE).brief()  # brief's placement check does not fail for everyone
    (trial,) = env.plane.repo.trials(campaign="camp")
    explained = {p.name: p for p in env.api(ALICE).explain_placement(trial=trial.id).hosts}
    assert explained["bob-host"].violated == ["core.policy.input"]
    (reason,) = explained["bob-host"].reasons
    assert '"host"' in reason and '"host.facts.cpu_count"' in reason
    alices = env.host("alice-host")
    assignment = env.lease(alices)
    assert assignment is not None and assignment.trial.id == trial.id


def test_stored_overflowing_params_refuse_only_that_campaign(cel_env: Env) -> None:
    env = cel_env
    env.task("t1")
    env.api(ALICE).policy_put("cpus", "placement", "host.facts.cpu_count >= 1", env.op("policy.put"))
    env.apply(spec("bigparam", k=1, params={"X": 1}, priority=10, policies={"placement": ["cpus"]}))
    _store_big(env, "campaigns", "$.spec.params.X", "name", "bigparam")
    env.apply(spec("camp", k=1, policies={"placement": ["cpus"]}))
    env.api(ALICE).brief()
    host = env.host("alice-host")
    assignment = env.lease(host)
    assert assignment is not None and assignment.trial.spec.campaign == "camp"
    (big,) = env.plane.repo.trials(campaign="bigparam")
    explained = {p.name: p for p in env.api(ALICE).explain_placement(trial=big.id).hosts}
    assert explained["alice-host"].violated[-1] == "core.policy.input"
    assert '"params.X"' in explained["alice-host"].reasons[-1]


# ======================================================================================== C02


@pytest.mark.parametrize(
    "url",
    [
        "https://fakeuser:FAKEPASS@x.invalid/v1",
        f"https://x.invalid/v1?api_key={KEY}",
        "https://x.invalid/v1?key=FAKEKEY",
        f"https://x.invalid/{KEY}/v1",
        "file:///etc/passwd",
        "https://x.invalid/v1\x1b[31m",
    ],
)
def test_account_put_refuses_a_base_url_with_a_credential(env: Env, url: str) -> None:
    account = Account(name="acc", owner="alice", provider="openai-compatible", base_url=url)
    with pytest.raises(InvalidRequest) as caught:
        env.api(ALICE).account_put(account, env.op("account.put"))
    assert caught.value.details["field"] == "base_url"
    assert "FAKEPASS" not in caught.value.message and KEY not in caught.value.message
    assert env.plane.repo.account("acc") is None


def test_account_put_accepts_a_plain_endpoint(env: Env) -> None:
    for url in ("https://api.example.invalid/v1", "http://localhost:8000/v1?api-version=2024-02-01"):
        account = Account(name="acc", owner="alice", provider="openai-compatible", base_url=url)
        current = env.plane.repo.account("acc")
        env.api(ALICE).account_put(
            account, env.op("account.put"), if_version=current.version if current else None
        )
        assert env.plane.repo.account("acc").base_url == url


def test_a_base_url_stored_before_the_check_is_shown_and_sent_redacted(env: Env) -> None:
    env.api(ALICE).account_put(
        Account(name="acc", owner="alice", provider="openai-compatible", base_url="https://x.invalid/v1"),
        env.op("account.put"),
    )
    stored = f"https://fakeuser:FAKEPASS@x.invalid/v1?api_key={KEY}"
    with env.plane.db.tx() as conn:
        conn.execute(
            "UPDATE accounts SET data = json_set(data, '$.base_url', ?) WHERE name = 'acc'", (stored,)
        )
    (listed,) = env.api(ALICE).account_list()
    shown = listed.model_dump(mode="json")["base_url"]
    assert shown == "https://x.invalid/v1?api_key=REDACTED"
    # the log is append-only: an account.set event written before the check, as events_wait shows it
    (event,) = env.api(ALICE).events_wait(0, kinds=["account."], timeout_s=0).events
    old = event.model_copy(
        update={"data": {**event.data, "account": {**event.data["account"], "base_url": stored}}}
    )
    assert _public_event(old).data["account"]["base_url"] == shown
    assert _public_event(event) is event  # a checked URL is shown as is
    lease = CredentialLease(
        lease=_lease(env),
        account="acc",
        owner="alice",
        provider="openai-compatible",
        credential=None,
        base_url=stored,
    )
    assert lease.model_dump(mode="json")["base_url"] == shown


def _lease(env: Env) -> Lease:
    now = env.clock.now()
    return Lease(
        id="ls_1",
        kind=LeaseKind.ACCOUNT,
        resource="acc",
        holder=WORKER,
        epoch=1,
        ttl_s=60,
        acquired_at=now,
        renewed_at=now,
        expires_at=now,
    )
