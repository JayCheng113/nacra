"""Golden wire forms (env-services design, the omit-when-unset rule): fields added after these
fixtures were frozen are dropped from ``model_dump`` while they hold their defaults, so trial keys,
``PrepareParams`` bytes, ``TrialAssignment`` JSON and ``HostFacts.digest()`` of today's records stay
byte-identical. A change of any digest below re-keys every trial (the next apply cancels and
re-plans) or breaks strict older peers: never update a digest to make this pass."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from nacra.core.adapter_rpc import AdapterDescription, CollectResult, MaterializedCredential, PrepareParams
from nacra.core.api import TrialAssignment
from nacra.core.ids import digest_bytes
from nacra.core.models import (
    DiskFacts,
    HarnessSpec,
    HostFacts,
    Lease,
    LeaseKind,
    Outcome,
    OutcomeStatus,
    Principal,
    Role,
    Trial,
    TrialSpec,
)

T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
OID = "a" * 40
DEP = "blake3:" + "b" * 64


def _spec() -> TrialSpec:
    return TrialSpec(
        campaign="c1",
        arm="arm-a",
        task="t1",
        task_version=OID,
        dep_key=DEP,
        harness=HarnessSpec(kind="command", command=["python", "run.py"], options={"x": 1}),
        model="model-a",
        env={"MODE": "fast"},
        timeout_s=600,
    )


def _trial() -> Trial:
    spec = _spec()
    return Trial(
        id="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        spec=spec,
        key=spec.key(),
        launched_by=Principal(user="alice", role=Role.CONTROLLER),
        created_at=T0,
        updated_at=T0,
    )


def _facts() -> HostFacts:
    return HostFacts(
        host="h1",
        os="linux",
        arch="x86_64",
        cpu_count=4,
        mem_bytes=1 << 33,
        work_disk=DiskFacts(path="/w"),
        nacra_version="0.1.0",
        probed_at=T0,
        adapters=["command"],
        command_allow=["*"],
    )


def _bytes(data: object) -> str:
    return digest_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def test_trial_key_and_arm_hash_are_unchanged() -> None:
    spec = _spec()
    assert spec.arm_hash() == GOLDEN["arm_hash"]
    assert spec.key() == GOLDEN["key"]


def test_prepare_params_bytes_are_unchanged() -> None:
    params = PrepareParams(
        trial_id="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        attempt=1,
        spec=_spec(),
        task_dir="/w/task",
        work_dir="/w/scratch",
        output_dir="/w/out",
        credentials=[MaterializedCredential(account="acct", provider="openai", env=["OPENAI_API_KEY"])],
        env={"NACRA_TRIAL_ID": "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"},
        labels={"nacra.trial": "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"},
    )
    assert _bytes(params.model_dump(mode="json")) == GOLDEN["prepare_params"]


def test_trial_assignment_json_is_unchanged() -> None:
    assignment = TrialAssignment(
        trial=_trial(),
        lease=Lease(
            id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
            kind=LeaseKind.TRIAL,
            resource="trial:tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
            holder=Principal(user="alice", role=Role.WORKER),
            epoch=1,
            ttl_s=75,
            acquired_at=T0,
            renewed_at=T0,
            expires_at=T0,
        ),
        heartbeat_s=15,
        task_archive="/v1/tasks/t1/archive?version=" + OID,
        outcome_max_bytes=65536,
    )
    assert _bytes(assignment.model_dump(mode="json")) == GOLDEN["trial_assignment"]


def test_host_facts_digest_is_unchanged() -> None:
    assert _facts().digest() == GOLDEN["host_facts"]


def test_adapter_results_are_unchanged() -> None:
    desc = AdapterDescription(name="toy", version="1", capabilities=["cancel"])
    collected = CollectResult(
        outcome=Outcome(status=OutcomeStatus.COMPLETED, reward=1.0), trajectory="t.json"
    )
    assert _bytes(desc.model_dump(mode="json")) == GOLDEN["describe"]
    assert _bytes(collected.model_dump(mode="json")) == GOLDEN["collect"]


# Computed at 01351f2, before any field below the omit-when-unset rule existed.
GOLDEN: dict[str, str] = {
    "arm_hash": "blake3:870585abc253e07b43bced09f6dd5d2f9539ed93be5d9078c585cef33729bef4",
    "key": "blake3:15a5a8ba4f14e170485f07410fcac3609beeb226bfd38023314bbaea529b9e5f",
    "prepare_params": "blake3:a9b37bea29abc6fb433143c68d76ab87436a35187b3233b6f5f324e9a2436d67",
    "trial_assignment": "blake3:f185d9093e876775dd904da1831242096864c6fcd22e19bf70aa1b124ed02fa6",
    "host_facts": "blake3:96fa2dbc4a4a67ad4d37fc53b862c1f3b71a71c571c9b29e2b9fe1f62efba835",
    "describe": "blake3:6f49a059057e491425271c37fc8b975444a5c767820bd55d1fa5e9990a56559d",
    "collect": "blake3:d463665c189d789f290d6395eb107bbf501fdb43d726b450b84698c365698c55",
}
