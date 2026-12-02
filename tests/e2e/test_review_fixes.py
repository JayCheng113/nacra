"""Reviewed findings, end to end on the real modules (nacrad, CEL, git task store, Parquet catalog,
worker with the command adapter): solo ratification, catalog freshness, cross-user accounts, the
approval context, agent sub-tokens and op_id replays across sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from e2e_support import PYTHON, TASK, Running, ToyRepo
from test_campaign_flow import run_one_worker, worker_config

from nacra.control.client import HttpControlClient
from nacra.core.config import NacraConfig
from nacra.core.errors import OpIdReused, PolicyDenied
from nacra.core.ids import make_op_id
from nacra.core.models import (
    Account,
    ApprovalClass,
    CampaignSpec,
    CredentialRef,
    CredentialSource,
    PolicyHook,
    ProviderKind,
    Role,
    TrialState,
    Verdict,
)
from nacra.store import create_bundle_builder, create_scrubber
from nacra.worker.loop import Worker

SES_A = "ses_01JABCDEFGHJKMNPQRSTVWXYZ0"
SES_B = "ses_01JABCDEFGHJKMNPQRSTVWXYZ1"

KEY_AGENT = (
    "import json, os, pathlib\n"
    "out = pathlib.Path(os.environ['NACRA_OUTPUT_DIR'])\n"
    "used = os.environ.get('E2E_API_KEY', '')\n"
    "(out / 'result.json').write_text(json.dumps({'status': 'completed', 'reward': 1.0, 'passed': True,"
    " 'metrics': {'key_suffix': used[-4:]}}))\n"
)


def _spec(name: str, **extra: Any) -> CampaignSpec:
    arm: dict[str, Any] = {
        "name": "model-a",
        "model": "model-a",
        "harness": {"kind": "command", "command": [PYTHON, "agent.py"]},
        "k": extra.pop("k", 1),
        "timeout_s": 120,
    }
    if "accounts" in extra:
        arm["accounts"] = extra.pop("accounts")
    return CampaignSpec.model_validate(
        {"version": 1, "name": name, "tasks": {"labels": {"suite": "toy"}}, "arms": [arm], **extra}
    )


def _worker_token(owner: HttpControlClient) -> str:
    token = owner.token_create(Role.WORKER, make_op_id("token.create", "worker")).result.token
    assert token is not None
    return token


def test_a_solo_owner_ratifies_and_the_catalog_follows(
    nacrad: Running, toy_repo: ToyRepo, e2e_config: NacraConfig
) -> None:
    owner = nacrad.client()
    worker_token = _worker_token(owner)
    owner.task_import(TASK, str(toy_repo.task_dir), make_op_id("task.import", TASK))
    owner.controller_acquire("solo", make_op_id("controller.acquire", "solo"))
    owner.campaign_apply(_spec("solo"), make_op_id("campaign.apply", "solo"), dry_run=False)
    assert run_one_worker(e2e_config, nacrad.url, worker_token, max_trials=1) == 0
    (trial,) = owner.trial_list(campaign="solo")
    assert trial.state is TrialState.COMMITTED and trial.verdict is Verdict.PENDING
    assert [u.id for u in owner.user_list()] == ["alice"]  # the only human authored the task too
    sql = f"select verdict, reward from trials where trial_id = '{trial.id}'"
    assert owner.results_query(sql).rows == [["PENDING", None]]
    ratified = owner.verdict_ratify(
        trial.id, Verdict.GENUINE_PASS, make_op_id("verdict.ratify", trial.id)
    ).result
    assert ratified.verdict is Verdict.GENUINE_PASS and ratified.ratified_by is not None
    assert owner.results_query(sql).rows == [["GENUINE_PASS", 1.0]]


def test_another_users_worker_never_uses_its_own_credential_for_my_trial(
    nacrad: Running, toy_repo: ToyRepo, e2e_config: NacraConfig, tmp_path: Path
) -> None:
    owner = nacrad.client()  # alice
    (toy_repo.task_dir / "agent.py").write_text(KEY_AGENT)
    owner.task_import(TASK, str(toy_repo.task_dir), make_op_id("task.import", TASK, "key"))
    owner.user_create("bob", [Role.WORKER], make_op_id("user.create", "bob"))
    bob_token = owner.token_create(Role.WORKER, make_op_id("token.create", "bob"), user="bob").result.token
    assert bob_token is not None
    ref = CredentialRef(source=CredentialSource.ENV, locator="KEY_SRC", inject_env="E2E_API_KEY")
    owner.account_put(
        Account(name="alice-key", owner="alice", provider=ProviderKind.OPENAI_COMPATIBLE, credential=ref),
        make_op_id("account.put", "alice-key"),
    )
    owner.controller_acquire("x", make_op_id("controller.acquire", "x"))
    owner.campaign_apply(_spec("x", accounts=["alice-key"]), make_op_id("campaign.apply", "x"), dry_run=False)

    bob_cfg = e2e_config.model_copy(
        update={
            "worker": e2e_config.worker.model_copy(update={"name": "bob-host", "work_dir": tmp_path / "b"})
        }
    )
    environ = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "b"),
        "NACRA_TOKEN": bob_token,
        "KEY_SRC": "sk-test-FAKE-BOBS-OWN-KEY-0123456789-B0B5",
    }
    cfg = worker_config(bob_cfg, nacrad.url)
    with HttpControlClient(nacrad.url, bob_token) as api:
        worker = Worker.from_config(
            cfg,
            api,
            scrubber=create_scrubber(cfg),
            bundler=create_bundle_builder(cfg),
            environ=environ,
            container_runtimes=(),
        )
        try:
            worker.start()
            assert worker.run(stop_when_idle=True) == []  # one long-poll, no work for bob's host
        finally:
            worker.close()
    (trial,) = owner.trial_list(campaign="x")
    assert trial.state is TrialState.QUEUED and trial.host is None  # bob's host never got it
    hosts = {h.name: h for h in owner.explain_placement(trial=trial.id).hosts}
    assert "core.account.owner" in hosts["bob-host"].violated


def test_approval_policies_see_plan_and_campaign_variables(nacrad: Running, toy_repo: ToyRepo) -> None:
    owner = nacrad.client()
    owner.task_import(TASK, str(toy_repo.task_dir), make_op_id("task.import", TASK))
    cases = {
        "kinds_owner": ('has(plan.kinds) ? "owner" : "controller"', ApprovalClass.OWNER),
        "command_owner": ('"command" in plan.harnesses ? "owner" : "controller"', ApprovalClass.OWNER),
        "budget_auto": ('campaign.budget.max_trials > 0 ? "auto" : "controller"', ApprovalClass.AUTO),
        "keep_auto": ('plan.keep == 0 ? "auto" : "controller"', ApprovalClass.AUTO),
    }
    for name, (source, expected) in cases.items():
        owner.policy_put(name, PolicyHook.APPROVAL, source, make_op_id("policy.put", name))
        spec = _spec("c-" + name.replace("_", "-"), policies={"approval": [name]}, budget={"max_trials": 10})
        plan = owner.campaign_apply(spec, op_id=make_op_id("campaign.plan", name)).result
        assert (plan.approval, plan.approval_policies) == (expected, [name]), name


def test_agents_use_sub_tokens_that_can_never_act_as_the_human(nacrad: Running, toy_repo: ToyRepo) -> None:
    owner = nacrad.client()
    # even with the owner role, an agent sub-token is always an agent session
    issued = owner.token_create(
        Role.OWNER, make_op_id("token.create", "agent"), agent="planner", harness="e2e-agent"
    ).result
    assert issued.token is not None
    agent = nacrad.client(issued.token)
    assert agent.whoami().agent_session is not None
    for call in (
        lambda: agent.token_create(Role.OWNER, make_op_id("token.create", "escalate")),
        lambda: agent.pause(make_op_id("system.pause", "agent")),
        lambda: agent.user_create("mallory", [Role.OWNER], make_op_id("user.create", "mallory")),
    ):
        with pytest.raises(PolicyDenied) as err:
            call()
        assert err.value.rule == "core.principal.human_only"


def test_an_op_id_from_another_session_or_a_released_lease_is_never_replayed(nacrad: Running) -> None:
    a = nacrad.client(session=SES_A, harness="h-a")
    b = nacrad.client(session=SES_B, harness="h-b")
    op = make_op_id("controller.acquire", "camp")  # derived from intent + inputs, as documented
    grant = a.controller_acquire("camp", op).result
    a.controller_release("camp", grant.id, make_op_id("controller.release", "camp", grant.id))
    with pytest.raises(OpIdReused):
        b.controller_acquire("camp", op)
    with pytest.raises(OpIdReused) as err:
        a.controller_acquire("camp", op)
    assert err.value.details.get("stale")
    cursor = a.brief().cursor
    fresh = b.controller_acquire("camp", make_op_id("controller.acquire", "camp", cursor)).result
    assert fresh.holder.agent_session == SES_B
