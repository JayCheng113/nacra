"""End to end: nacrad + MCP agent + worker + command adapter on a toy task, all real modules.

One flow, in order:

1. the owner imports a toy task from a git repo (its TaskVersion id is the repo's git tree id), writes
   a confirm and a placement policy, and registers an account with a fake credential;
2. an agent (MCP over streamable HTTP) takes the controller lease, dry-runs and applies a k=2 campaign;
   replaying the same op_id creates nothing, and a second agent session is refused;
3. a worker (in-process ``run_worker`` over HTTP) leases and commits both trials; the bundles are in the
   fs store, readable with ``rollout_read``, and the catalog returns them;
4. a trial of a campaign bound to the test's placement policy stays queued, and ``explain_placement``
   names the policy for this host (and shows a matching host as eligible);
5. a trial whose output contains the injected fake credential is quarantined, never uploaded;
6. after a simulated restart of nacrad the event chain verifies and re-applying creates nothing.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml
from e2e_support import FAKE_KEY, PYTHON, TASK, Running, ToyRepo, free_port
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from nacra.control.client import HttpControlClient
from nacra.control.daemon import Daemon
from nacra.core.bundle import bundle_key, index_key
from nacra.core.config import NacraConfig
from nacra.core.errors import NotFound, OpIdReused
from nacra.core.ids import make_op_id
from nacra.core.models import (
    Account,
    CampaignSpec,
    CredentialRef,
    CredentialSource,
    HostFacts,
    PolicyHook,
    ProviderKind,
    Role,
    TrialState,
    Verdict,
)
from nacra.worker import run_worker

HARNESS = "e2e-agent"


def spec(name: str, *, k: int = 1, env: dict[str, str] | None = None, **extra: Any) -> dict[str, Any]:
    arm: dict[str, Any] = {
        "name": "model-a",
        "model": "model-a",
        "harness": {"kind": "command", "command": [PYTHON, "agent.py"]},
        "k": k,
        "timeout_s": 120,
    }
    if env:
        arm["env"] = env
    if "accounts" in extra:
        arm["accounts"] = extra.pop("accounts")
    return {"version": 1, "name": name, "tasks": {"labels": {"suite": "toy"}}, "arms": [arm], **extra}


class ToolError(Exception):
    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(error.get("code"))
        self.error = error


class Agent:
    """A thin wrapper over an MCP client session: structured results, errors as :class:`ToolError`."""

    def __init__(self, client: Client) -> None:
        self.client = client

    async def call(self, tool: str, **args: Any) -> dict[str, Any]:
        result = await self.client.call_tool(tool, args)
        content = result.structured_content or {}
        if result.is_error:
            raise ToolError(content.get("error", {}))
        return content

    async def refused(self, tool: str, **args: Any) -> dict[str, Any]:
        try:
            await self.call(tool, **args)
        except ToolError as exc:
            return exc.error
        raise AssertionError(f"{tool} was not refused")


@asynccontextmanager
async def mcp_agent(url: str, token: str) -> AsyncIterator[Agent]:
    headers = {"Authorization": f"Bearer {token}", "X-Nacra-Harness": HARNESS}
    http = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=60))
    async with http, Client(streamable_http_client(url, http_client=http), mode="legacy") as client:
        yield Agent(client)


async def apply(agent: Agent, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dry run, then apply exactly that plan (the agent holds the controller lease)."""
    text = yaml.safe_dump(body, sort_keys=False)  # the agent sends campaign.yaml text
    dry = await agent.call("campaign_apply", spec=text, op_id=make_op_id("campaign.plan", body))
    plan = dry["result"]
    applied = await agent.call(
        "campaign_apply",
        spec=body,
        dry_run=False,
        plan_id=plan["id"],
        op_id=make_op_id("campaign.apply", body["name"], plan["id"]),
    )
    return plan, applied


def worker_config(cfg: NacraConfig, url: str) -> NacraConfig:
    return cfg.model_copy(update={"client": cfg.client.model_copy(update={"url": url})})


def run_one_worker(cfg: NacraConfig, url: str, token: str, *, max_trials: int) -> int:
    """``nacra worker`` in-process: the real loop, store scrubber/builder and command adapter."""
    environ = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(cfg.worker.work_dir),
        "NACRA_TOKEN": token,  # the worker adds its own token as a scrubber canary
        "E2E_KEY_SOURCE": FAKE_KEY,  # where the account's (fake) credential lives on this host
    }
    with HttpControlClient(url, token) as api:
        return run_worker(
            worker_config(cfg, url), api, environ=environ, max_trials=max_trials, container_runtimes=()
        )


def events_of(owner: HttpControlClient, kinds: list[str]) -> list[Any]:
    return owner.events_wait(0, kinds=kinds, timeout_s=0.1, limit=500).events


def files_containing(root: Path, needle: bytes) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and needle in p.read_bytes()]


async def test_campaign_end_to_end(nacrad: Running, toy_repo: ToyRepo, e2e_config: NacraConfig) -> None:
    cfg = e2e_config
    owner = nacrad.client()
    assert owner.whoami().user == "alice"
    worker_token = owner.token_create(Role.WORKER, make_op_id("token.create", "worker", "e2e")).result.token
    assert worker_token is not None

    # ---------------------------------------------------------------- 1. task, policies, account
    tree = toy_repo.tree_id()
    imported = owner.task_import(TASK, str(toy_repo.task_dir), make_op_id("task.import", TASK, tree))
    assert imported.result.id == tree  # TaskVersion id == the source repo's git tree id
    assert imported.result.author is not None and imported.result.author.user == "alice"
    detail = owner.task_get(TASK)
    assert detail.is_head and detail.task.labels["suite"] == "toy"

    owner.policy_put(
        "e2e_confirm_completed",
        PolicyHook.CONFIRM,
        # params come from the trial's campaign: the confirm hook sees them too
        'outcome.status == "completed" && has(params.auto_confirm) && params.auto_confirm',
        make_op_id("policy.put", "e2e_confirm_completed"),
        fix="Review the trial and ratify its verdict by hand.",
    )
    owner.policy_put(
        "e2e_zone_nowhere",
        PolicyHook.PLACEMENT,
        '"zone" in host.labels && host.labels.zone == "nowhere"',
        make_op_id("policy.put", "e2e_zone_nowhere"),
        fix="Run this campaign on a host labelled zone=nowhere.",
    )
    owner.account_put(
        Account(
            name="e2e-key",
            owner="alice",
            provider=ProviderKind.OPENAI_COMPATIBLE,
            base_url="http://127.0.0.1:9/v1",
            credential=CredentialRef(
                source=CredentialSource.ENV, locator="E2E_KEY_SOURCE", inject_env="E2E_API_KEY"
            ),
        ),
        make_op_id("account.put", "e2e-key"),
    )

    # binding a confirm policy (it ratifies verdicts) is a human's: the owner creates e2e-pass with
    # it (selecting no task yet), and the agent's specs keep that binding
    pass_spec = spec(
        "e2e-pass", k=2, policies={"confirm": ["e2e_confirm_completed"]}, params={"auto_confirm": True}
    )
    held = owner.controller_acquire("e2e-pass", make_op_id("controller.acquire", "owner", "e2e-pass")).result
    owner.campaign_apply(
        CampaignSpec.model_validate({**pass_spec, "tasks": {"labels": {"suite": "later"}}}),
        make_op_id("campaign.apply", "owner", "e2e-pass"),
        dry_run=False,
    )
    owner.controller_release("e2e-pass", held.id, make_op_id("controller.release", "owner", "e2e-pass"))

    mcp_url = f"{nacrad.url}/mcp"  # served at the exact path, no redirect
    # the agent connects with its own controller sub-token, never the owner's token
    agent_token = owner.token_create(
        Role.CONTROLLER, make_op_id("token.create", "agent", "e2e"), agent="e2e", harness=HARNESS
    ).result.token
    assert agent_token is not None
    async with mcp_agent(mcp_url, agent_token) as agent:
        brief = await agent.call("brief", budget_tokens=4000)
        assert brief["cursor"] > 0

        # ---------------------------------------------------------------- 2. controller + apply
        lease = (
            await agent.call("controller_acquire", campaign="e2e-pass", op_id="controller.acquire:e2e-pass")
        )["result"]
        session = lease["holder"]["agent_session"]
        assert session.startswith("ses_") and lease["holder"]["harness"] == HARNESS

        plan, applied = await apply(agent, pass_spec)
        assert len(plan["create"]) == 2 and plan["approval"] == "controller"
        assert applied["replayed"] is False and applied["result"]["applied"] is True
        trials = owner.trial_list(campaign="e2e-pass")
        assert len(trials) == 2 and {t.state for t in trials} == {TrialState.QUEUED}
        assert {t.launched_by.agent_session for t in trials} == {session}

        replay = await agent.call(
            "campaign_apply",
            spec=pass_spec,
            dry_run=False,
            plan_id=plan["id"],
            op_id=make_op_id("campaign.apply", "e2e-pass", plan["id"]),
        )
        assert replay["replayed"] is True and replay["result"]["id"] == plan["id"]
        fresh = await agent.call("campaign_apply", spec=pass_spec, op_id="campaign.plan:again")
        assert fresh["result"]["create"] == [] and fresh["result"]["keep"] == 2
        assert len(owner.trial_list(campaign="e2e-pass")) == 2  # no duplicate trials

        async with mcp_agent(mcp_url, agent_token) as reconnected:  # a new MCP connection, same agent
            again = await reconnected.call(
                "controller_acquire", campaign="e2e-pass", op_id="controller.acquire:e2e-pass"
            )
            assert again["replayed"] is True and again["result"]["id"] == lease["id"]

        rival_token = owner.token_create(
            Role.CONTROLLER, make_op_id("token.create", "rival", "e2e"), agent="rival", harness=HARNESS
        ).result.token
        assert rival_token is not None
        async with mcp_agent(mcp_url, rival_token) as rival:  # a second agent of the same user
            refused = await rival.refused(
                "controller_acquire", campaign="e2e-pass", op_id="controller.acquire:rival"
            )
            assert refused["code"] == "campaign_controlled" and session in refused["holder"]
            # a dry run is read-only and still allowed; applying is not
            rival_plan = (await rival.call("campaign_apply", spec=pass_spec, op_id="campaign.plan:rival"))[
                "result"
            ]
            denied = await rival.refused(
                "campaign_apply",
                spec=pass_spec,
                dry_run=False,
                plan_id=rival_plan["id"],
                op_id="campaign.apply:rival",
            )
            assert denied["code"] == "campaign_controlled"

        # the agent cannot bind a confirm policy itself (a new campaign's bindings count as added)
        await agent.call("controller_acquire", campaign="e2e-auto", op_id="controller.acquire:e2e-auto")
        auto = spec("e2e-auto", policies={"confirm": ["e2e_confirm_completed"]})
        auto_plan = (await agent.call("campaign_apply", spec=auto, op_id="campaign.plan:e2e-auto"))["result"]
        loosened = await agent.refused(
            "campaign_apply",
            spec=auto,
            dry_run=False,
            plan_id=auto_plan["id"],
            op_id="campaign.apply:e2e-auto",
        )
        assert loosened["rule"] == "core.principal.human_only"
        assert "confirm +e2e_confirm_completed" in loosened["message"]
        assert owner.trial_list(campaign="e2e-auto") == []

        # a campaign bound to the test's placement policy, applied before the worker runs
        await agent.call(
            "controller_acquire", campaign="e2e-placement", op_id="controller.acquire:e2e-placement"
        )
        await apply(agent, spec("e2e-placement", policies={"placement": ["e2e_zone_nowhere"]}))
        (placed,) = owner.trial_list(campaign="e2e-placement")

        # ---------------------------------------------------------------- 3. worker commits k=2
        code = await asyncio.to_thread(run_one_worker, cfg, nacrad.url, worker_token, max_trials=2)
        assert code == 0
        (host,) = owner.host_list()
        assert host.name == "e2e-host" and host.facts is not None
        trials = owner.trial_list(campaign="e2e-pass")
        assert {t.state for t in trials} == {TrialState.COMMITTED}
        for trial in trials:
            assert trial.host == host.id and trial.attempt == 1
            assert trial.verdict is Verdict.GENUINE_PASS and trial.reward == 1.0  # confirmed by policy
            assert trial.outcome is not None and trial.outcome.metrics["token_visible"] is False
            assert trial.bundle is not None
            root = cfg.store_tiers()[0].options["root"]
            assert (Path(root) / bundle_key(trial.id, 1)).is_file()
            assert (Path(root) / index_key(trial.id, 1)).is_file()
        ids = {t.id for t in trials}
        leased = events_of(owner, ["trial.leased"])
        assert {e.subject for e in leased} == ids and {e.data["host"] for e in leased} == {host.id}
        assert {e.subject for e in events_of(owner, ["trial.committed"])} == ids

        first = sorted(ids)[0]
        chunk = await agent.call("rollout_read", trial=first, path="output/answer.txt")
        assert chunk["untrusted"] is True and chunk["eof"] is True
        assert chunk["data"] == f"hello from {first} attempt 1\n"
        assert chunk["next_offset"] == len(chunk["data"].encode())
        outcome = json.loads((await agent.call("rollout_read", trial=first, path="result.json"))["data"])
        assert outcome["status"] == "completed" and outcome["reward"] == 1.0
        members = {e.path for e in owner.rollout_list(first)}
        assert {"trial.json", "facts.json", "result.json", "output/trajectory.json"} <= members

        rows = (
            await agent.call(
                "results_query",
                sql="SELECT trial_id, arm, task, verdict, reward, state FROM trials "
                "WHERE campaign = 'e2e-pass' ORDER BY trial_id",
            )
        )["rows"]
        assert [r[0] for r in rows] == sorted(ids)
        assert all(r[1:] == ["model-a", TASK, "GENUINE_PASS", 1.0, "committed"] for r in rows)

        progress = (await agent.call("brief", budget_tokens=4000))["progress"]
        assert progress["e2e-pass"]["states"].get("committed") == 2

        # ---------------------------------------------------------------- 4. placement policy
        assert owner.trial_get(placed.id).state is TrialState.QUEUED  # the worker never took it
        explained = await agent.call("explain_placement", trial=placed.id)
        (here,) = [h for h in explained["hosts"] if h["host"] == host.id]
        assert here["eligible"] is False and "e2e_zone_nowhere" in here["violated"]
        assert explained["would_choose"] is None
        with HttpControlClient(nacrad.url, worker_token) as api:
            assert api.lease_trial(host.id, timeout_s=0.3) is None
            facts = HostFacts.model_validate(host.facts.model_dump())
            other = api.register_host(
                facts.model_copy(update={"name": "e2e-host-b"}),
                "host.register:e2e-host-b",
                labels={"zone": "nowhere"},
            ).result
        explained = await agent.call("explain_placement", trial=placed.id)
        by_host = {h["host"]: h for h in explained["hosts"]}
        assert by_host[other.id]["eligible"] is True and explained["would_choose"] == other.id

        # ---------------------------------------------------------------- 5. leaked credential
        await agent.call("controller_acquire", campaign="e2e-leak", op_id="controller.acquire:e2e-leak")
        await apply(agent, spec("e2e-leak", env={"E2E_MODE": "leak"}, accounts=["e2e-key"]))
        (leaky,) = owner.trial_list(campaign="e2e-leak")
        code = await asyncio.to_thread(run_one_worker, cfg, nacrad.url, worker_token, max_trials=1)
        assert code == 0
        leaky = owner.trial_get(leaky.id)
        assert leaky.state is TrialState.QUARANTINED and leaky.bundle is None and leaky.reward is None
        assert leaky.account == "e2e-key"
        (event,) = [e for e in events_of(owner, ["trial.quarantined"]) if e.subject == leaky.id]
        assert any("canary:" in rule for rule in event.data["rules"])
        try:
            await agent.call("rollout_read", trial=leaky.id, path="result.json")
        except ToolError as exc:
            assert exc.error["code"] == "not_found"
        else:  # pragma: no cover - a quarantined trial has no readable bundle
            raise AssertionError("a quarantined bundle was readable")
        quarantine = cfg.worker.work_dir / "quarantine" / leaky.id / "a1"
        assert quarantine.is_dir() and (quarantine.stat().st_mode & 0o077) == 0
        # the value stayed on the worker: nothing in the home (db, store, catalog, events) contains it
        assert files_containing(cfg.home, FAKE_KEY.encode()) == []
        assert FAKE_KEY not in json.dumps([e.model_dump(mode="json") for e in events_of(owner, [])])

        rows = (
            await agent.call(
                "results_query",
                sql="SELECT verdict, reward FROM trials WHERE reward IS NOT NULL OR verdict = 'INFRA'",
            )
        )["rows"]
        assert rows and all(r[0].startswith("GENUINE_") for r in rows)  # rewards only on GENUINE_*

    # -------------------------------------------------------------------- 6. restart
    assert nacrad.daemon.plane.events.verify_chain() == nacrad.daemon.plane.events.head_seq()
    nacrad.daemon.shutdown()
    restarted = cfg.model_copy(update={"server": cfg.server.model_copy(update={"port": free_port()})})
    nacrad.daemon = Daemon(restarted, sweep_interval_s=0.2)
    nacrad.daemon.start_background()
    owner = nacrad.client()
    assert {e.data.get("restart") for e in events_of(owner, ["system.started"])} == {False, True}
    parsed = CampaignSpec.model_validate(pass_spec)
    again = owner.campaign_apply(parsed, op_id="campaign.plan:after-restart")
    assert again.result.create == [] and again.result.keep == 2
    apply_op = make_op_id("campaign.apply", "e2e-pass", plan["id"])
    # the agent session that applied the plan replays its result after the restart ...
    replayed = nacrad.client(agent_token, session=session, harness=HARNESS).campaign_apply(
        parsed, op_id=apply_op, dry_run=False, plan_id=plan["id"]
    )
    assert replayed.replayed is True
    # ... while the same op_id from another session of the user is refused, never handed that result
    with pytest.raises(OpIdReused):
        owner.campaign_apply(parsed, op_id=apply_op, dry_run=False, plan_id=plan["id"])
    assert len(owner.trial_list(campaign="e2e-pass")) == 2
    assert {t.state for t in owner.trial_list(campaign="e2e-pass")} == {TrialState.COMMITTED}
    try:
        owner.rollout_read(leaky.id, "result.json")
    except NotFound:
        pass
    else:  # pragma: no cover
        raise AssertionError("a quarantined bundle was readable after the restart")
