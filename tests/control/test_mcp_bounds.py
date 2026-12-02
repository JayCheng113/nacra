"""MCP result bounds against the real control service: a k=1500 campaign stays usable over MCP."""

from __future__ import annotations

import json

import pytest
import yaml
from control_fakes import ALICE, ALICE_AGENT, WORKER, Env, spec
from mcp import Client

from nacra.core.config import LimitConfig
from nacra.core.models import CampaignSpec
from nacra.mcp import build_server, static_provider

CAP = LimitConfig().mcp_result_max_bytes


async def test_a_big_campaign_over_mcp_stays_under_the_cap(env: Env) -> None:
    env.task("t1")
    big = spec("big", k=1500).model_dump(mode="json")
    env.control("big", ALICE_AGENT)
    async with Client(build_server(static_provider(env.api(ALICE_AGENT)))) as client:
        dry = await client.call_tool(
            "campaign_apply", {"spec": yaml.safe_dump(big), "op_id": "campaign.plan:big"}
        )
        plan = dry.structured_content["result"]
        assert not dry.is_error and plan["create_total"] == 1500 and len(plan["create"]) == 100
        applied = await client.call_tool(
            "campaign_apply", {"plan_id": plan["id"], "dry_run": False, "op_id": "campaign.apply:big"}
        )
        assert not applied.is_error, applied.structured_content
        assert len(applied.content[0].text.encode()) < CAP

        # the default loop: events_wait from 0 with no kinds reaches the head; campaign.applied is
        # shortened instead of exceeding the client's message limit
        seq, head, shortened = 0, env.plane.events.head_seq(), None
        for _ in range(50):
            if seq >= head:
                break
            result = await client.call_tool("events_wait", {"since_seq": seq, "timeout_s": 0})
            assert not result.is_error and len(result.content[0].text.encode()) < CAP
            page = result.structured_content
            for event in page["events"]:
                if event["kind"] == "campaign.applied":
                    shortened = event["data"]
            seq = page["next_seq"]
        assert seq == head
        assert shortened is not None and "trials" in shortened["_omitted"]["keys"]
        assert shortened["created"] == 1500 and shortened["_omitted"]["bytes"] > CAP

        # trial_list pages by bytes too: follow next_after to the end, every id exactly once
        seen: list[str] = []
        args = {"campaign": "big", "state": "queued", "limit": 2000}
        for _ in range(10):
            rows = await client.call_tool("trial_list", args)
            listed = rows.structured_content
            assert not rows.is_error and len(rows.content[0].text.encode()) < CAP
            assert json.loads(rows.content[0].text) == listed
            seen += [t["id"] for t in listed["trials"]]
            if not listed["truncated"]:
                break
            args = {**args, "after": listed["next_after"]}
        assert len(seen) == len(set(seen)) == 1500
        api = env.api(ALICE_AGENT)
        first = api.trial_list(campaign="big", limit=2000)  # the server caps a page (limits.trial_page_max)
        every = first + api.trial_list(campaign="big", limit=2000, after=first[-1].id)
        assert len(first) == env.plane.config.limits.trial_page_max
        assert seen == [t.id for t in every]


def test_trial_list_after_continues_in_creation_order(env: Env) -> None:
    import pytest

    from nacra.core.errors import InvalidRequest

    env.task("t1")
    env.apply(spec("paged", k=5))
    api = env.api(ALICE_AGENT)
    every = [t.id for t in api.trial_list(campaign="paged")]
    first = api.trial_list(campaign="paged", limit=2)
    rest = api.trial_list(campaign="paged", after=first[-1].id)
    assert [t.id for t in first + rest] == every and len(every) == 5
    with pytest.raises(InvalidRequest) as err:  # an unknown cursor
        api.trial_list(after="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C")
    assert err.value.details["field"] == "after"


async def test_trial_retry_is_listed_and_requeues_a_failed_trial(env: Env) -> None:
    """brief's failed item names trial_retry, and an MCP agent can act on it."""
    env.task("t1")
    host = env.host()
    env.apply(spec("retry", k=1, max_attempts=1))
    leased = env.lease(host)
    assert leased is not None
    env.clock.advance(1)  # its worker started it (a lease never renewed lapses uncounted) ...
    env.api(WORKER).heartbeat(leased.trial.id, leased.lease.id, leased.lease.epoch)
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)  # ... and then went away
    env.plane.sweep()  # the lease lapsed on the only attempt: the trial failed
    (failed,) = env.plane.repo.trials(campaign="retry")
    assert failed.state.value == "failed"
    (item,) = [a for a in env.api(ALICE_AGENT).brief().attention if a.kind == "failed"]
    assert "trial_retry (CLI: nacra trials retry" in item.summary
    env.control("retry", ALICE_AGENT)
    async with Client(build_server(static_provider(env.api(ALICE_AGENT)))) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert tools["trial_retry"].annotations.read_only_hint is False
        assert "op_id" in tools["trial_retry"].input_schema["required"]
        args = {"ids": [failed.id], "reason": "restarted the worker", "op_id": "trial.retry:r1"}
        result = await client.call_tool("trial_retry", args)
        assert not result.is_error, result.structured_content
        assert result.structured_content["result"] == [failed.id]
    again = env.plane.repo.require_trial(failed.id)
    assert again.state.value == "queued" and again.attempt == 2


async def test_task_get_with_many_trials_fits_the_cap_and_keeps_stale(env: Env, monkeypatch) -> None:
    monkeypatch.setattr("nacra.control.service.TASK_EVIDENCE_MAX", 100)  # the server's evidence cap
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.task("t1", **{"agent.py": "print('v1')\n"})
    host = env.host()
    env.apply_as_human(spec(k=120, policies={"confirm": ["confirm_completed"]}))
    committed = [env.commit(env.lease(host)).id for _ in range(120)]
    builder = env.api(ALICE)
    ws = builder.workspace_open("t1", env.op()).result
    (env.plane.config.workspaces_dir / ws.id / "agent.py").write_text("print('v2')\n")
    edit = builder.workspace_commit(ws.id, "new program", ws.base_commit, env.op()).result
    assert len(edit.invalidated) == 120

    detail = env.api(ALICE_AGENT).task_get("t1")  # the service caps evidence, never stale
    assert len(detail.evidence) == 100 and detail.evidence_total == 120 and detail.truncated
    assert detail.stale == committed

    small = LimitConfig(mcp_result_max_bytes=16 * 1024)
    async with Client(build_server(static_provider(env.api(ALICE_AGENT)), limits=small)) as client:
        result = await client.call_tool("task_get", {"task": "t1"})
        assert not result.is_error, result.structured_content
        assert len(result.content[0].text.encode()) < small.mcp_result_max_bytes
        view = result.structured_content
        assert view["stale"] == committed and view["stale_total"] == 120 and not view["stale_truncated"]
        assert 0 < len(view["evidence"]) < 100 and view["evidence_total"] == 120 and view["truncated"]
        assert "trial_list" in view["hint"]
        oracle = await client.call_tool("task_get", {"task": "t1", "kind": "oracle", "stale_only": True})
        assert oracle.structured_content["evidence"] == [] and oracle.structured_content["truncated"]


async def test_an_oversized_object_spec_is_refused(env: Env) -> None:
    from nacra.core.api import CAMPAIGN_SPEC_MAX_CHARS
    from nacra.core.errors import InvalidRequest

    env.task("t1")
    big = spec("huge", k=1).model_dump(mode="json", exclude_defaults=True)
    big["arms"][0]["env"] = {f"SETTING_{n}": "v" * 1000 for n in range(300)}  # about 310k characters
    async with Client(build_server(static_provider(env.api(ALICE_AGENT)))) as client:
        refused = await client.call_tool("campaign_apply", {"spec": big, "op_id": "campaign.plan:huge"})
        assert refused.is_error
        error = refused.structured_content["error"]
        assert error["max_chars"] == CAMPAIGN_SPEC_MAX_CHARS and "task files" in error["fix"]
        assert "campaign.planned" not in env.events(["campaign."])
    with pytest.raises(InvalidRequest) as err:  # the HTTP API applies the same bound to the model
        env.api(ALICE_AGENT).campaign_apply(CampaignSpec.model_validate(big), env.op("campaign.plan"))
    assert err.value.details["max_chars"] == CAMPAIGN_SPEC_MAX_CHARS
    fine = spec("huge", k=1)  # a spec under the bound still plans
    assert env.api(ALICE_AGENT).campaign_apply(fine, env.op("campaign.plan")).result.create
