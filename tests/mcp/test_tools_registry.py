"""The MCP server exposes exactly MCP_TOOLS, with honest annotations and op_id on every mutation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from mcp import Client

from nacra.core.api import MCP_TOOLS
from nacra.core.models import Role
from nacra.mcp import INSTRUCTIONS, build_server, static_provider
from nacra.mcp.server import slim_output_schema
from nacra.mcp.views import PlanView

ROOT = Path(__file__).resolve().parents[2]

NEVER_EXPOSED = {
    "decision_ratify",
    "verdict_ratify",
    "plan_approve",
    "pause",
    "resume",
    "account_put",
    "user_create",
    "token_create",
    "token_revoke",
    "task_import",
    "policy_put",
}


async def _tools(control):
    """Every tool, as tools/list shows them to an owner (a caller sees only its role's tools)."""
    owner = type(control)(control.plane, control.principal.model_copy(update={"role": Role.OWNER}))
    async with Client(build_server(static_provider(owner))) as client:
        return (await client.list_tools()).tools


async def test_exactly_the_v01_tools(control) -> None:
    tools = await _tools(control)
    assert [t.name for t in tools] == [t.name for t in MCP_TOOLS]
    assert len(tools) == 22
    names = {t.name for t in tools}
    assert not names & NEVER_EXPOSED
    assert not any(
        word in name for name in names for word in ("shell", "exec", "ssh", "run_command", "ratify")
    )


async def test_annotations_come_from_the_table(control) -> None:
    spec = {t.name: t for t in MCP_TOOLS}
    for tool in await _tools(control):
        a = tool.annotations
        assert a is not None
        s = spec[tool.name]
        assert (a.read_only_hint, a.destructive_hint, a.idempotent_hint) == (
            s.read_only,
            s.destructive,
            s.idempotent,
        )
        assert a.open_world_hint is False
        assert a.title and tool.title
        assert tool.description.startswith(s.summary)


async def test_every_mutation_requires_op_id_and_reads_take_none(control) -> None:
    spec = {t.name: t for t in MCP_TOOLS}
    for tool in await _tools(control):
        props = tool.input_schema["properties"]
        required = set(tool.input_schema.get("required", []))
        if spec[tool.name].read_only:
            assert "op_id" not in props, tool.name
        else:
            assert "op_id" in required, tool.name
            assert "intent" in props["op_id"]["description"]


async def test_outputs_are_structured(control) -> None:
    tools = {t.name: t for t in await _tools(control)}
    for tool in tools.values():
        assert tool.output_schema is not None, tool.name
    rollout = tools["rollout_read"].output_schema
    assert rollout["properties"]["untrusted"]["const"] is True
    assert "result" in tools["trial_cancel"].output_schema["properties"]


async def test_schema_caps(control) -> None:
    tools = {t.name: t.input_schema["properties"] for t in await _tools(control)}
    assert tools["events_wait"]["timeout_s"]["maximum"] == 55
    assert tools["events_wait"]["timeout_s"]["default"] == 30
    assert tools["rollout_read"]["limit"]["maximum"] == 65536
    assert tools["brief"]["budget_tokens"]["default"] == 2000
    max_rows = tools["results_query"]["max_rows"]["anyOf"][0]
    assert max_rows["maximum"] == 2000
    assert tools["campaign_apply"]["dry_run"]["default"] is True
    verdicts = json.dumps(tools["verdict_propose"]["verdict"])
    assert "Verdict" in verdicts


async def test_unknown_and_forbidden_tools_are_refused(control, plane) -> None:
    async with Client(build_server(static_provider(control))) as client:
        for name in ("decision_ratify", "verdict_ratify", "pause"):
            result = await client.call_tool(name, {"decision": "D-1", "op_id": "x:y"})
            assert result.is_error
    assert plane.calls == []


def test_instructions_teach_the_protocol() -> None:
    for phrase in ("brief", "events_wait", "op_id", "workspace", "policy_denied", "untrusted"):
        assert phrase in INSTRUCTIONS


def test_instructions_list_cursor_keyed_tools() -> None:
    """Rule 3 of the server instructions names every tool whose op_id AGENTS.md says must hash the
    cursor (results that stop holding)."""
    part1 = (ROOT / "AGENTS.md").read_text().split("## Part 2")[0]
    listed = part1.split("Requests whose result can stop holding (", 1)[1].split(")", 1)[0]
    keyed = re.findall(r"`([a-z_]+)`", listed)
    assert "trial_retry" in keyed and "journal_append" in keyed and len(keyed) >= 8  # R5 C08
    rule3 = INSTRUCTIONS.split("\n3. ", 1)[1].split("\n4. ", 1)[0]
    assert [t for t in keyed if t not in rule3] == []


async def test_workspace_descriptions_say_markers_are_committed(control) -> None:
    tools = {t.name: t for t in await _tools(control)}
    assert "committed as they are, with a warning" in tools["workspace_commit"].description
    assert "does not refuse markers" in tools["workspace_rebase"].description
    assert "with a warning" in INSTRUCTIONS.split("\n4. ", 1)[1].split("\n5. ", 1)[0]


async def test_workspace_descriptions_name_the_store_s_workspace_conflicts(control) -> None:
    """Each workspace_* conflict the task store raises (workspace_moved, workspace_changed) is named
    by the workspace_commit or workspace_rebase description, so an agent knows what it means."""
    from nacra.tasks import store

    raised = set(re.findall(r"\b(workspace_[a-z]+)=\{", Path(store.__file__).read_text()))
    assert {"workspace_moved", "workspace_changed"} <= raised
    tools = {t.name: t for t in await _tools(control)}
    described = tools["workspace_commit"].description + tools["workspace_rebase"].description
    assert sorted(k for k in raised if k not in described) == []


async def test_new_tools_have_honest_annotations(control) -> None:
    tools = {t.name: t.annotations for t in await _tools(control)}
    for name in ("task_list", "policy_list", "trial_list", "rollout_search"):
        assert tools[name].read_only_hint is True, name
    for name in ("controller_release", "journal_append"):
        assert tools[name].read_only_hint is False and tools[name].destructive_hint is False, name
    assert tools["workspace_close"].destructive_hint is True  # uncommitted edits are dropped


async def test_rollout_read_documents_next_offset(control) -> None:
    tool = {t.name: t for t in await _tools(control)}["rollout_read"]
    assert "offset=next_offset" in tool.description and "bytes, not characters" in tool.description
    assert "offset +=" not in tool.description
    props = tool.output_schema["properties"]
    assert "BYTES" in props["next_offset"]["description"]
    assert "base64" in props["encoding"]["description"]
    assert props["eof"]["description"]


async def test_campaign_apply_describes_the_spec(control) -> None:
    tool = {t.name: t for t in await _tools(control)}["campaign_apply"]
    text = tool.description
    for phrase in ("tasks {names, labels", "expr", "harness {kind: command, command", "arms", "policies"):
        assert phrase in text, phrase
    assert "op_id" in tool.input_schema["required"]
    assert "spec" not in tool.input_schema.get("required", [])  # plan_id alone applies a stored plan


async def test_tool_list_stays_small(control) -> None:
    """Context cost: the whole tools/list result, as an agent's client receives it."""
    tools = await _tools(control)
    size = sum(
        len(json.dumps(t.model_dump(mode="json", by_alias=True, exclude_none=True), separators=(",", ":")))
        for t in tools
    )
    # about 46.1k for the 22 tools (R5: +1.1k, the untrusted markers and texts; R6: +0.6k,
    # explain_placement's untrusted hosts, events_wait's truncated pages, the linger_s, supersedes and
    # policy_list untrusted texts; R11: +0.02k, results_query's sql names DESCRIBE <view>)
    assert size < 46_500, size
    # campaign_apply (the spec grammar and who may change what) is the one above 1100
    assert all(len(t.description) < (1300 if t.name == "campaign_apply" else 1100) for t in tools)
    assert not any("$defs" in json.dumps(t.output_schema) for t in tools)
    assert not any('"title"' in json.dumps(t.input_schema["properties"]) for t in tools)


async def test_descriptions_name_lease_ttl_membership_and_guarded_bindings(control) -> None:
    """R4-MCP-15: rules an agent otherwise meets only as refusals are in the tool descriptions: the
    controller lease's TTL and what renews it, who changes members and guarded bindings, membership
    for proposals and campaign journals, decision scope, and what trial rows and 'trial.' leave out."""
    tools = {t.name: t.description for t in await _tools(control)}
    acquire = tools["controller_acquire"]
    assert "ttl_s" in acquire and "renew" in acquire and "trial_retry" in acquire
    assert "members" in tools["campaign_apply"] and "core.principal.human_only" in tools["campaign_apply"]
    assert "confirm" in tools["campaign_apply"].split("human_only", 1)[0].rsplit(". ", 1)[-1]
    propose = tools["verdict_propose"]
    assert "member" in propose and "core.campaign.owner" in propose and "auditors" in propose
    assert "its members" in tools["journal_append"]
    assert "only for trials in that scope" in tools["decision_propose"]
    assert "open proposals are not in them" in tools["trial_list"]
    assert "trial.phase" in tools["events_wait"]


async def test_descriptions_follow_round_4_behaviour(control) -> None:
    """Round-4 follow-ups: what an agent meets as a refusal or a result field is in the descriptions:
    guarded params and budget and human_only plans (C02, C37), the verdicts columns (C15, C18),
    decision scopes and links (C43), unmerged rebase paths (C03), landed commits (C41), and the
    session in op_ids (C21)."""
    from nacra.mcp import INSTRUCTIONS

    tools = {t.name: t.description for t in await _tools(control)}
    apply = tools["campaign_apply"]
    assert "params or budget" in apply and "human_only" in apply.split("params or budget", 1)[1]
    query = tools["results_query"]
    assert "contradicts_outcome" in query and "kind: proposal|ratified" in query
    assert "trials.verdict and trials.reward" in query
    decision = tools["decision_propose"]
    assert "of an applied campaign" in decision and "of an existing task" in decision
    assert "must exist" in decision
    assert "`unmerged`" in tools["workspace_rebase"] and "keep your version" in tools["workspace_rebase"]
    assert "already_landed=true" in tools["workspace_commit"]
    rule3 = INSTRUCTIONS.split("\n3. ", 1)[1].split("\n4. ", 1)[0]
    assert "agent session" in rule3 and "other_session" in rule3
    assert "`unmerged`" in INSTRUCTIONS.split("\n4. ", 1)[1].split("\n5. ", 1)[0]


async def test_a_nested_model_lists_its_fields_once_per_schema(control) -> None:
    tools = {t.name: t for t in await _tools(control)}
    brief = tools["brief"].output_schema["properties"]
    assert "properties" in brief["my_leases"]["items"]
    assert "properties" not in brief["others_leases"]["items"]
    assert "Fields as in my_leases." in brief["others_leases"]["items"]["description"]
    assert "Fields as in my_work." in brief["others_work"]["items"]["description"]
    verdict = tools["verdict_propose"].input_schema["$defs"]["Verdict"]
    assert "description" not in verdict and "GENUINE_PASS" in verdict["enum"]  # the enum docstring


def test_slim_output_schemas_accept_what_the_models_accept() -> None:
    import jsonschema

    full = PlanView.model_json_schema(mode="serialization")
    slim = slim_output_schema(full)
    assert set(slim["properties"]) == set(full["properties"])
    assert slim["properties"]["create"]["type"] == "array"
    assert "properties" in slim["properties"]["create"]["items"]  # one level into list items
    sample = {
        "id": "pl_1",
        "campaign": "c",
        "spec_hash": "blake3:" + "0" * 64,
        "create": [
            {"arm": "a", "task": "t", "task_version": "a" * 40, "kind": "agent", "index": 0, "key": "k"}
        ],
        "cancel": [],
        "keep": 0,
        "approval": "controller",
        "approval_policies": [],
        "warnings": [],
        "created_at": "2026-01-01T00:00:00Z",
        "expires_at": "2026-01-01T00:10:00Z",
        "created_by": {"user": "alice", "role": "controller"},
        "applied": False,
        "approved_by": None,
        "create_total": 1,
        "cancel_total": 0,
        "create_by_arm": {"a": 1},
        "lists_truncated": False,
    }
    jsonschema.validate(sample, slim)


def test_agents_md_names_only_real_tools() -> None:
    """Every control-plane operation AGENTS.md (Part 1), the server instructions and the brief hints
    tell an MCP agent to call is an MCP tool."""
    import inspect

    from nacra.control import brief
    from nacra.core.interfaces import ControlAPI

    operations = {n for n, _ in inspect.getmembers(ControlAPI, inspect.isfunction) if not n.startswith("_")}
    tools = {t.name for t in MCP_TOOLS}
    part1 = (ROOT / "AGENTS.md").read_text().split("## Part 2")[0]
    hints = inspect.getsource(brief)
    for text in (part1, INSTRUCTIONS, hints):
        named = set(re.findall(r"\b([a-z]+_[a-z_]+)\b", text)) & operations
        assert named <= tools, sorted(named - tools)
    for name in ("journal_append", "controller_release", "workspace_close", "trial_list"):
        assert name in part1, name


async def test_tool_schemas_have_no_rst_markup(control) -> None:
    """Schema descriptions come from docstrings: no Sphinx roles or double-backtick literals reach
    the agent, and op_id is described once, briefly (the server instructions have the rules)."""
    for tool in await _tools(control):
        text = json.dumps([tool.description, tool.input_schema, tool.output_schema])
        assert not re.search(r":[a-z]+:`|``", text), tool.name
    op_ids = {
        json.dumps(t.input_schema["properties"]["op_id"])
        for t in await _tools(control)
        if "op_id" in t.input_schema["properties"]
    }
    assert len(op_ids) == 1 and len(next(iter(op_ids))) < 200


async def test_results_query_description_names_every_view(control) -> None:
    from nacra.store.catalog import TABLES

    tools = {t.name: t for t in await _tools(control)}
    text = tools["results_query"].description
    for name, table in TABLES.items():
        assert f"{name} (" in text, name
        named = [c for c, _ in table.columns if re.search(rf"\b{c}\b", text)]
        assert len(named) >= min(5, len(table.columns)), (name, named)
    assert "outcome_reward" in text and "not the audited reward" in text
    assert "FROM files WHERE trial_id" in tools["rollout_read"].description
    assert "campaign_apply(plan_id=" in tools["events_wait"].description
    assert "ASCII" in tools["rollout_search"].description
