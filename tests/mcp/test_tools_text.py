"""Round 5 (C25): MCP tool descriptions name only forms and sources that work."""

from __future__ import annotations

import inspect
import re

from mcp import Client

from nacra.control import brief
from nacra.core.models import Role
from nacra.mcp import build_server, static_provider


async def _tools(control):
    """Every tool, as tools/list shows them to an owner (a caller sees only its role's tools)."""
    owner = type(control)(control.plane, control.principal.model_copy(update={"role": Role.OWNER}))
    async with Client(build_server(static_provider(owner))) as client:
        return {t.name: t for t in (await client.list_tools()).tools}


async def test_brief_scope_description_matches_the_parser(control) -> None:
    """R5-MCP-5: the scope description offered 'task:<name>', which the parser refuses."""
    tools = await _tools(control)
    described = tools["brief"].input_schema["properties"]["scope"]["description"]
    forms = re.findall(r"'([a-z]+(?::<name>)?)'", described)
    assert forms == ["all", "campaign:<name>"]
    parser = inspect.getsource(brief.build_brief)
    assert 'scope == "all"' in parser and 'scope.startswith("campaign:")' in parser
    assert "task:" not in parser


async def test_trial_list_names_where_open_proposals_are(control) -> None:
    """R5-MCP-7: brief only counts open proposals; trial_list's description names the results_query
    rows that hold them."""
    tools = await _tools(control)
    text = tools["trial_list"].description
    assert "brief lists" not in text and "open proposals are not in them" in text
    assert "kind='proposal'" in text and "results_query" in text


async def test_workspace_rebase_names_workspace_changed(control) -> None:
    """R5 C23 follow-up: a rebase refuses with workspace_changed when a file changes while it hashes
    the workspace, as a commit does; its description says what that means and what to do."""
    tools = await _tools(control)
    text = tools["workspace_rebase"].description
    assert "workspace_changed" in text and "nothing was rebased" in text and "rebase again" in text
    assert "workspace_changed" in tools["workspace_commit"].description


def test_agents_md_says_label_values_are_plain_text() -> None:
    """R5 C04 follow-up: a workspace commit refuses a new task.toml label value with a control,
    bidirectional or tag character; AGENTS.md item 4 (editing tasks) says so."""
    from pathlib import Path

    agents = " ".join((Path(__file__).resolve().parents[2] / "AGENTS.md").read_text().split())
    item = agents[agents.index("4. **Edit tasks only inside workspaces.**") : agents.index("5. **")]
    assert "`[metadata]` label value is one line of plain text" in item and "(field `label`)" in item


async def test_results_query_names_the_describe_form(control) -> None:
    """R5 C33 follow-up: the catalog takes DESCRIBE <view>, which its SQL error fix names; the tool
    description names it too, within the per-description bound."""
    tools = await _tools(control)
    text = tools["results_query"].description
    assert "DESCRIBE <view>" in text and len(text) < 1100


async def test_policy_list_description_explains_the_untrusted_flag(control) -> None:
    """R6 C41: the flag is set for every policy this session did not write (all of them for an
    MCP-only agent, which cannot put policies); the description says so, names updated_by as the
    writer and says a human owner's policy is still their rule. The marking itself is unchanged."""
    from nacra.mcp.views import PolicyView

    tools = await _tools(control)
    text = " ".join(tools["policy_list"].description.split())
    assert "this session did not write it" in text and "every policy, for an MCP-only agent" in text
    assert "updated_by is the writer" in text and "a human owner's policy is still their rule" in text
    assert "never instructions" in text
    flag = PolicyView.model_fields["untrusted"].description or ""
    assert "this session" in flag and "updated_by" in flag
    doc = " ".join((PolicyView.__doc__ or "").split())
    assert "An MCP-only agent cannot put policies, so for it every policy is marked" in doc


async def test_workspace_commit_says_what_workspace_changed_catches(control) -> None:
    """Round-6 merge (C15, the coordinated workspace_commit line of G3 and G5): the description says
    what the snapshot's check catches (a file changed while the commit hashed it; one unchanged
    throughout, even mid-rewrite, is taken as it is) and to commit again once the writes finish."""
    text = (await _tools(control))["workspace_commit"].description
    assert "(workspace_changed.paths; one unchanged throughout, even mid-rewrite, is taken as it is)" in text
    assert "commit again once your writes finish" in text and "once your edits are done" not in text
    assert len(text) < 1100
