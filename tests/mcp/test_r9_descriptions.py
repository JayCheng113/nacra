"""Round 9: tool descriptions name what a call needs (C16)."""

from __future__ import annotations

from mcp import Client

from nacra.core.models import Role
from nacra.mcp import build_server, static_provider

# Arguments every agent learns from the server instructions rather than from each description.
_TAUGHT_BY_INSTRUCTIONS = {"op_id"}


async def test_descriptions_name_every_required_argument(control) -> None:
    """R9-MCP-7: controller_release required campaign, lease_id and op_id, but its description named
    only lease_id, so an agent called it with lease_id alone. Every tool's description now names each
    required argument (op_id is taught once, by the server instructions)."""
    owner = type(control)(control.plane, control.principal.model_copy(update={"role": Role.OWNER}))
    async with Client(build_server(static_provider(owner))) as client:
        tools = (await client.list_tools()).tools
    missing = {
        tool.name: sorted(
            name
            for name in tool.input_schema.get("required", [])
            if name not in _TAUGHT_BY_INSTRUCTIONS and name not in (tool.description or "")
        )
        for tool in tools
    }
    assert {name: args for name, args in missing.items() if args} == {}


async def test_results_query_sql_argument_names_describe(control) -> None:
    """r11 C27: the ``sql`` argument said 'One SELECT/WITH statement.' while the tool and the server
    accept ``DESCRIBE <view>`` too; an agent reading the input schema alone never tried it."""
    async with Client(build_server(static_provider(control))) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    sql = tools["results_query"].input_schema["properties"]["sql"]["description"]
    assert "DESCRIBE <view>" in sql and "SELECT" in sql and "WITH" in sql
