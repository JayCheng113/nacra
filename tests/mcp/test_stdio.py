"""The stdio shim as a real subprocess speaking MCP on stdin/stdout."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from nacra.core.api import MCP_TOOLS
from nacra.core.models import Brief

SCRIPT = textwrap.dedent(
    """
    import sys
    from datetime import UTC, datetime

    from nacra.core.models import Brief
    from nacra.mcp.stdio import run_stdio


    class OneToolApi:
        def brief(self, scope="all", budget_tokens=2000):
            print("stray print must not corrupt the protocol")
            return Brief(scope=scope, cursor=42, generated_at=datetime(2026, 1, 1, tzinfo=UTC))


    run_stdio(OneToolApi())
    """
)


async def test_stdio_shim_serves_the_tools(tmp_path: Path) -> None:
    script = tmp_path / "shim.py"
    script.write_text(SCRIPT)
    params = StdioServerParameters(command=sys.executable, args=["-I", str(script)], cwd=str(tmp_path))
    async with Client(params, mode="legacy") as client:
        tools = await client.list_tools()
        result = await client.call_tool("brief", {"scope": "campaign:example"})
    assert len(tools.tools) == len(MCP_TOOLS)
    brief = Brief.model_validate(result.structured_content)
    assert (brief.scope, brief.cursor) == ("campaign:example", 42)
