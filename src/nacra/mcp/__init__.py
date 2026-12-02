"""MCP server exposing ``nacra.core.api.MCP_TOOLS``.

Built on the official MCP Python SDK 2.x (``from mcp.server.mcpserver import MCPServer``; the class was
called FastMCP in 1.x). Owner: mcp+cli. Talks only to a ``ControlAPI``. Served at ``/mcp`` (streamable
HTTP) by nacrad and over stdio by ``nacra mcp``. Inside this package ``import mcp`` still resolves to
the SDK, because imports are absolute.

* :func:`build_server` -- the ``MCPServer`` with the tools of ``MCP_TOOLS`` (:mod:`nacra.mcp.tools`)
* :func:`create_http_app` / :class:`McpHttpApp` -- the bearer-authenticated streamable HTTP endpoint
  that nacrad mounts at ``/mcp``
* :func:`run_stdio` / :func:`serve_stdio` -- the stdio shim used by ``nacra mcp``
* :class:`Caller` / :class:`ApiProvider` -- how a tool call gets a principal-bound ``ControlAPI``
* :func:`format_hookup` -- connection snippets for Claude Code, Codex and Gemini CLI

Names are imported lazily, so ``nacra.mcp.shaping`` or ``nacra.mcp.hookup`` can be used (by the CLI)
without loading the MCP SDK.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nacra.mcp.caller import ApiProvider, Caller, caller_from_headers, static_provider
    from nacra.mcp.hookup import MCP_PATH, Hookup, format_hookup, hookup_snippets, mcp_url
    from nacra.mcp.http import (
        McpHttpApp,
        PrincipalBinder,
        create_http_app,
        plane_provider,
        transport_security_for,
    )
    from nacra.mcp.server import INSTRUCTIONS, SERVER_NAME, build_server
    from nacra.mcp.stdio import run_stdio, serve_stdio
    from nacra.mcp.tools import NacraTools

_EXPORTS: dict[str, str] = {
    "ApiProvider": "caller",
    "Caller": "caller",
    "caller_from_headers": "caller",
    "static_provider": "caller",
    "Hookup": "hookup",
    "format_hookup": "hookup",
    "hookup_snippets": "hookup",
    "mcp_url": "hookup",
    "MCP_PATH": "hookup",
    "McpHttpApp": "http",
    "PrincipalBinder": "http",
    "create_http_app": "http",
    "plane_provider": "http",
    "transport_security_for": "http",
    "INSTRUCTIONS": "server",
    "SERVER_NAME": "server",
    "build_server": "server",
    "run_stdio": "stdio",
    "serve_stdio": "stdio",
    "NacraTools": "tools",
}

__all__ = [
    "INSTRUCTIONS",
    "MCP_PATH",
    "SERVER_NAME",
    "ApiProvider",
    "Caller",
    "Hookup",
    "McpHttpApp",
    "NacraTools",
    "PrincipalBinder",
    "build_server",
    "caller_from_headers",
    "create_http_app",
    "format_hookup",
    "hookup_snippets",
    "mcp_url",
    "plane_provider",
    "run_stdio",
    "serve_stdio",
    "static_provider",
    "transport_security_for",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'nacra.mcp' has no attribute {name!r}")
    value = getattr(importlib.import_module(f"nacra.mcp.{module}"), name)
    globals()[name] = value
    return value
