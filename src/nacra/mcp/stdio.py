"""The ``nacra mcp`` stdio shim: an MCP server on stdin/stdout that forwards to one ``ControlAPI``.

The CLI builds that ``ControlAPI`` as an ``HttpControlClient`` for ``NACRA_URL`` with the agent's
sub-token from ``NACRA_TOKEN`` or ``--token-file`` (a token that is not a sub-token is refused unless
``--allow-human-token``) and the agent session ``--session`` / ``NACRA_SESSION`` names, or else the
token's own session (``ses_<ULID of the token>``), so a harness restarted with the same token is the
same agent. Nothing but MCP messages may be written to stdout; the SDK diverts stray writes and logs to
stderr while serving.
"""

from __future__ import annotations

import anyio

from nacra.core.config import LimitConfig
from nacra.core.interfaces import ControlAPI
from nacra.mcp.caller import static_provider
from nacra.mcp.server import build_server

__all__ = ["run_stdio", "serve_stdio"]


async def serve_stdio(api: ControlAPI, *, limits: LimitConfig | None = None) -> None:
    """Serve the Nacra tools over this process's stdin/stdout until stdin closes."""
    server = build_server(static_provider(api), limits=limits)
    await server.run_stdio_async()


def run_stdio(api: ControlAPI, *, limits: LimitConfig | None = None) -> None:
    """Blocking form of :func:`serve_stdio`."""
    anyio.run(lambda: serve_stdio(api, limits=limits))
