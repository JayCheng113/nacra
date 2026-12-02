"""Turning control-plane results and errors into MCP tool results.

* Success: ``structured_content`` is the JSON form of the result model (``Brief``, ``Mutation[Plan]``,
  ...) and the text content is the same compact JSON, for clients that only read text (as the MCP
  specification recommends). In the text, unsafe characters inside strings (control characters,
  C1 controls, bidirectional controls: :func:`~nacra.core.text.json_safe`) are written as
  ``\\uXXXX`` escapes, as the CLI's ``--json`` writes them, so a client that shows the text shows
  what other principals wrote or a trial printed as escapes; the values (and the structured
  content) are the same. The tools shape every result to ``limits.mcp_result_max_bytes`` first
  (measured on the escaped text); a
  result that is still larger becomes an ``invalid`` error that says how to narrow the request, so no
  response outgrows a client's message limit.
* Failure: an MCP tool error (``is_error=True``) whose ``structured_content`` is the Nacra error wire
  form ``{"error": {"code", "message", ...details}}``, so an agent can act on ``rule`` / ``fix``.
  Unexpected exceptions become ``{"error": {"code": "internal"}}`` without their text.

Defense in depth for "no tool returns a secret": the caller's own bearer token is redacted from
anything we send back, should it ever show up in a result or an error message.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel

from nacra.core.errors import InvalidRequest, NacraError
from nacra.core.text import json_safe

__all__ = ["REDACTED", "error_result", "internal_error_result", "ok_result", "redact"]

REDACTED = "[redacted]"


def redact(text: str, secrets: Sequence[str]) -> str:
    for value in secrets:
        if value:
            text = text.replace(value, REDACTED)
    return text


def _payload(data: Any, secrets: Sequence[str]) -> tuple[str, Any]:
    """The text content (compact JSON, unsafe characters escaped) and the structured content."""
    text = json.dumps(data, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    if any(value and value in text for value in secrets):
        text = redact(text, secrets)
        data = json.loads(text)
    return json_safe(text), data


def ok_result(
    model: BaseModel, secrets: Sequence[str] = (), *, max_bytes: int | None = None
) -> CallToolResult:
    """A successful tool result carrying ``model`` as structured content (``max_bytes``: the cap)."""
    text, data = _payload(model.model_dump(mode="json", by_alias=True), secrets)
    size = len(text.encode("utf-8"))
    if max_bytes is not None and size > max_bytes:
        return error_result(
            InvalidRequest(
                f"the result ({size} bytes) is larger than the MCP result cap ({max_bytes} bytes)",
                size=size,
                max_bytes=max_bytes,
                fix="narrow the request where the tool allows it (filters, a smaller limit or max_rows, a "
                "narrower scope); an owner can raise limits.mcp_result_max_bytes",
            )
        )
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=data)


def error_result(err: NacraError, secrets: Sequence[str] = ()) -> CallToolResult:
    """A tool error whose structured content is the error wire form."""
    text, data = _payload({"error": err.to_dict()}, secrets)
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=data, is_error=True
    )


def internal_error_result() -> CallToolResult:
    """For an unexpected exception: nothing from the exception reaches the client."""
    return error_result(NacraError("internal error; the server log has the details"))
