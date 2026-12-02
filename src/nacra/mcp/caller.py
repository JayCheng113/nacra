"""Who is calling an MCP tool, and how the server gets a ``ControlAPI`` for that caller.

The MCP server never authenticates anyone itself and never builds a :class:`~nacra.core.models.Principal`.
It hands what the transport presented (bearer token, optional ``X-Nacra-Session`` /
``X-Nacra-Harness`` headers) to an :class:`ApiProvider`, which returns a ``ControlAPI`` bound to the
principal the control plane derives from it:

* inside ``nacrad`` (streamable HTTP at ``/mcp``) the provider binds the in-process control service to
  the token of each request;
* in the ``nacra mcp`` stdio shim the provider ignores the caller and returns the one
  ``HttpControlClient`` the shim was started with (token from ``NACRA_TOKEN``).

Agent sessions: an explicit ``X-Nacra-Session: ses_<ULID>`` header (``nacra mcp --session``) wins;
otherwise a call acts as its token's own session, ``ses_<ULID of the token id>``, whatever MCP
connection it arrives on. An agent that reconnects (a new ``Mcp-Session-Id``, a restarted harness) with
the same token is therefore the same session and keeps its leases, workspaces and op_id replays; two
agents need two sub-tokens (or two session ids of their own). A session id belongs to the first token
that presents it; the control plane refuses it with any other token (``core.session.token``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import SecretStr

from nacra.core.errors import InvalidRequest, Unauthorized
from nacra.core.ids import IdPrefix, parse_id
from nacra.core.interfaces import ControlAPI

__all__ = [
    "HARNESS_HEADER",
    "REQUEST_BINDING",
    "SESSION_HEADER",
    "ApiProvider",
    "Binding",
    "Caller",
    "bearer_token",
    "binding_of",
    "caller_from_headers",
    "static_provider",
]

SESSION_HEADER = "x-nacra-session"
HARNESS_HEADER = "x-nacra-harness"
_MAX_HARNESS = 64


@dataclass(frozen=True, slots=True)
class Caller:
    """What the transport presented for one tool call. ``repr`` never shows the token."""

    token: SecretStr | None = field(default=None, repr=False)
    session: str | None = None  # ses_<ULID>
    harness: str | None = None

    def secret_values(self) -> list[str]:
        """Secret strings that must never appear in tool output (the caller's own token)."""
        if self.token is None:
            return []
        value = self.token.get_secret_value()
        return [value] if value else []


class ApiProvider(Protocol):
    """Returns a ``ControlAPI`` bound to the principal of ``caller``.

    Raises ``Unauthorized`` for a missing, unknown or revoked token. Called on a worker thread. Over
    ``/mcp`` it is called once per HTTP request (which validates the token) and the result is reused
    by that request's role gate and tool call (see :class:`Binding`); without that binding (the stdio
    shim, tests) once per tool call. It must be thread-safe.
    """

    def __call__(self, caller: Caller) -> ControlAPI: ...


REQUEST_BINDING = "nacra.mcp.binding"
"""The ASGI scope key under which ``/mcp`` keeps the :class:`Binding` of a request it authenticated."""


@dataclass(frozen=True, slots=True)
class Binding:
    """What ``/mcp`` authenticated for one HTTP request: the caller its headers presented, the
    ``ControlAPI`` the provider bound to it, and that API's ``whoami``. The role gate and the tool
    call of the same request reuse it instead of authenticating the token again (r10 C06: up to six
    authentications and three thread hops per ``tools/call`` before)."""

    caller: Caller
    api: ControlAPI
    principal: Any


def binding_of(request: object, caller: Caller | None = None) -> Binding | None:
    """The :class:`Binding` the transport stored on ``request`` (a Starlette request, or ``None``),
    or ``None`` when there is none, or it was made for another caller than ``caller``."""
    scope = getattr(request, "scope", None)
    binding = scope.get(REQUEST_BINDING) if isinstance(scope, dict) else None
    if not isinstance(binding, Binding):
        return None
    if caller is not None and binding.caller != caller:
        return None
    return binding


def static_provider(api: ControlAPI) -> ApiProvider:
    """A provider that always returns ``api`` (the stdio shim and tests)."""

    def provide(caller: Caller) -> ControlAPI:
        return api

    return provide


def _header(headers: Mapping[str, str], name: str) -> str | None:
    value = headers.get(name)
    if value is None:
        value = next((v for k, v in headers.items() if k.lower() == name), None)
    value = value.strip() if value is not None else None
    return value or None


def bearer_token(headers: Mapping[str, str]) -> SecretStr | None:
    """The token of an ``Authorization: Bearer <token>`` header, or ``None`` if absent.

    Raises ``Unauthorized`` for an ``Authorization`` header that is not a bearer token.
    """
    raw = _header(headers, "authorization")
    if raw is None:
        return None
    scheme, _, token = raw.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise Unauthorized("expected 'Authorization: Bearer <token>'")
    return SecretStr(token)


def _session_header(headers: Mapping[str, str]) -> str | None:
    value = _header(headers, SESSION_HEADER)
    if value is None:
        return None
    try:
        prefix, _ = parse_id(value)
    except ValueError:
        prefix = None
    if prefix != IdPrefix.SESSION.value:
        raise InvalidRequest(
            "X-Nacra-Session must be a session id 'ses_<ULID>'",
            field="X-Nacra-Session",
            fix="omit the header (the token's own session is used), or send ses_ followed by a "
            "26-character ULID (nacra mcp --session)",
        )
    return value


def _harness_header(headers: Mapping[str, str]) -> str | None:
    value = _header(headers, HARNESS_HEADER)
    if value is not None and (len(value) > _MAX_HARNESS or not value.isprintable()):
        raise InvalidRequest(
            f"X-Nacra-Harness must be at most {_MAX_HARNESS} printable characters",
            field="X-Nacra-Harness",
            fix="omit the header (the token's harness is used), or send a short name such as 'claude-code'",
        )
    return value


def caller_from_headers(headers: Mapping[str, str] | None) -> Caller:
    """Build the :class:`Caller` from HTTP request headers (``None`` on stdio: an empty caller)."""
    if headers is None:
        return Caller()
    return Caller(
        token=bearer_token(headers), session=_session_header(headers), harness=_harness_header(headers)
    )
