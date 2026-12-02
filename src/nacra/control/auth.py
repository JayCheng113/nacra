"""Tokens, principals and role gates.

* A token is ``yhr_<43 url-safe chars>`` (256 random bits). Only its BLAKE3 digest is stored
  (:attr:`~nacra.core.models.TokenInfo.secret_hash`); the token itself is shown once.
* Tokens are issued per human user. An agent sub-token (``TokenInfo.parent`` set) always acts as an
  agent session: ``ses_<ULID of the token>`` unless the ``X-Nacra-Session`` header names another
  session. A human token that presents a session header becomes that agent session too (the MCP
  endpoint and the ``nacra mcp`` shim do this); headers can mark a call as agent-driven, never the
  reverse, and never change the user or the role. A session belongs to one token
  (:mod:`nacra.control.sessions`).
* Roles gate operations through :data:`ROLE_GATES` (built from ``nacra.core.api.ROUTES``). Some
  operations are additionally human-only (:data:`HUMAN_ONLY`): an agent session is refused with
  ``PolicyDenied(rule="core.principal.human_only")``. The control service adds the conditional
  human-only checks with the same rule: policy writes on ``control.human_only_policy_hooks`` or of a
  name ``policies.required`` lists (which a human who is not an owner may not write either:
  ``core.policy.required``), and revoking or listing any token but the caller's own.
  Together with the role gates this is the boundary on every route; the MCP tool list is only a
  convenience surface. :func:`check_gate` is pure (no I/O), so ``/v1`` runs it before reading a
  request's body too (``nacra.control.app``): a role that may not call a route never has its body
  read.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping

from pydantic import SecretStr

from nacra.core.api import ROUTES
from nacra.core.errors import Forbidden, InvalidRequest, PolicyDenied, Unauthorized
from nacra.core.ids import default_session_id, digest_bytes
from nacra.core.models import Principal, Role, TokenInfo, User
from nacra.core.types import HARNESS_PATTERN

__all__ = [
    "HUMAN_ONLY",
    "HUMAN_ONLY_CLI",
    "ROLE_GATES",
    "TOKEN_PREFIX",
    "check_gate",
    "check_human",
    "check_role",
    "generate_token",
    "hash_token",
    "holdable_roles",
    "principal_for",
    "public_token",
    "role_fix",
    "role_refusal",
]

TOKEN_PREFIX = "yhr_"  # noqa: S105 (a prefix, not a secret)
_SESSION_RE = re.compile(r"^ses_[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_HARNESS_RE = re.compile(HARNESS_PATTERN)

ROLE_GATES: Mapping[str, frozenset[Role]] = {route.handler: route.roles for route in ROUTES}
"""Roles allowed to call each ``ControlAPI``/``WorkerAPI`` method."""

HUMAN_ONLY: frozenset[str] = frozenset(
    {
        "verdict_ratify",
        "decision_ratify",
        "plan_approve",
        "pause",
        "resume",
        "account_put",
        "user_create",
        "token_create",
        "task_import",  # reads a directory of the control host; agents edit tasks in workspaces
        "policy_sync",  # reads policies/*.cel on the control host
    }
)
"""Operations an agent session may never perform, whatever its role."""

HUMAN_ONLY_CLI: Mapping[str, str] = {
    "verdict_ratify": "nacra verdict ratify",
    "decision_ratify": "nacra decision ratify",
    "plan_approve": "nacra approve",
    "pause": "nacra pause",
    "resume": "nacra resume",
    "account_put": "nacra account add",
    "user_create": "nacra user add",
    "token_create": "nacra token create",
    "task_import": "nacra task import",
    "policy_sync": "nacra policy sync",
}
"""The CLI command a human runs for each :data:`HUMAN_ONLY` operation (named in refusals)."""


def generate_token() -> SecretStr:
    return SecretStr(TOKEN_PREFIX + secrets.token_urlsafe(32))


def hash_token(token: str | SecretStr) -> str:
    raw = token.get_secret_value() if isinstance(token, SecretStr) else token
    return digest_bytes(raw.encode("utf-8"))


def public_token(info: TokenInfo) -> TokenInfo:
    """Token metadata as API outputs show it: without the token's digest."""
    return info.model_copy(update={"secret_hash": None})


def principal_for(
    info: TokenInfo, user: User, *, session: str | None = None, harness: str | None = None
) -> Principal:
    """The principal of a call made with ``info``'s token (after it was found valid)."""
    if user.disabled:
        raise Unauthorized("user is disabled")
    if info.role not in user.roles:
        raise Unauthorized("the token's role is no longer held by its user")
    if info.role is Role.WORKER:
        return Principal(user=info.user, role=info.role, token_id=info.id)
    # A malformed header is a bad request (422), on /v1 as on /mcp; only the token decides 401.
    if session is not None and not _SESSION_RE.fullmatch(session):
        raise InvalidRequest(
            "X-Nacra-Session must be a session id 'ses_<ULID>'",
            field="X-Nacra-Session",
            fix="omit the header (the token's own session is used) or send ses_ followed by a 26-character "
            "ULID",
        )
    if harness is not None and not _HARNESS_RE.fullmatch(harness):
        raise InvalidRequest(
            "X-Nacra-Harness must be a short name such as 'claude-code'", field="X-Nacra-Harness"
        )
    is_sub_token = info.parent is not None or info.agent is not None
    agent_session = session
    if agent_session is None and is_sub_token:
        agent_session = default_session_id(info.id)
    effective_harness = (harness or info.harness) if agent_session else None
    return Principal(
        user=info.user,
        role=info.role,
        agent_session=agent_session,
        harness=effective_harness,
        token_id=info.id,
    )


def _cli_of(handler: str) -> str:
    command = HUMAN_ONLY_CLI.get(handler)
    return f" (CLI: `{command}`)" if command else " (CLI)"


def role_fix(principal: Principal, handler: str, required: list[str]) -> str:
    """The ``fix`` of a role-gate refusal, for who is asking: an agent session on a
    :data:`HUMAN_ONLY` route is told that no agent can (never to have a sub-token minted with the
    role); a human (or a worker token) to use one of their own tokens with a required role; only an
    agent session on a route agents may call is told to ask for a sub-token with the role."""
    roles = sorted(required)
    if handler in HUMAN_ONLY:
        if principal.agent_session is not None:
            return (
                f"ask your user to run {handler} with their own token{_cli_of(handler)}; no agent "
                "session may, whatever its role, so a sub-token with another role does not help"
            )
        return (
            f"use one of your own tokens with one of the roles {roles} (`nacra token list` shows your "
            f"tokens and their roles; `nacra token create --role <role>` mints one if your user holds "
            f"the role) to run {handler}{_cli_of(handler)}, or ask a human who holds it; no agent "
            "session can, whatever its role"
        )
    if principal.agent_session is not None:
        return (
            f"use a token with one of the roles {roles}: your human mints an agent sub-token with "
            "`nacra token create --role <role> --agent <name>` (builder for task workspaces, "
            "controller for campaigns, auditor for verdict proposals)"
        )
    return (
        f"use one of your own tokens with one of the roles {roles} (`nacra token list` shows your "
        "tokens and their roles; `nacra token create --role <role>` mints one if your user holds the "
        "role), or ask a user who holds it"
    )


UNLISTED_ROLES: frozenset[Role] = frozenset({Role.SYSTEM, Role.DELIVERER})
"""Roles a refusal never tells a caller to use: ``system`` is never issued as a token, and
``deliverer`` is reserved (no v0.1 operation needs it)."""


def holdable_roles(allowed: frozenset[Role] | set[Role]) -> list[str]:
    """The roles of ``allowed`` a refusal names (sorted): those a user can hold and use, without
    :data:`UNLISTED_ROLES` (all of ``allowed`` if that would leave none)."""
    named = sorted(r.value for r in allowed if r not in UNLISTED_ROLES)
    return named or sorted(r.value for r in allowed)


def role_refusal(principal: Principal, handler: str, *, name: str | None = None) -> Forbidden:
    """The role gate's refusal of ``principal`` calling ``handler``; ``name`` is what the caller
    called when it is not the operation itself (an MCP tool, such as ``rollout_search`` for
    ``rollout_read``)."""
    required = holdable_roles(ROLE_GATES.get(handler, frozenset()))
    return Forbidden(
        f"role {principal.role.value!r} may not call {name or handler}",
        role=principal.role.value,
        required=required,
        fix=role_fix(principal, handler, required),
    )


def check_role(principal: Principal, handler: str) -> None:
    """Role gate (``Forbidden``), from the route table, with a fix for who is asking
    (:func:`role_fix`)."""
    allowed = ROLE_GATES.get(handler)
    if allowed is None:
        raise Forbidden(
            f"{handler} is not an API operation",
            role=principal.role.value,
            required=[],
            fix="call one of the operations of the API (docs/INTERFACES.md section 4)",
        )
    if principal.role is Role.SYSTEM:
        return
    if principal.role not in allowed:
        raise role_refusal(principal, handler)


def check_human(principal: Principal, handler: str) -> None:
    """Human-only gate: no agent session, and not a worker or the system."""
    if handler in HUMAN_ONLY and not principal.is_human:
        raise PolicyDenied(
            "core.principal.human_only",
            f"{handler} is reserved for a human: ask your user to run it with their own "
            f"token{_cli_of(handler)}; no agent session may, whatever its role",
            f"{handler} cannot be performed by an agent session",
        )


def check_gate(principal: Principal, handler: str) -> None:
    """Both gates of every route. An agent session meets the human-only gate first, so on a
    :data:`HUMAN_ONLY` route it hears the real reason (no agent may) instead of a role it should
    not ask for; everyone else meets the role gate first (a worker token on a human-only route is
    told which role it lacks)."""
    if principal.agent_session is not None:
        check_human(principal, handler)
    check_role(principal, handler)
    check_human(principal, handler)
