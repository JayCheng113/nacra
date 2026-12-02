"""Error types shared by every module.

Each error has a stable ``code`` and an HTTP status. Over HTTP an error travels as::

    {"error": {"code": "policy_denied", "message": "...", "rule": "...", "fix": "..."}}

and :func:`error_from_dict` turns that back into the same exception class on the client side, so
the CLI, the MCP server and the worker can handle ``PolicyDenied`` or ``LeaseLost`` the same way
whether they run in-process or over the network.

Every refusal says how to proceed in ``fix``: the raise site gives one where it knows better, and the
classes below (all but ``InvalidRequest``, whose sites always know what was wrong) fill in a default.
``NotFound``'s default depends on the kind of thing that was not found (:data:`NOT_FOUND_FIXES`, in
both forms: the MCP tool and the CLI command that list what exists); ``Conflict``'s generic default
is for optimistic-concurrency failures, so a conflict whose message names a specific remedy passes
its own ``fix``.

Error messages and details must never contain secret values.
"""

from __future__ import annotations

from typing import Any, ClassVar

__all__ = [
    "NOT_FOUND_FIXES",
    "CampaignControlled",
    "Conflict",
    "EmptyTokenVariable",
    "Forbidden",
    "InvalidConfig",
    "InvalidRequest",
    "LeaseLost",
    "NacraError",
    "NotFound",
    "OpIdReused",
    "Paused",
    "PolicyDenied",
    "RequestTimeout",
    "RequestTooLarge",
    "TokenSourceError",
    "Unauthorized",
    "Unavailable",
    "error_from_dict",
]


class NacraError(Exception):
    """Base class. ``details`` must be JSON-serializable and secret-free."""

    code: ClassVar[str] = "internal"
    http_status: ClassVar[int] = 500

    def __init__(self, message: str = "", **details: Any) -> None:
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details: dict[str, Any] = details

    def to_dict(self) -> dict[str, Any]:
        """Wire form (the value of the ``error`` key)."""
        return {"code": self.code, "message": self.message, **self.details}

    def __repr__(self) -> str:
        extra = ", ".join(f"{k}={v!r}" for k, v in self.details.items())
        return f"{type(self).__name__}({self.message!r}{', ' + extra if extra else ''})"


class InvalidRequest(NacraError, ValueError):
    """Malformed input: schema violation, bad op_id, unresolved policy file, etc."""

    code = "invalid"
    http_status = 422


class RequestTooLarge(InvalidRequest):
    """A request body larger than the server reads (``limits.request_max_bytes`` on ``/v1``), refused
    with HTTP 413 before it is read whole: ``max_bytes`` is the limit, ``size`` the announced
    ``Content-Length`` when there was one. Its wire code stays ``invalid``, so a client rebuilds it
    as :class:`InvalidRequest`."""

    http_status = 413


class RequestTimeout(NacraError):
    """A request body that stopped coming, answered with HTTP 408 (and ``Connection: close``) instead
    of being waited for: no bytes for ``limits.request_body_timeout_s`` (``idle_s``; ``/v1``, ``/mcp``
    and proxied upload ``PUT``s), or a JSON body not complete after ``limits.request_body_total_s``
    (``total_s``; ``/v1`` and ``/mcp``). ``limit`` names the setting that ended it, ``received`` the
    bytes read by then. Nothing was done with the request, so sending it again is safe (a mutation
    keeps its op_id)."""

    code = "timeout"
    http_status = 408

    def __init__(self, message: str = "", **details: Any) -> None:
        details.setdefault(
            "fix",
            "send the request again, from a client that sends the whole body without pausing; on a slow "
            "link ask the control host's owner to raise limits.request_body_timeout_s or "
            "limits.request_body_total_s",
        )
        super().__init__(message, **details)


class InvalidConfig(InvalidRequest):
    """``config.yaml`` (with the ``NACRA_*`` overrides) cannot be read or does not validate. The
    message is a first line naming the file, then one line per problem, ``<field>: <why>``
    (``worker.adapters: adapter 'mine': argv[4] is empty``). ``nacrad``, ``nacra serve``,
    ``nacra worker`` and every other command print it without a traceback and exit 2 (how the
    program was started: round 10, C35)."""


class TokenSourceError(InvalidRequest):
    """The token was given in a form no request can carry: a ``NACRA_TOKEN`` with a space, line
    feed or control character inside, or a token file that is empty or holds more than the token. A
    usage error (code ``usage``, the CLI and ``nacra worker`` exit 2), raised before any request is
    sent (by :mod:`nacra.core.config` and the HTTP client), so it never reads as an unreachable
    control plane to retry, and never sent over the wire. Neither the message nor the details hold
    the token."""

    code = "usage"


class EmptyTokenVariable(TokenSourceError):
    """A token variable (``NACRA_TOKEN``) that is set but empty or blank: a usage error (the CLI
    exits 2), never a fall back to ``client.token_file``. A ``NACRA_TOKEN=$(cat file)`` whose file
    is missing would otherwise act as the owner whose token the file holds (R5 C30; refusing is the
    owner default, a script that wants the file unsets the variable)."""

    def __init__(self, variable: str = "NACRA_TOKEN", fallback: str = "client.token_file") -> None:
        super().__init__(
            f"{variable} is set but empty (did a $(cat ...) fail?)",
            field=variable,
            fix=f"set {variable} to the token, or unset it to use {fallback}",
        )


class Unauthorized(NacraError):
    """Missing or unknown token."""

    code = "unauthorized"
    http_status = 401

    def __init__(self, message: str = "", **details: Any) -> None:
        details.setdefault(
            "fix",
            "send 'Authorization: Bearer <token>' with an active token of yours; a human mints one with "
            "`nacra token create` (`nacra hookup` prints agent setups that mint their own sub-token)",
        )
        super().__init__(message, **details)

    def challenge(self, realm: str = "nacra") -> str:
        """The ``WWW-Authenticate`` header value (RFC 6750) with the reason in ``error_description``,
        so clients that show only the header (some MCP clients) still say why."""
        reason = "".join(c for c in self.message if " " <= c <= "~" and c not in '"\\')
        if reason.startswith("missing"):
            return f'Bearer realm="{realm}", error_description="{reason}"'
        return f'Bearer realm="{realm}", error="invalid_token", error_description="{reason}"'


class Forbidden(NacraError):
    """The principal's role may not call this operation (not a policy decision)."""

    code = "forbidden"
    http_status = 403

    def __init__(
        self, message: str = "", *, role: str | None = None, required: list[str] | None = None, **details: Any
    ) -> None:
        if required:  # the role gate passes a fix for who is asking (nacra.control.auth.role_fix)
            details.setdefault(
                "fix",
                f"use a token with one of the roles {sorted(required)}: one of your own (`nacra token "
                "list`), or for an agent session a sub-token its human mints with `nacra token create "
                "--role <role> --agent <name>` on a route agents may call",
            )
        else:
            details.setdefault("fix", "call one of the operations of the API (docs/INTERFACES.md)")
        super().__init__(message, role=role, required=required or [], **details)


class PolicyDenied(NacraError):
    """A policy hook or a verdict invariant refused the operation.

    ``rule`` names the policy (or built-in invariant) and ``fix`` tells the caller what would make
    the operation acceptable. Agents are expected to act on ``fix`` instead of working around it.
    """

    code = "policy_denied"
    http_status = 403

    def __init__(
        self,
        rule: str,
        fix: str,
        message: str = "",
        *,
        decision: str | None = None,
        policy_hash: str | None = None,
        **details: Any,
    ) -> None:
        super().__init__(
            message or f"denied by {rule}",
            rule=rule,
            fix=fix,
            decision=decision,
            policy_hash=policy_hash,
            **details,
        )

    @property
    def rule(self) -> str:
        return self.details["rule"]

    @property
    def fix(self) -> str:
        return self.details["fix"]


_TASK_VERSION_FIX = (
    "check the version (a tree or commit id of the task): task_get shows the head and its commit "
    "(CLI: nacra task get <task>)"
)

NOT_FOUND_FIXES: dict[str, str] = {
    "trial": "check the trial id: trial_list lists the trials (CLI: nacra trials list)",
    "campaign": "check the campaign name: brief lists your campaigns (CLI: nacra campaign list)",
    "task": "check the task name: task_list lists the tasks (CLI: nacra task list)",
    "task_version": _TASK_VERSION_FIX,
    "tree": _TASK_VERSION_FIX,
    "workspace": (
        "check the workspace id: brief lists your workspaces (CLI: nacra ws list); a closed workspace "
        "is gone: open a new one with workspace_open (CLI: nacra ws open <task>)"
    ),
    "plan": (
        "check the plan id: plans expire, so run a new dry run (campaign_apply with dry_run=true; CLI: "
        "nacra campaign apply <file>) and apply the plan_id it returns"
    ),
    "arm": "check the arm name: the campaign's spec defines its arms (CLI: nacra campaign get <campaign>)",
    "bundle": (
        "the trial has no stored bundle for that attempt (it has not uploaded one yet, or the attempt "
        "ended without one): trial_list shows its state, attempt and each ended attempt's release "
        "detail (CLI: nacra trials get {id})"
    ),
    "bundle member": (
        "check the path: results_query \"SELECT path, size FROM files WHERE trial_id = '{trial}'\" "
        "lists the bundle's files (CLI: nacra rollout ls {trial})"
    ),
    "verdict proposal": (
        "the trial has no open verdict proposal: propose one (verdict_propose; CLI: nacra verdict "
        "propose {id} <VERDICT> --reason <why>)"
    ),
    "controller lease": (
        "the lease was released or lapsed: brief's my_leases shows what you hold; acquire it again with "
        "controller_acquire if you still need it"
    ),
    "work item": "check the work item id: brief lists the open work items",
    "decision": "check the decision id (D-n): `nacra decision list` lists the decisions",
    "user": "check the user name: `nacra user list` lists the users",
    "host": "check the host name or id: `nacra host list` lists the hosts",
    "token": "check the token id: `nacra token list` lists your tokens",
    "upload": "the upload token is unknown: request new upload targets for the attempt (upload_targets)",
    "blob": (
        "the object is not in the rollout store: ask an owner to check the trials that reference it with "
        "`nacra store verify --trial <trial> --deep`"
    ),
    "route": "call one of the routes of the HTTP API (docs/INTERFACES.md section 4)",
}
"""``NotFound``'s default ``fix`` per kind (``{id}`` is the id that was not found, ``{trial}`` the
``trial`` detail). Kinds without an entry get a generic text naming brief, task_list, trial_list and
policy_list."""


def _not_found_fix(kind: str, id: str, details: dict[str, Any]) -> str:
    template = NOT_FOUND_FIXES.get(kind)
    if template is None:
        return f"check the {kind} name or id: brief, task_list, trial_list and policy_list show what exists"
    return template.format(id=id, trial=details.get("trial") or "<trial>")


class NotFound(NacraError):
    code = "not_found"
    http_status = 404

    def __init__(self, kind: str, id: str, message: str = "", **details: Any) -> None:
        if "fix" not in details:
            details["fix"] = _not_found_fix(kind, id, details)
        super().__init__(message or f"{kind} {id!r} not found", kind=kind, id=id, **details)


class Conflict(NacraError):
    """Optimistic-concurrency failure (``if_version`` / ``if_base`` mismatch) or a state conflict.

    ``current`` is what the server has now, ``expected`` what the caller asserted. Workspace commits
    put a 3-way merge preview under ``details["preview"]``.
    """

    code = "conflict"
    http_status = 409

    def __init__(
        self, message: str = "", *, current: Any = None, expected: Any = None, **details: Any
    ) -> None:
        details.setdefault(
            "fix",
            "read the current state (`current` is what the server has now) and decide again; do not "
            "resend the same request unchanged",
        )
        super().__init__(message, current=current, expected=expected, **details)


class CampaignControlled(Conflict):
    """Another session holds the campaign controller lease; the caller is read-only."""

    code = "campaign_controlled"

    def __init__(
        self, campaign: str, holder: str, message: str = "", *, expires_at: str | None = None, **details: Any
    ) -> None:
        until = f" (its lease expires at {expires_at} unless renewed)" if expires_at else ""
        details.setdefault(
            "fix",
            f"stay read-only for campaign {campaign!r}: ask {holder} to release the controller lease, "
            f"or wait until it lapses{until}, then call controller_acquire again",
        )
        super().__init__(
            message or f"campaign {campaign!r} is controlled by {holder}",
            campaign=campaign,
            holder=holder,
            expires_at=expires_at,
            **details,
        )


class OpIdReused(Conflict):
    """The op_id was already used for a *different* request body. Same body replays the result."""

    code = "op_id_reused"

    def __init__(self, op_id: str, message: str = "", **details: Any) -> None:
        details.setdefault(
            "fix",
            "derive a new op_id from this request's own inputs (with the brief cursor for requests whose "
            "result can stop holding); after a restart, read brief to see whether the first call took effect",
        )
        super().__init__(
            message or f"op_id {op_id!r} was used for a different request", op_id=op_id, **details
        )


class LeaseLost(NacraError):
    """The lease expired, was released, or the caller presented a stale fencing epoch.

    The holder must stop working on the resource immediately and must not retry the write.
    """

    code = "lease_lost"
    http_status = 409

    def __init__(
        self,
        lease_id: str,
        message: str = "",
        *,
        resource: str | None = None,
        epoch: int | None = None,
        current_epoch: int | None = None,
        **details: Any,
    ) -> None:
        details.setdefault(
            "fix",
            "stop working under this lease and do not retry the write; read brief (my_leases shows what "
            "you hold) and acquire the resource again with a new op_id if you still need it",
        )
        if not message and epoch is not None and current_epoch is not None and current_epoch != epoch:
            message = f"lease {lease_id!r} lost: it lapsed and {resource or 'its resource'} was granted again"
        super().__init__(
            message or f"lease {lease_id!r} lost",
            lease_id=lease_id,
            resource=resource,
            epoch=epoch,
            current_epoch=current_epoch,
            **details,
        )


class Paused(NacraError):
    """A human paused the system or the campaign; mutations that start work are refused."""

    code = "paused"
    http_status = 503

    def __init__(self, message: str = "", **details: Any) -> None:
        details.setdefault(
            "fix",
            "wait until a human resumes (brief shows paused and why; events_wait sees the resume); reads "
            "still work",
        )
        super().__init__(message, **details)


class Unavailable(NacraError):
    """A component the operation needs (task store, blob store, catalog, ...) is not configured."""

    code = "unavailable"
    http_status = 503

    def __init__(self, component: str = "", message: str = "", **details: Any) -> None:
        details.setdefault(
            "fix",
            f"ask the control host's owner to configure the {component or 'required'} component "
            "(config.yaml), or retry later if it is down for now",
        )
        super().__init__(
            message or f"the {component or 'required'} component is not configured",
            component=component,
            **details,
        )


_REGISTRY: dict[str, type[NacraError]] = {
    cls.code: cls
    for cls in (
        NacraError,
        InvalidRequest,
        Unauthorized,
        Forbidden,
        PolicyDenied,
        NotFound,
        Conflict,
        CampaignControlled,
        OpIdReused,
        LeaseLost,
        Paused,
        Unavailable,
        RequestTimeout,
    )
}


def error_from_dict(data: dict[str, Any]) -> NacraError:
    """Rebuild an exception from its wire form. Unknown codes become a plain :class:`NacraError`."""
    data = dict(data)
    code = str(data.pop("code", "internal"))
    message = str(data.pop("message", "") or "")
    cls = _REGISTRY.get(code, NacraError)
    err = cls.__new__(cls)
    NacraError.__init__(err, message, **data)
    if cls is NacraError and code != NacraError.code:
        err.details["code"] = code
    return err
