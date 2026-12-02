"""Pieces shared by every adapter: the adapter error type, progress callbacks and child environments.

Child processes (adapter programs, ``command`` children, Harbor) never inherit the worker's full
environment: the worker's own API token and any credential the user exported on the worker host
must reach a trial only through a credential lease. :func:`passthrough_env` keeps an allowlist of
harmless variables (paths, locale, container runtime and uv settings, proxies); leased credential
values are added on top by whoever starts the child.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from nacra.core.adapter_rpc import MaterializedCredential, ProgressParams, RpcErrorCode
from nacra.core.models import TrialPhase, TrialSpec

__all__ = [
    "CONTAINER_LABEL_ENV",
    "CREDENTIAL_HOME_ENV",
    "PASSTHROUGH_ENV",
    "PASSTHROUGH_PREFIXES",
    "REPORTED_METRICS",
    "AdapterError",
    "ProgressFn",
    "credential_home_env",
    "merge_child_env",
    "passthrough_env",
    "progress",
    "reported_metrics",
    "trial_env",
]

REPORTED_METRICS = ("reported.status", "reported.passed", "reported.reward")
"""The metrics that keep what the result of a run Nacra stopped said (its ``status``, ``passed``
and ``reward``): the built-in adapters and the worker write them (:func:`reported_metrics`), and the
control plane's "stopped but reported completed" warning reads ``reported.status``. An outcome
over the size cap keeps them when its other metrics move to the bundle."""


def reported_metrics(metrics: Mapping[str, Any], reported: Mapping[str, Any] | None) -> dict[str, Any]:
    """``metrics`` under the ``reported.*`` rule (round 5 C20, round 6 C25): metrics of the
    :data:`REPORTED_METRICS` names that the source set itself (an adapter, or a ``command``
    program) move to ``adapter.reported.*``, so a ``reported.*`` metric is only ever Nacra's
    record; then, for a run Nacra stopped (``reported`` given: the ``status``, ``passed`` and
    ``reward`` its result said), each value that is not ``None`` is written as ``reported.<key>``."""
    out = {k: v for k, v in metrics.items() if k not in REPORTED_METRICS}
    out.update({f"adapter.{k}": metrics[k] for k in REPORTED_METRICS if k in metrics})
    if reported is not None:
        out.update({f"reported.{k}": v for k, v in reported.items() if v is not None})
    return out


ProgressFn = Callable[[ProgressParams], None]
"""Receives ``progress`` notifications (phase + short message) from an adapter."""

PASSTHROUGH_ENV: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "TERM",
    "XDG_RUNTIME_DIR",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    # container runtimes
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
    "CONTAINER_HOST",
    # uv (cache and interpreter locations only; index URLs can embed credentials)
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "UV_NATIVE_TLS",
    "UV_OFFLINE",
    # TLS trust and proxies set by the worker's operator
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    # Windows basics (the control plane runs there; trial workers use WSL2)
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
)
"""Variables a child process may inherit from the worker. Everything else is dropped."""

PASSTHROUGH_PREFIXES: tuple[str, ...] = ("LC_",)

CREDENTIAL_HOME_ENV = "NACRA_CREDENTIAL_HOME"
"""Directory (tmpfs, read-only) holding the trial's file credentials, when it has any."""

CONTAINER_LABEL_ENV = "NACRA_CONTAINER_LABEL"
"""``nacra.trial=<id>``: programs that start containers should apply it so the worker can remove
exactly those containers (and no others) when the trial ends or is cancelled."""


class AdapterError(Exception):
    """An adapter call failed. ``code`` is a JSON-RPC error code (:class:`RpcErrorCode`).

    The worker maps codes to classifications: ``PREPARE_FAILED`` -> infra (retryable),
    ``UNSUPPORTED`` and ``INVALID_PARAMS`` -> infra (not retryable), ``CANCELLED`` -> cancelled.
    Messages must never contain secret values.
    """

    def __init__(self, code: int, message: str, data: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data: dict[str, Any] | None = dict(data) if data is not None else None

    def to_rpc(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            err["data"] = self.data
        return err

    @classmethod
    def prepare_failed(cls, message: str, **data: Any) -> AdapterError:
        return cls(RpcErrorCode.PREPARE_FAILED, message, data or None)

    @classmethod
    def unsupported(cls, message: str, **data: Any) -> AdapterError:
        return cls(RpcErrorCode.UNSUPPORTED, message, data or None)

    def __repr__(self) -> str:
        return f"AdapterError({self.code}, {self.message!r})"


def passthrough_env(
    environ: Mapping[str, str] | None = None,
    *,
    names: Iterable[str] = PASSTHROUGH_ENV,
    prefixes: Iterable[str] = PASSTHROUGH_PREFIXES,
    extra: Iterable[str] = (),
) -> dict[str, str]:
    """The allowlisted subset of ``environ`` (default: this process's environment)."""
    environ = os.environ if environ is None else environ
    allowed = set(names) | set(extra)
    prefix_tuple = tuple(prefixes)
    return {k: v for k, v in environ.items() if k in allowed or (prefix_tuple and k.startswith(prefix_tuple))}


def trial_env(
    *,
    trial_id: str,
    attempt: int,
    spec: TrialSpec,
    task_dir: str,
    work_dir: str,
    output_dir: str,
) -> dict[str, str]:
    """The ``NACRA_*`` variables every trial program sees (non-secret)."""
    env = {
        "NACRA_TRIAL_ID": trial_id,
        "NACRA_ATTEMPT": str(attempt),
        "NACRA_TASK": spec.task,
        "NACRA_TASK_VERSION": spec.task_version,
        "NACRA_TASK_DIR": task_dir,
        "NACRA_WORK_DIR": work_dir,
        "NACRA_OUTPUT_DIR": output_dir,
        "NACRA_KIND": spec.kind.value,
        "NACRA_ARM": spec.arm,
        "NACRA_INDEX": str(spec.index),
        CONTAINER_LABEL_ENV: f"nacra.trial={trial_id}",
    }
    if spec.model:
        env["NACRA_MODEL"] = spec.model
    if spec.campaign:
        env["NACRA_CAMPAIGN"] = spec.campaign
    return env


def credential_home_env(credentials: Iterable[MaterializedCredential]) -> dict[str, str]:
    """``NACRA_CREDENTIAL_HOME`` pointing at the trial's credential home, if it has file credentials."""
    for cred in credentials:
        if cred.home and cred.files:
            return {CREDENTIAL_HOME_ENV: cred.home}
    return {}


def merge_child_env(
    base: Mapping[str, str],
    spec_env: Mapping[str, str],
    secret_env: Mapping[str, str],
    nacra_env: Mapping[str, str],
) -> dict[str, str]:
    """Precedence (lowest first): passthrough base, the arm's ``env``, leased credentials, ``NACRA_*``.

    Credentials override the arm's plain settings; nothing overrides the ``NACRA_*`` contract.
    """
    return {**base, **spec_env, **secret_env, **nacra_env}


def progress(fn: ProgressFn | None, phase: TrialPhase, message: str) -> None:
    """Send a progress notification if a callback is set (messages are truncated to 500 chars)."""
    if fn is not None:
        fn(ProgressParams(phase=phase, message=message[:500]))
