"""Per-invocation CLI state (global options, config, lazily created API client) and error handling."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click
import typer
from pydantic import ValidationError
from typer.core import TyperGroup

from nacra.cli.render import echo_error
from nacra.cli.runtime import DefaultRuntime, MissingComponent, Runtime
from nacra.core.config import InvalidConfig, NacraConfig, load_config
from nacra.core.errors import InvalidRequest, NacraError, TokenSourceError, Unavailable
from nacra.core.interfaces import ControlAPI

__all__ = ["CliState", "NacraGroup", "state"]


@dataclass
class CliState:
    """Global options and the objects built from them. Tests pass their own via ``obj=``."""

    runtime: Runtime = field(default_factory=DefaultRuntime)
    home: Path | None = None
    url: str | None = None
    json: bool = False
    _config: NacraConfig | None = field(default=None, repr=False)
    _api: ControlAPI | None = field(default=None, repr=False)

    def config(self) -> NacraConfig:
        if self._config is None:
            cfg = load_config(self.home, env=os.environ)
            if self.url:
                cfg = cfg.model_copy(update={"client": cfg.client.model_copy(update={"url": self.url})})
            self._config = cfg
        return self._config

    def set_config(self, cfg: NacraConfig) -> None:
        self._config = cfg
        self._api = None

    def api(self) -> ControlAPI:
        if self._api is None:
            self._api = self.runtime.control(self.config())
        return self._api


def state(ctx: typer.Context) -> CliState:
    obj = ctx.find_object(CliState)
    if obj is None:  # pragma: no cover - the root callback always installs one
        raise RuntimeError("CLI state missing")
    return obj


JSON_FLAG = "--json"
_JSON_META = "nacra.json"  # ctx.meta key: --json was given (known before the root callback runs)
EXIT_USAGE = 2


def _json_usage_error(exc: Exception) -> bool:
    """Whether a usage error is reported in the wire form: not a group named without a subcommand,
    which prints its help (Typer prints it to stdout while building the error)."""
    return type(exc).__name__ != "NoArgsIsHelpError"


def _usage_errors() -> tuple[type[Exception], ...]:
    """click's ``UsageError``, plus the one of the click copy that Typer may bundle (found through the
    classes of ``typer.BadParameter``, a ``UsageError``), so both are caught whichever raises."""
    found: list[type[Exception]] = [click.UsageError]
    for cls in typer.BadParameter.__mro__:
        if cls.__name__ == "UsageError" and issubclass(cls, Exception) and cls not in found:
            found.append(cls)
    return tuple(found)


USAGE_ERRORS = _usage_errors()


def _echo_usage_error(exc: Exception) -> None:
    """A usage error (exit code 2) in the wire form: ``{"error": {"code": "usage", "message",
    "command", "usage"}}`` on stdout."""
    ctx: Any = getattr(exc, "ctx", None)
    format_message = getattr(exc, "format_message", None)
    message = format_message() if callable(format_message) else str(exc)
    error: dict[str, Any] = {"code": "usage", "message": message}
    if ctx is not None:
        error["command"] = ctx.command_path
        error["usage"] = ctx.get_usage()
    typer.echo(json.dumps({"error": error}, indent=2, ensure_ascii=False))


class NacraGroup(TyperGroup):
    """Root command group: Nacra errors become one-line messages and exit code 1, not tracebacks.

    ``--json`` may appear anywhere before a ``--`` (``nacra trials list --json`` works like
    ``nacra --json trials list``); with it, errors are the wire form ``{"error": {...}}`` on stdout,
    with the same exit codes, usage errors (exit code 2) included as ``{"error": {"code": "usage"}}``
    (a group named without a subcommand prints its help, as without ``--json``).
    Schema errors of models built from command arguments are reported like the server's ``invalid``
    errors: location and message only, never the offending value (it may be a pasted secret).
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        cut = args.index("--") if "--" in args else len(args)
        if JSON_FLAG in args[:cut]:
            args = [JSON_FLAG, *(a for a in args[:cut] if a != JSON_FLAG), *args[cut:]]
            ctx.meta[_JSON_META] = True
        try:
            return super().parse_args(ctx, args)
        except USAGE_ERRORS as exc:  # an unknown or malformed option of the root command
            if not ctx.meta.get(_JSON_META) or not _json_usage_error(exc):
                raise
            _echo_usage_error(exc)
            raise typer.Exit(EXIT_USAGE) from None

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except USAGE_ERRORS as exc:  # unknown command, missing or bad argument or option
            if not _json_mode(ctx) or not _json_usage_error(exc):
                raise
            _echo_usage_error(exc)
            raise typer.Exit(EXIT_USAGE) from None
        except NacraError as exc:
            echo_error(exc, as_json=_json_mode(ctx))
            if isinstance(exc, TokenSourceError | InvalidConfig):  # how it was started: a usage error
                raise typer.Exit(EXIT_USAGE) from None
            # a component the control plane runs without is "missing", like a local one
            raise typer.Exit(3 if isinstance(exc, Unavailable) else 1) from None
        except ValidationError as exc:
            errors = [
                {"loc": ".".join(str(p) for p in err["loc"]), "msg": err["msg"]}
                for err in exc.errors(include_url=False, include_input=False, include_context=False)
            ]
            echo_error(InvalidRequest(f"invalid {exc.title}", errors=errors), as_json=_json_mode(ctx))
            raise typer.Exit(1) from None
        except MissingComponent as exc:
            echo_error(NacraError(str(exc), component="missing"), as_json=_json_mode(ctx))
            raise typer.Exit(3) from None


def _json_mode(ctx: click.Context) -> bool:
    if ctx.meta.get(_JSON_META):
        return True
    obj = ctx.find_object(CliState)
    return bool(obj is not None and obj.json)


def _plain_flags_in_help() -> None:
    """Typer prints ``<bool>`` next to every flag, which reads as if the flag took a value; flags
    show no type here (feature-detected, so a Typer without this rendering is left alone)."""
    from typer.core import TyperOption

    original = getattr(TyperOption, "display_type_rich", None)
    if original is None or getattr(original, "_nacra_plain_flags", False):
        return

    def display_type_rich(self: Any, ctx: click.Context) -> str | None:
        if getattr(self, "is_flag", False) and self.metavar is None:
            return None
        return original(self, ctx)

    display_type_rich._nacra_plain_flags = True  # type: ignore[attr-defined]
    TyperOption.display_type_rich = display_type_rich  # type: ignore[method-assign]


_plain_flags_in_help()
