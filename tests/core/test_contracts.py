"""The route table, the MCP tool list and the Protocols must agree with each other."""

from __future__ import annotations

import inspect
from pathlib import Path

import celpy
from typer.testing import CliRunner

from nacra import __version__
from nacra.core import api, interfaces
from nacra.core.adapter_rpc import METHODS

ROOT = Path(__file__).resolve().parents[2]


def _methods(proto: type) -> set[str]:
    return {n for n, _ in inspect.getmembers(proto, inspect.isfunction) if not n.startswith("_")}


def test_routes_are_unique_and_map_to_protocol_methods() -> None:
    keys = [(r.method, r.path) for r in api.ROUTES]
    assert len(keys) == len(set(keys))
    handlers = _methods(interfaces.ControlAPI) | _methods(interfaces.WorkerAPI)
    missing = sorted({r.handler for r in api.ROUTES} - handlers)
    assert not missing, missing
    for route in api.ROUTES:
        handler = getattr(interfaces.ControlAPI, route.handler, None) or getattr(
            interfaces.WorkerAPI, route.handler
        )
        is_mutation = "Mutation[" in str(inspect.signature(handler).return_annotation)
        if route.body is not None and route.body != "HostFacts":
            model = getattr(api, route.body)
            # every mutation requires an op_id; an optional one (a lease poll's, which identifies
            # the poll so its retry gets back the lease granted to it) is not a mutation's
            field = model.model_fields.get("op_id")
            assert is_mutation == (field is not None and field.is_required()), route


def test_mcp_tools_map_to_control_api() -> None:
    names = [t.name for t in api.MCP_TOOLS]
    assert len(names) == len(set(names))
    control = _methods(interfaces.ControlAPI)
    assert all(t.handler in control for t in api.MCP_TOOLS)
    assert not {"decision_ratify", "verdict_ratify", "plan_approve", "pause"} & set(names)
    for tool in api.MCP_TOOLS:
        assert not (tool.read_only and tool.destructive)


def test_mutating_control_methods_take_op_id() -> None:
    for name in _methods(interfaces.ControlAPI):
        sig = inspect.signature(getattr(interfaces.ControlAPI, name))
        returns_mutation = "Mutation[" in str(sig.return_annotation)
        assert returns_mutation == ("op_id" in sig.parameters), name


def test_adapter_protocol_methods() -> None:
    assert set(METHODS) - {"shutdown"} <= _methods(interfaces.Adapter)


def test_example_policies_compile() -> None:
    env = celpy.Environment()
    for path in sorted((ROOT / "examples" / "policies").glob("*.cel")):
        env.compile(path.read_text())


def test_cli_stub_reports_version() -> None:
    from nacra.cli.main import app

    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_security_docs_say_when_own_hosts_only_binds_your_own_agents():
    """own_hosts_only is agent-writable and spec-droppable unless the home requires it: every doc
    that offers it as a guard says so."""
    for doc in ("docs/OPERATOR_GUIDE.md", "AGENTS.md", "docs/INTERFACES.md", "docs/design.md"):
        text = " ".join((ROOT / doc).read_text(encoding="utf-8").split())
        at = text.index("own_hosts_only")
        assert "policies.required" in text[at - 600 : at + 900] or "required: {placement" in text, doc
    readme = " ".join((ROOT / "docs" / "OPERATOR_GUIDE.md").read_text(encoding="utf-8").split())
    assert "Tasks are shared." in readme and "Owners can act as any user." in readme


def test_readme_restore_stops_workers_in_the_home_and_says_what_restart_grace_does() -> None:
    """R5-NC-1, R5-CH-5, R5-NC-12: the restore steps stop the workers whose spool is inside the home
    before moving it and bring the spool back; the text says every restored lease gets one TTL
    (expired ones too) and then counts as an attempt; the fsck step names its exit status."""
    readme = (ROOT / "docs" / "OPERATOR_GUIDE.md").read_text(encoding="utf-8")
    section = readme.split("## Backup and restore", 1)[1].split("\n## ", 1)[0]
    restore = " ".join(section[section.index("To restore") :].split())
    assert "runs trials in ~/.nacra/work" in readme
    assert restore.index("stop every worker whose work dir is inside the home") < restore.index(
        "mv ~/.nacra ~/.nacra.before-restore"
    )
    assert "mv ~/.nacra.before-restore/work ~/.nacra/" in restore and "--work-dir" in restore
    assert "extends only leases the clock has not ended" not in readme
    assert "also one whose time had already run out" in restore and "`lease_lost`" in restore
    assert "nacra trials retry" in restore
    fsck = next(line for line in section.splitlines() if "fsck --connectivity-only" in line)
    assert "exits non-zero" in fsck and "--no-dangling" in fsck
    interfaces = " ".join((ROOT / "docs" / "INTERFACES.md").read_text(encoding="utf-8").split())
    assert "every unexpired lease gets one TTL" not in interfaces
    assert "also one whose time the clock already ended" in interfaces


DOCS = (
    "README.md",
    "docs/OPERATOR_GUIDE.md",
    "AGENTS.md",
    "docs/design.md",
    "docs/INTERFACES.md",
    "docs/architecture.md",
)


def test_documented_cli_flags_belong_to_their_command() -> None:
    """Every ``--flag`` in a documented ``nacra ...`` command is an option of the command it follows
    (global options such as ``--url`` go before the subcommand; ``--json`` is accepted anywhere)."""
    import re
    import shlex

    import typer

    from nacra.cli.main import app

    root = typer.main.get_command(app)

    def options(command: object) -> set[str]:
        names = {"--help", "--json"}
        for param in getattr(command, "params", []):
            names |= set(param.opts) | set(param.secondary_opts)
        return names

    wrong = []
    for doc in DOCS:
        for span in re.findall(r"`(nacra [^`\n]+)`", (ROOT / doc).read_text(encoding="utf-8")):
            try:
                tokens = shlex.split(span)
            except ValueError:
                continue
            command, path = root, ["nacra"]
            for token in tokens[1:]:
                if token in ("|", "||", "&&", ";", ">"):
                    break
                if token.startswith("--"):
                    if token.split("=", 1)[0] not in options(command):
                        wrong.append(f"{doc}: `{span}`: {token} is not an option of `{' '.join(path)}`")
                elif token in getattr(command, "commands", {}):
                    command = command.commands[token]  # type: ignore[attr-defined]
                    path.append(token)
    assert not wrong, "\n".join(wrong)
