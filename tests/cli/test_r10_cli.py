"""Round 10 CLI items: ``nacra version`` shows the API revision (C25); an invalid config.yaml is
one line per problem and exit 2, without a traceback, in the CLI and in nacrad (C35)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.cli.runtime import DefaultRuntime
from nacra.cli.state import CliState
from nacra.control import daemon
from nacra.core.api import api_revision

BAD_ARGV = 'worker:\n  adapters:\n    mine: [/usr/bin/python3, -s, a.py, mode, ""]\n'


def test_version_shows_the_api_revision(nacra_home: Path) -> None:
    """R10-NC-4: ``nacra version`` printed only the version, which every development build shares,
    so the API revision the mixed-version notes compare could not be read from the client."""
    runner = CliRunner()
    as_json = runner.invoke(app, ["--json", "version"], obj=CliState(runtime=DefaultRuntime()))
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.stdout)["api_revision"] == api_revision()
    text = runner.invoke(app, ["version"], obj=CliState(runtime=DefaultRuntime()))
    assert text.stdout.strip().endswith(f"(API revision {api_revision()})")


def test_an_invalid_config_is_one_line_per_problem_and_exit_2(nacra_home: Path) -> None:
    """R10-T10: nacrad printed a traceback for an invalid config.yaml, and an adapter argv ending
    in an empty element was reported as 'needs a non-empty argv list'."""
    nacra_home.mkdir(parents=True, exist_ok=True)
    (nacra_home / "config.yaml").write_text(BAD_ARGV)
    runner = CliRunner()
    for command in (["serve"], ["worker"]):
        result = runner.invoke(app, command, obj=CliState(runtime=DefaultRuntime()))
        assert result.exit_code == 2, result.output
        assert "Traceback" not in result.output
        assert "worker.adapters: adapter 'mine': argv[4] is empty" in result.stderr
        assert "errors.pydantic.dev" not in result.stderr and "non-empty argv list" not in result.stderr


def test_nacrad_reports_an_invalid_config_without_a_traceback(nacra_home: Path, capsys) -> None:
    nacra_home.mkdir(parents=True, exist_ok=True)
    (nacra_home / "config.yaml").write_text(BAD_ARGV + "server:\n  port: many\n")
    assert daemon.main(["--home", str(nacra_home)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("nacrad: error: invalid configuration (") and "Traceback" not in err
    assert "\n  worker.adapters: adapter 'mine': argv[4] is empty\n" in err
    assert "\n  server.port: " in err
