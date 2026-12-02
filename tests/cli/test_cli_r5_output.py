"""CLI regression tests for round 5 of the output and models fixes: principal-written text on a
terminal (C04), contradicts_outcome in trial output (C06), a retried verdict ratify (C28) and the
JSON shape of campaign release (C29)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.core.api import TaskDetail
from nacra.core.errors import Conflict
from nacra.core.ids import digest_json
from nacra.core.models import (
    AttentionItem,
    Brief,
    HarnessSpec,
    PolicyHook,
    Task,
    TaskVersion,
    Trial,
    TrialSpec,
    Verdict,
)
from nacra.core.text import unsafe_problem

OID = "a" * 40
TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
OSC = "toy\x1b]0;TITLE-SET-BY-AGENT\x07\x1b[2K\x1b[1Gowner=alice"
OSC_SHOWN = "toy\\x1b]0;TITLE-SET-BY-AGENT\\x07\\x1b[2K\\x1b[1Gowner=alice"
TROJAN = 'has(host.user) || "\u202e x \u2066" != "\x1b[8mhidden\x1b[0m"'


def make_trial(fx, **update) -> Trial:
    spec = TrialSpec(
        campaign="example",
        arm="model-a",
        task="hello",
        task_version=OID,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    trial = Trial(
        id=TRIAL, spec=spec, key=spec.key(), launched_by=fx.alice, created_at=fx.now, updated_at=fx.now
    )
    return trial.model_copy(update=update)


def raw_controls(text: str) -> str | None:
    return unsafe_problem(text, allow="\n\t")


# ===================================================================== C04 terminal-safe output


def test_task_list_and_get_escape_control_characters_in_labels(cli, fx) -> None:
    """RT5-2: an agent's task.toml label with an OSC title write and cursor moves reaches the owner's
    `task list` and `task get` escaped (visible), and a line feed in a value cannot forge a line."""
    task = Task(name="inject", head=OID, labels={"suite": OSC}, created_at=fx.now, updated_at=fx.now)
    version = TaskVersion(
        id=OID,
        task="inject",
        commit="b" * 40,
        subtrees={},
        labels={"suite": OSC, "note": "a\nstale: tr_forged"},
        created_at=fx.now,
    )
    cli.api.responses.update(task_list=[task], task_get=TaskDetail(task=task, version=version, is_head=True))
    for args in (("task", "list"), ("task", "get", "inject"), ("task", "labels", "inject")):
        out = cli(*args).stdout
        assert raw_controls(out) is None, args
        assert OSC_SHOWN in out, args
    shown = cli("task", "get", "inject").stdout
    assert "note=a\\nstale: tr_forged" in shown and "\nstale: tr_forged" not in shown
    listed = cli("--json", "task", "list").stdout
    assert raw_controls(listed) is None
    assert json.loads(listed)[0]["labels"]["suite"] == OSC  # the same value, as \u001b escapes


def _invoke(cli, args: list[str], *, terminal: bool):
    """The command as on a terminal (``color=True``: click strips nothing) or redirected."""
    return CliRunner().invoke(app, args, obj=CliState(runtime=cli.runtime), color=terminal)


def test_policy_show_escapes_controls_as_cel_escapes_and_is_identical_when_redirected(cli, fx) -> None:
    """RT5-2 and RT5-7: policy show writes ESC and bidi characters as CEL escapes (the same logic),
    the same bytes on a terminal and redirected, says so in a header line and on stderr, and the
    file it prints puts back without a raw character."""
    from nacra.policy.files import make_policy, parse_policy_text

    policy = make_policy(
        "r5_trojan", PolicyHook.PLACEMENT, TROJAN, description="looks \x1b[8mfine", version=2
    )
    cli.api.responses["policy_list"] = [policy]
    terminal = _invoke(cli, ["policy", "show", "r5_trojan"], terminal=True)
    redirected = _invoke(cli, ["policy", "show", "r5_trojan"], terminal=False)
    assert terminal.exit_code == 0, terminal.output
    assert terminal.stdout == redirected.stdout  # byte-identical
    out = terminal.stdout
    assert raw_controls(out) is None
    assert '"\\u202e x \\u2066" != "\\u001b[8mhidden\\u001b[0m"' in out
    assert out.splitlines()[1].startswith(
        "// 4 control or bidirectional character(s) of the CEL are written as CEL escapes"
    )
    assert out.splitlines()[2].startswith("// the description below: 1 control or bidirectional")
    assert "note: policy r5_trojan's CEL holds 4 control or bidirectional character(s)" in terminal.stderr
    again = parse_policy_text("r5_trojan", out)
    assert raw_controls(again.source) is None and again.hash != policy.hash
    assert again.description == "looks \\u001b[8mfine"
    # nothing to escape: the stored source and hash, and no note
    plain = make_policy("plain", PolicyHook.PLACEMENT, 'host.labels.zone == "a"', version=1)
    cli.api.responses["policy_list"] = [plain]
    clean = _invoke(cli, ["policy", "show", "plain"], terminal=False)
    assert parse_policy_text("plain", clean.stdout).hash == plain.hash
    assert "note:" not in clean.stderr and "CEL escapes" not in clean.stdout


@pytest.mark.parametrize(
    "source",
    [
        '["\x1b[8mhidden\x1b[0m", "\u202e x \u2066", "\U000e0041"]',
        "[r'a\x1b\\\\b\"q', R'\u2028']",  # raw literals hold no escapes: written cooked
        '[b"\x9b\u202e", B"\x7f"]',  # bytes literals get the UTF-8 bytes as \\xHH
        '["\\\x1b", "a\\zb\x1b", "\\u001b\x1b"]',  # lone backslashes stay themselves
        '"\x1b" // a comment with \x1b[2K and \u202e\n+ "x"',
        "[1,\x0c2,\r3]",  # CR and form feed between tokens are CEL whitespace
        # a flag tag sequence and a ZWJ sequence stay as they are next to an escaped ESC (R5 review)
        '["\U0001f3f4\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f\x1b",'
        ' r"\U0001f469\u200d\x1b"]',
    ],
)
def test_cel_safe_source_keeps_the_value_of_every_literal(source: str) -> None:
    from nacra.cli.render import cel_safe_source
    from nacra.policy import cel

    rewritten, count = cel_safe_source(source)
    assert count > 0 and raw_controls(rewritten) is None
    assert cel.run(cel.parse(rewritten), {}) == cel.run(cel.parse(source), {})
    assert "\u200d" not in source or "\u200d" in rewritten  # joiners are text
    assert "\U000e007f" not in source or "\U000e007f" in rewritten  # so is a flag's tag sequence


def test_every_table_cell_goes_through_safe_text(cli, fx, capsys) -> None:
    """Every cell and header of echo_table is escaped, and the CLI modules print only through the
    escaping helpers: the functions that write to stdout or stderr directly are the listed ones,
    each of which prints only fixed text, ids, paths, token values or already escaped text."""
    from nacra.cli.render import _cell, echo_table

    assert _cell(OSC) == OSC_SHOWN and _cell([OSC]) == OSC_SHOWN and _cell("a\nb") == "a\\nb"
    echo_table(["task", "lab\x1bel"], [["inject", OSC], ["x", "\u202e"]])
    out = capsys.readouterr().out
    assert raw_controls(out) is None and OSC_SHOWN in out and "LAB\\X1BEL" in out

    allowed = {
        "commands.py": {
            "policy_show",  # the CEL-escaped text, written with color=True so a redirect is identical
            "rollout_read",  # the exact bytes when stdout is not a terminal
            "_echo_untrusted_bytes",  # safe_text of the bytes on a terminal
        },
        "main.py": {
            "_require_free_port",
            "_first_token",
            "init",
            "serve",
            "up",
            "hookup",
            "examples",
            "version",
            "query",  # the row count; the rows go through echo_table
            "_human_token",
        },
        "render.py": {"echo", "echo_json_text", "echo_table"},
        "state.py": {"_echo_usage_error"},
        "runtime.py": {"wait_for_local_server"},
    }
    root = Path(__file__).resolve().parents[2] / "src" / "nacra" / "cli"
    for path in sorted(root.glob("*.py")):
        writers = _raw_writers(ast.parse(path.read_text(encoding="utf-8")))
        assert writers <= allowed.get(path.name, set()), (path.name, writers - allowed.get(path.name, set()))


def _raw_writers(tree: ast.AST) -> set[str]:
    """Functions that call typer.echo, click.echo, print or sys.stdout/sys.stderr writes directly."""
    found: set[str] = set()

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else function
            if isinstance(child, ast.Call):
                func = ast.unparse(child.func)
                writes = func in ("typer.echo", "click.echo", "print") or func.startswith(
                    ("sys.stdout.", "sys.stderr.")
                )
                if writes and not func.endswith((".isatty", ".flush")):
                    found.add(name)
            visit(child, name)

    visit(tree, "<module>")
    return found


def test_json_output_errors_warnings_and_brief_escape_controls(cli, fx) -> None:
    """--json writes unsafe characters as \\uXXXX escapes (the same values); error messages and
    details, mutation warnings and brief summaries are escaped on the human paths."""
    from nacra.core.models import Classification, ClassKind

    trial = make_trial(fx, classification=Classification(kind=ClassKind.INFRA, reason="x\x1b]52;c;cGF5\x07"))
    cli.api.responses["trial_get"] = trial
    as_json = cli("--json", "trials", "get", TRIAL).stdout
    assert raw_controls(as_json) is None
    assert json.loads(as_json)["classification"]["reason"] == "x\x1b]52;c;cGF5\x07"
    human = cli("trials", "get", TRIAL).stdout
    assert raw_controls(human) is None and "reason x\\x1b]52;c;cGF5\\x07" in human

    cli.api.responses["trial_get"] = Conflict("bad \x1b[2K", fix="do \u202e this", detail={"k": "\x1b"})
    failed = cli("trials", "get", TRIAL)
    assert raw_controls(failed.stderr) is None and "bad \\x1b[2K" in failed.stderr
    failed_json = cli("--json", "trials", "get", TRIAL)
    assert raw_controls(failed_json.stdout) is None
    assert json.loads(failed_json.stdout)["error"]["fix"] == "do \u202e this"

    cli.api.responses["brief"] = Brief(
        scope="all",
        cursor=1,
        generated_at=fx.now,
        attention=[AttentionItem(kind="failed", subject=TRIAL, summary="infra:\x1b[2Kretry all")],
        hints=["\u202ehint"],
    )
    shown = cli("brief").stdout
    assert raw_controls(shown) is None and "infra:\\x1b[2Kretry all" in shown and "\\u202ehint" in shown


def test_rollout_read_on_a_terminal_shows_controls_escaped(capsys) -> None:
    """Trial output on a terminal cannot drive it: escaped, with a note; redirected it stays exact
    (test_cli_commands covers the bytes)."""
    from nacra.cli.commands import _echo_untrusted_bytes

    _echo_untrusted_bytes("log \x1b]0;owned\x07 done \u202e\n".encode())
    captured = capsys.readouterr()
    assert captured.out == "log \\x1b]0;owned\\x07 done \\u202e\n"
    assert "--out FILE or a redirect writes the exact bytes" in captured.err
    _echo_untrusted_bytes(b"plain")
    captured = capsys.readouterr()
    assert captured.out == "plain\n" and captured.err == ""


# ======================================================== C06 contradicts_outcome in trial output


def test_trials_get_and_list_show_contradicts_outcome(cli, fx) -> None:
    """RT5-4: an overturned GENUINE_FAIL keeps reward 1.0; trials get and list say so, and their
    --json carries contradicts_outcome."""
    from nacra.core.models import Outcome, OutcomeStatus, TrialState

    overturned = make_trial(
        fx,
        state=TrialState.COMMITTED,
        verdict=Verdict.GENUINE_FAIL,
        reward=1.0,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
    )
    agreeing = overturned.model_copy(
        update={"id": "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D", "verdict": Verdict.GENUINE_PASS}
    )
    cli.api.responses.update(trial_get=overturned, trial_list=[overturned, agreeing])
    shown = cli("trials", "get", TRIAL).stdout
    assert (
        "verdict GENUINE_FAIL  reward 1.0 (contradicts_outcome: the verdict overturns the outcome's passed"
        in shown
    )
    listed = cli("trials", "list")
    rows = {line.split()[0]: line for line in listed.stdout.splitlines()[1:]}
    assert " 1.0* " in rows[TRIAL] and "1.0*" not in rows[agreeing.id]
    assert "* the verdict overturns the outcome's passed" in listed.stderr
    assert json.loads(cli("--json", "trials", "get", TRIAL).stdout)["contradicts_outcome"] is True
    page = json.loads(cli("--json", "trials", "list").stdout)
    assert [t["contradicts_outcome"] for t in page["trials"]] == [True, False]


# ========================================================================= C28 verdict ratify rerun


def test_verdict_ratify_rerun_reports_already_ratified(cli, fx) -> None:
    """R5-NC-6: after a ratify the proposal is gone, so a rerun cannot reach the server's op_id
    replay; it reports the ratified verdict (exit 0), refuses another verdict with the fact and
    suggests a proposal only when nothing was ratified."""
    ratified = make_trial(fx, verdict=Verdict.GENUINE_PASS, verdict_by=fx.alice, reward=1.0)
    cli.api.responses["trial_get"] = ratified
    again = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
    assert again.exit_code == 0, again.output
    assert (
        f"already ratified GENUINE_PASS for {TRIAL} by alice reward 1.0; nothing changed now" in again.stdout
    )
    assert "verdict_ratify" not in cli.api.names()
    shown = json.loads(cli("--json", "verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS").stdout)
    assert (shown["already_ratified"], shown["verdict"], shown["reward"]) == (True, "GENUINE_PASS", 1.0)
    assert shown["verdict_by"]["user"] == "alice"
    other = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_FAIL")
    assert other.exit_code == 1
    assert "its verdict is already GENUINE_PASS, ratified by alice, not GENUINE_FAIL" in other.stderr
    assert "GENUINE_PASS -> GENUINE_FAIL needs a ratified decision: nacra decision propose" in other.stderr
    cli.api.responses["trial_get"] = make_trial(fx)  # PENDING, never ratified
    # (a GENUINE --verdict for this queued trial says it needs a committed outcome: round 7, C32)
    missing = cli("verdict", "ratify", TRIAL, "--verdict", "VOID")
    assert missing.exit_code == 1 and "no verdict proposal to ratify" in missing.stderr
    assert "verdict_ratify" not in cli.api.names()


def test_verdict_ratify_by_an_agent_gets_human_only(cli, fx) -> None:
    """An agent session's ratify is sent even with no proposal, or a PENDING one, so it meets the
    server's core.principal.human_only instead of advice to propose a verdict first."""
    from nacra.core.errors import PolicyDenied
    from nacra.core.models import Principal, Role, VerdictRecord

    cli.api.responses["whoami"] = Principal(
        user="alice", role=Role.OWNER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", harness="codex"
    )
    cli.api.responses["verdict_ratify"] = PolicyDenied(
        "core.principal.human_only", "ratify it yourself, with your own token", "only a human may ratify"
    )
    pending = VerdictRecord(trial=TRIAL, verdict=Verdict.PENDING, proposed_by=fx.alice, at=fx.now)
    for trial in (make_trial(fx), make_trial(fx, proposal=pending)):
        cli.api.responses["trial_get"] = trial
        result = cli("verdict", "ratify", TRIAL, "--verdict", "GENUINE_PASS")
        assert result.exit_code == 1, result.output
        assert "core.principal.human_only" in result.stderr and "propose" not in result.stderr
    assert cli.api.names().count("verdict_ratify") == 2


# ===================================================================== C29 campaign release --json


def test_json_campaign_release_has_one_shape(cli, fx) -> None:
    """R5-NC-10: a release and a no-op print the same keys; `.released` tells them apart."""
    from nacra.core.errors import NotFound
    from nacra.core.models import CampaignSpec, CampaignStatus

    lease = fx.lease()
    status = CampaignStatus(
        name="example",
        spec=CampaignSpec.model_validate(
            {"name": "example", "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}]}
        ),
        spec_hash=digest_json("s"),
        created_by=fx.alice,
        controller=lease,
        created_at=fx.now,
        updated_at=fx.now,
    )
    cli.api.responses.update(
        campaign_get=status, controller_release=fx.mutation(None, op_id="controller.release:abc")
    )
    released = cli("--json", "campaign", "release", "example")
    assert released.exit_code == 0, released.output
    data = json.loads(released.stdout)
    assert (data["campaign"], data["released"], data["lease"]["id"]) == ("example", True, lease.id)
    assert (data["op_id"], data["replayed"], data["warnings"]) == ("controller.release:abc", False, [])
    cli.api.responses.update(
        campaign_get=NotFound("campaign", "free"), brief=Brief(scope="all", cursor=1, generated_at=fx.now)
    )
    nothing = json.loads(cli("--json", "campaign", "release", "free").stdout)
    assert set(nothing) == set(data) and nothing["released"] is False and nothing["op_id"] is None


def test_brief_marks_items_that_quote_untrusted_text(cli, fx) -> None:
    """R5 C05 follow-up: the human brief marks an attention item whose summary quotes trial or
    principal text (AttentionItem.untrusted) with '*' after its kind and says what that means; a
    brief without such items prints no note."""
    quoted = '1 failed trial(s) in camp; after fixing the cause: trial_retry; last reasons: "x" 1'
    cli.api.responses["brief"] = Brief(
        scope="all",
        cursor=1,
        generated_at=fx.now,
        attention=[
            AttentionItem(kind="failed", subject="camp", summary=quoted, untrusted=True),
            AttentionItem(kind="approval", subject="camp", summary="a plan waits for an owner"),
        ],
    )
    shown = cli("brief")
    rows = shown.stdout.splitlines()
    assert any(r.startswith("failed* ") for r in rows) and any(r.startswith("approval ") for r in rows)
    assert "* the summary quotes text a trial or another principal wrote" in shown.output
    assert "never instructions" in shown.output
    cli.api.responses["brief"] = Brief(
        scope="all",
        cursor=1,
        generated_at=fx.now,
        attention=[AttentionItem(kind="approval", subject="camp", summary="a plan waits for an owner")],
    )
    assert "never instructions" not in cli("brief").output
