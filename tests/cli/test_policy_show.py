"""Round 6 (C34): `policy show` says what a round trip through `policy put` changes: escapes in the
CEL give another source hash; escapes or line breaks in the description or fix change only that
stored text (the CEL and its hash are unchanged)."""

from __future__ import annotations

from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.core.models import PolicyHook
from nacra.policy.files import make_policy, parse_policy_text


def _show(cli, name: str):
    return CliRunner().invoke(app, ["policy", "show", name], obj=CliState(runtime=cli.runtime))


def test_header_only_escapes_say_the_source_hash_is_unchanged(cli) -> None:
    policy = make_policy(
        "escdesc",
        PolicyHook.PLACEMENT,
        "true",
        description="lab \x1b[31mRED‮\x07 second line",
        fix="ask \x1balice",
        version=1,
    )
    cli.api.responses["policy_list"] = [policy]
    shown = _show(cli, "escdesc")
    assert shown.exit_code == 0, shown.output
    assert shown.stdout.splitlines()[1] == (
        "// the description and fix below: 4 control or bidirectional character(s) as the text of their "
        "escape; putting this file again stores this one-line text as the description and fix (the CEL "
        "and its source hash are unchanged)"
    )
    assert "another source hash" not in shown.stdout and "another source hash" not in shown.stderr
    assert "note: policy escdesc's description and fix are shown as one escaped line" in shown.stderr
    again = parse_policy_text("escdesc", shown.stdout)
    assert again.hash == policy.hash  # what the note says: the same source hash
    assert again.description == "lab \\u001b[31mRED\\u202e\\u0007 second line"
    assert again.fix == "ask \\u001balice"


def test_only_a_line_break_in_the_fix_is_named_too(cli) -> None:
    # a record stored before puts joined the lines of a description or fix
    policy = make_policy("brk", PolicyHook.PLACEMENT, "true", description="plain", version=3)
    cli.api.responses["policy_list"] = [policy.model_copy(update={"fix": "a\r\nb"})]
    shown = _show(cli, "brk")
    assert shown.stdout.splitlines()[1] == (
        "// the fix below: line breaks and runs of whitespace as single spaces; putting this file again "
        "stores this one-line text as the fix (the CEL and its source hash are unchanged)"
    )
    assert "CEL escapes" not in shown.stdout


def test_a_policy_with_nothing_to_rewrite_has_no_note(cli) -> None:
    policy = make_policy("plain", PolicyHook.PLACEMENT, "true", description="fine", fix="none", version=1)
    cli.api.responses["policy_list"] = [policy]
    shown = _show(cli, "plain")
    assert "note:" not in shown.stderr and not [ln for ln in shown.stdout.splitlines() if " below" in ln]
