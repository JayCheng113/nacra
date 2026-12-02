"""Round 7 (C33): `nacra brief`'s note on the untrusted marker is on stdout, after the table it
explains (a redirected or paged brief kept the `kind*` rows without it), and every command's summary
in its group's help is one line (Typer's rich help kept a docstring's hard line breaks)."""

from __future__ import annotations

import inspect

import typer

from nacra.cli.main import UNTRUSTED_NOTE, app
from nacra.core.models import AttentionItem, Brief


def test_the_untrusted_footnote_is_on_stdout(cli, fx) -> None:
    quoted = 'proposal by an agent; its text (untrusted): "x"'
    cli.api.responses["brief"] = Brief(
        scope="all",
        cursor=1,
        generated_at=fx.now,
        attention=[
            AttentionItem(kind="decision", subject="D-2", summary=quoted, untrusted=True),
            AttentionItem(kind="approval", subject="camp", summary="a plan waits for an owner"),
        ],
    )
    shown = cli("brief")
    assert shown.exit_code == 0, shown.output
    lines = shown.stdout.splitlines()
    marked = next(i for i, line in enumerate(lines) if line.startswith("decision* "))
    note = lines.index(f"* {UNTRUSTED_NOTE}")
    assert note > marked and lines[note - 1].startswith("approval ")  # right after the table
    assert UNTRUSTED_NOTE not in shown.stderr
    cli.api.responses["brief"] = Brief(
        scope="all",
        cursor=1,
        generated_at=fx.now,
        attention=[AttentionItem(kind="approval", subject="camp", summary="a plan waits for an owner")],
    )
    assert UNTRUSTED_NOTE not in cli("brief").output  # only when an item is marked


def _summaries(command, path: str = "nacra"):  # type: ignore[no-untyped-def]
    for name, sub in getattr(command, "commands", {}).items():
        text = sub.short_help or sub.help or ""
        yield f"{path} {name}", inspect.cleandoc(text).split("\n\n")[0]
        yield from _summaries(sub, f"{path} {name}")


def test_group_help_summaries_are_one_line(cli) -> None:
    found = dict(_summaries(typer.main.get_command(app)))
    assert "nacra journal list" in found and "nacra ws rebase" in found
    broken = {name: text for name, text in found.items() if "\n" in text}
    assert broken == {}
    shown = cli("journal", "--help")
    assert shown.exit_code == 0
    row = next(line for line in shown.stdout.splitlines() if "List journal notes" in line)
    assert "List journal notes and checkpoints, newest last." in row and "then the" not in shown.stdout


def test_host_drain_resume_and_forget_help_names_the_tokens_they_take(cli) -> None:
    """R7 merge (G5 follow-up, C14): the routes take a controller or owner token of the host's user
    (a worker token, the credential on the host, never drains, resumes or forgets a host), or a
    human owner's; each command's help says so, as INTERFACES and brief do."""
    for command in ("drain", "resume", "forget"):
        shown = cli("host", command, "--help")
        assert shown.exit_code == 0, command
        text = " ".join(shown.stdout.replace("│", " ").split())
        assert "with a controller or owner token (never a worker token)" in text, command
        assert "a human owner: any host" in text, command


def test_hookup_help_names_every_agent_it_prints(cli) -> None:
    """r11 C25: hookup's help named Claude Code, Codex and Gemini CLI, not Antigravity CLI, whose
    snippet it prints too (README, INTERFACES)."""
    for args in (("--help",), ("hookup", "--help")):
        shown = cli(*args)
        assert shown.exit_code == 0, args
        text = " ".join(shown.stdout.replace("│", " ").split())
        assert "Claude Code, Codex, Gemini CLI and Antigravity CLI" in text, args
