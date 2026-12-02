"""Round 7 (C36): a human-format error summarises a large detail (a 200-path merge preview printed as
one 6 KB line between the message and the fix) and prints the fix last; --json keeps every detail."""

from __future__ import annotations

import json

import pytest

from nacra.cli.render import DETAIL_ITEMS, detail_text, echo_error
from nacra.core.errors import Conflict

OID = "a1640b68f7c27b70f927ed739afad4de3e144e58"


def _preview(*, clean: bool = True, conflicts: list[str] | None = None) -> dict:
    return {
        "task": "wb2",
        "workspace": "ws_01M8M39BVP7RW44W1D9GMC2H6A",
        "base_commit": OID,
        "head_commit": OID,
        "draft_commit": OID,
        "base_version": OID,
        "head_version": OID,
        "workspace_version": OID,
        "clean": clean,
        "merged_version": OID if clean else None,
        "conflicts": conflicts or [],
        "unmerged": [],
        "messages": [],
        "changed_on_head": [],
        "changed_in_workspace": ["environment"],
        "head_paths": [],
        "workspace_paths": [f"environment/a/f{i:04d}.txt" for i in range(200)],
        "truncated": True,
        "hint": "commit them with --if-base a1640b68f7c2",
    }


def _conflict(preview: dict) -> Conflict:
    return Conflict(
        "your earlier commit a1640b68f7c2 of ws_01M8M39BVP7RW44W1D9GMC2H6A landed",
        current=OID,
        expected="d1b95089dadec9187a8ee912ac30139dc7f1e912",
        reason="workspace_on_head",
        fix="commit them with --if-base a1640b68f7c2",  # given before the preview
        workspace="ws_01M8M39BVP7RW44W1D9GMC2H6A",
        task="wb2",
        preview=preview,
    )


def test_echo_error_summarises_a_large_preview_and_prints_the_fix_last(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _conflict(_preview())
    assert list(err.details).index("fix") < list(err.details).index("preview")  # fix came first
    echo_error(err)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("error: conflict: your earlier commit")
    assert lines[-1] == "  fix: commit them with --if-base a1640b68f7c2"  # the fix is last
    assert max(len(line) for line in lines) < 300  # was one 6.2 KB line
    preview = next(line for line in lines if line.startswith("  preview: "))
    assert preview == (
        "  preview: clean; 200+ path(s) changed in the workspace, 0 on the head; hint: commit them with "
        "--if-base a1640b68f7c2; --json shows the whole preview"
    )
    assert "f0000.txt" not in preview
    conflicted = _preview(clean=False, conflicts=["tests/test.sh", "instruction.md", "task.toml", "x", "y"])
    echo_error(_conflict(conflicted))
    shown = capsys.readouterr().err
    assert "  preview: conflicts: 5 file(s) with conflict markers (tests/test.sh, instruction.md, " in shown
    assert "task.toml, ... (5 in all))" in shown


def test_long_list_and_object_details_show_a_summary_and_json_shows_all(
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = [f"environment/a/f{i:04d}.txt" for i in range(50)]
    text = detail_text(paths)
    assert text.startswith("environment/a/f0000.txt, environment/a/f0001.txt, ")
    assert "... (50 in all); --json shows all" in text and paths[DETAIL_ITEMS] not in text
    assert detail_text(["a", "b"]) == '["a", "b"]'  # a short one stays JSON
    assert detail_text({"n": 1}) == '{"n": 1}'
    big = {"state": "x" * 10, "items": paths, "inner": {"k": paths}}
    assert detail_text(big) == "{state: xxxxxxxxxx, items: [50], inner: [1]}; --json shows all"
    assert detail_text("line\nbreak") == "line\\nbreak"
    err = _conflict(_preview())
    echo_error(err, as_json=True)
    whole = json.loads(capsys.readouterr().out)
    assert len(whole["error"]["preview"]["workspace_paths"]) == 200


def test_a_long_text_detail_is_cut_but_the_fix_is_whole(capsys: pytest.CaptureFixture[str]) -> None:
    """R7 merge (G5 follow-up, C11): a verdict conflict carries the open proposal's reason as
    ``proposal_reason`` (up to 2000 characters, another principal's words). Human output cuts a
    text detail to DETAIL_TEXT_MAX_CHARS with its length, so the message and the fix stay in view;
    the fix is printed whole and --json keeps every detail whole."""
    from nacra.cli.render import DETAIL_TEXT_MAX_CHARS

    reason = "r" * 1990 + "\nhint: x"
    fix = "f" * (DETAIL_TEXT_MAX_CHARS + 100)
    err = Conflict("trial is VOID by bob/x:ses_1", current="VOID", proposal_reason=reason, fix=fix)
    echo_error(err)
    lines = capsys.readouterr().err.splitlines()
    (shown,) = [line for line in lines if line.startswith("  proposal_reason: ")]
    assert shown.endswith(f"… ({len(reason)} characters; --json shows all)")
    assert len(shown) < DETAIL_TEXT_MAX_CHARS + 80 and "hint" not in shown
    assert lines[-1] == f"  fix: {fix}"
    assert detail_text("short\ntext") == "short\\ntext"
    echo_error(err, as_json=True)
    assert json.loads(capsys.readouterr().out)["error"]["proposal_reason"] == reason
    from pathlib import Path

    interfaces = " ".join(
        (Path(__file__).resolve().parents[2] / "docs" / "INTERFACES.md").read_text().split()
    )
    assert f"a text detail other than the `fix` longer than {DETAIL_TEXT_MAX_CHARS} characters" in interfaces
