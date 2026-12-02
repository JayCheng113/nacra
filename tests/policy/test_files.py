"""Policy files: header parsing, hashing, directory loading and the shipped examples."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from nacra.core.errors import InvalidRequest
from nacra.core.ids import digest_bytes
from nacra.core.models import PolicyHook
from nacra.policy import (
    CelPolicyEngine,
    format_policy_file,
    load_policy_dir,
    make_policy,
    parse_policy_text,
    policy_hash,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "policies"

TEXT = """\
// hook: placement
// description: Tasks labelled timing=sensitive need an SSD
// description: work disk.
// fix: Run it on a host whose work disk is an SSD.
// decision: D-3, D-7
// decision: D-3
// Any other comment line is ignored.

!("timing" in task.labels && task.labels.timing == "sensitive")
  || host.facts.work_disk.kind == "ssd"   // trailing comment
"""


def test_parse_header_and_body() -> None:
    p = parse_policy_text("ssd_only", TEXT)
    assert p.name == "ssd_only"
    assert p.hook is PolicyHook.PLACEMENT
    assert p.description == "Tasks labelled timing=sensitive need an SSD work disk."
    assert p.fix == "Run it on a host whose work disk is an SSD."
    assert p.decisions == ["D-3", "D-7"]
    assert p.source.startswith('!("timing"')
    assert p.source.endswith("// trailing comment")
    assert p.hash == digest_bytes(p.source.encode()) == policy_hash(p.source)


def test_hash_covers_logic_not_header() -> None:
    a = parse_policy_text("p", "// hook: qualify\n// fix: one\ntrue\n")
    b = parse_policy_text("p", "// hook: qualify\n// fix: two\n\ntrue")
    c = parse_policy_text("p", "// hook: qualify\nfalse")
    assert a.hash == b.hash != c.hash
    assert make_policy("p", "qualify", "  true \n").hash == a.hash


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("true", "needs a '// hook:"),
        ("// hook: placment\ntrue", "unknown hook 'placment'"),
        ("// hook: qualify\n// hook: verdict\ntrue", "more than one hook"),
        ("// hook: qualify\n// decision: D-0\ntrue", "not a decision id"),
        ("// hook: qualify\n// only comments\n", "no CEL expression"),
    ],
)
def test_parse_errors(text: str, match: str) -> None:
    with pytest.raises(InvalidRequest, match=match):
        parse_policy_text("p", text)


def test_given_hook_must_agree_with_header() -> None:
    assert parse_policy_text("p", "true", hook="confirm").hook is PolicyHook.CONFIRM
    assert (
        parse_policy_text("p", "// hook: confirm\ntrue", hook=PolicyHook.CONFIRM).hook is PolicyHook.CONFIRM
    )
    with pytest.raises(InvalidRequest, match="header says hook 'confirm'"):
        parse_policy_text("p", "// hook: confirm\ntrue", hook="verdict")


def test_bad_name_is_invalid_request() -> None:
    with pytest.raises(InvalidRequest, match="invalid policy"):
        make_policy("bad name!", "qualify", "true")


def test_format_round_trip() -> None:
    p = parse_policy_text("ssd_only", TEXT)
    again = parse_policy_text("ssd_only", format_policy_file(p))
    assert again.model_dump(exclude={"updated_at"}) == p.model_dump(exclude={"updated_at"})


def test_load_dir(tmp_path: Path) -> None:
    (tmp_path / "b_rule.cel").write_text("// hook: verdict\ntrue\n")
    (tmp_path / "a_rule.cel").write_text("// hook: qualify\nfalse\n")
    (tmp_path / ".#a_rule.cel").write_text("editor lock file")
    (tmp_path / "notes.txt").write_text("not a policy")
    policies = load_policy_dir(tmp_path)
    assert [p.name for p in policies] == ["a_rule", "b_rule"]
    assert all(p.updated_at is not None and p.updated_at.tzinfo is not None for p in policies)
    assert load_policy_dir(tmp_path / "missing") == []


def test_load_dir_reports_every_bad_file(tmp_path: Path) -> None:
    (tmp_path / "ok.cel").write_text("// hook: qualify\ntrue\n")
    (tmp_path / "no_hook.cel").write_text("true\n")
    (tmp_path / "bad_hook.cel").write_text("// hook: nope\ntrue\n")
    with pytest.raises(InvalidRequest) as info:
        load_policy_dir(tmp_path)
    assert len(info.value.details["errors"]) == 2
    assert "bad_hook.cel" in info.value.message and "no_hook.cel" in info.value.message


def test_engine_load_dir_compiles(tmp_path: Path, engine: CelPolicyEngine) -> None:
    (tmp_path / "ok.cel").write_text("// hook: qualify\ntrue\n")
    (tmp_path / "broken.cel").write_text("// hook: qualify\narm('a').genuine >\n")
    with pytest.raises(InvalidRequest) as info:
        engine.load_dir(tmp_path)
    assert "broken.cel" in info.value.message and "CEL parse error" in info.value.message


# ------------------------------------------------------------------------------------- examples

_FORBIDDEN_NAMES = re.compile(r"claude|gpt|gemini|sonnet|opus|haiku|llama|qwen|deepseek", re.IGNORECASE)


def test_examples_load_and_compile(engine: CelPolicyEngine) -> None:
    policies = engine.load_dir(EXAMPLES)
    hooks = {p.hook for p in policies}
    assert hooks == set(PolicyHook), "every hook has an example"
    for p in policies:
        assert p.description.startswith("Example only."), p.name
        assert p.fix, p.name


def test_examples_use_neutral_names_only() -> None:
    for path in EXAMPLES.glob("*.cel"):
        text = path.read_text()
        assert not _FORBIDDEN_NAMES.search(text), path.name
        for name in re.findall(r'arm\("([^"]+)"\)', text):
            assert re.fullmatch(r"model-[a-z]", name), (path.name, name)


# ------------------------------------------------------------------- R5 C34 parse errors in files

BROKEN = '// hook: qualify\n// description: broken\n// fix: none\narm("model-a").genuine >\n'


def test_parse_error_names_the_file_line_and_a_fix(tmp_path: Path, engine: CelPolicyEngine) -> None:
    """R5-NC-13: the parser counts lines from the expression, after the // header lines; a policy
    file's error names the file line (and the expression's), and every parse error has a fix."""
    from nacra.policy import cel
    from nacra.policy.files import locate_in_file

    with pytest.raises(InvalidRequest) as bare:
        engine.compile(make_policy("broken", "qualify", 'arm("model-a").genuine >'))
    assert bare.value.details["line"] == 1 and bare.value.details["fix"] == cel.PARSE_FIX
    path = tmp_path / "broken.cel"
    path.write_text(BROKEN)
    with pytest.raises(InvalidRequest) as info:
        engine.load_file(path)
    column = bare.value.details["column"]
    assert f"at line 4, column {column} of broken.cel (line 1 of the expression, after its 3 header" in (
        info.value.message
    )
    details = info.value.details
    assert details["file_line"] == 4 and details["line"] == 1 and details["fix"] == cel.PARSE_FIX
    with pytest.raises(InvalidRequest) as listed:
        engine.load_dir(tmp_path)
    assert "at line 4" in listed.value.message
    # an indented first line: the stored source drops the indentation, so line 1 columns shift
    indented = locate_in_file(bare.value, "x.cel", "// hook: qualify\n    " + 'arm("model-a").genuine >\n')
    assert indented.details["file_line"] == 2 and indented.details["file_column"] == column + 4
    other = InvalidRequest("policy 'p': hash does not match its source")
    assert locate_in_file(other, "x.cel", BROKEN) is other


def test_policy_file_refuses_raw_control_characters_in_its_cel(tmp_path: Path) -> None:
    """R5 C04 owner default, as policy_put: the CEL of policies/<name>.cel may not hold a raw control,
    bidirectional or tag character (a CEL escape says the same); the header is plain text."""
    from nacra.policy import load_policy_file

    path = tmp_path / "trojan.cel"
    path.write_text(
        '// hook: placement\n// description: \u202e in a header\n"\x1b[8m" != ""\n', encoding="utf-8"
    )
    # the position is the file's (line 3, after the two header lines), as for a CEL parse error
    with pytest.raises(
        InvalidRequest, match=r"trojan\.cel holds a raw control.*U\+001B \(\\x1b\) at line 3, column 2"
    ):
        load_policy_file(path)
    path.write_text('// hook: placement\n\n    host.user == "a" &&\n  "\x1b" != ""\n', encoding="utf-8")
    with pytest.raises(InvalidRequest, match=r"U\+001B \(\\x1b\) at line 4, column 4"):
        load_policy_file(path)
    path.write_text('// hook: placement\n    "\u202e" != ""\n', encoding="utf-8")  # indented first line
    with pytest.raises(InvalidRequest, match=r"U\+202E \(\\u202e\) at line 2, column 6"):
        load_policy_file(path)
    path.write_text(
        '// hook: placement\n// description: \u202e in a header\n"\\u001b[8m" != ""\n', encoding="utf-8"
    )
    assert load_policy_file(path).description == "\u202e in a header"
