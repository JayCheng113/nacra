"""Tool result text: the text content block escapes unsafe characters (R6 C13)."""

from __future__ import annotations

import json

from nacra.core.errors import PolicyDenied
from nacra.core.models import Brief
from nacra.mcp.results import error_result, ok_result
from nacra.mcp.shaping import json_size

RAW = "a‮b\u009bc⁦d⁩e"  # a bidi override, a C1 control, a bidi isolate and its end


def test_tool_text_escapes_bidi_c1_and_format_characters() -> None:
    brief = Brief(scope=RAW, cursor=0, generated_at="2026-01-01T00:00:00Z", hints=["‍ ok é"])
    result = ok_result(brief)
    text = result.content[0].text
    for ch in ("‮", "\u009b", "⁦", "⁩"):
        assert ch not in text
    assert "\\u202e" in text and "\\u009b" in text and "\\u2066" in text and "\\u2069" in text
    assert "‍ ok é" in text  # the zero-width joiner and other text stay as they are
    assert json.loads(text) == result.structured_content  # the same values
    assert result.structured_content["scope"] == RAW  # the structured content is unchanged
    err = error_result(PolicyDenied(rule="r", fix=f"ask {RAW}"))
    assert "‮" not in err.content[0].text
    assert json.loads(err.content[0].text)["error"]["fix"] == f"ask {RAW}"


def test_the_result_cap_counts_the_escaped_text() -> None:
    brief = Brief(scope="all", cursor=0, generated_at="2026-01-01T00:00:00Z", hints=["\u009b" * 400])
    size = len(ok_result(brief).content[0].text.encode("utf-8"))
    assert json_size(brief) == size  # what the shaping measures is what the text takes
    assert ok_result(brief, max_bytes=size).is_error is False
    assert ok_result(brief, max_bytes=size - 1).is_error
