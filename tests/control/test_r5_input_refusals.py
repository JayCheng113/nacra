"""R5 C04 owner default: a new policy source refuses raw control, bidirectional and tag
characters (they can be written as CEL escapes); its description and fix are plain text, shown
escaped by the CLI, and are not refused."""

from __future__ import annotations

import pytest
from control_fakes import ALICE

from nacra.core.errors import InvalidRequest
from nacra.core.models import PolicyHook


@pytest.mark.parametrize("source", ['"\x1b[8mhidden\x1b[0m" != ""', 'host.user == "\u202ealice\u2066"'])
def test_policy_put_refuses_raw_control_and_bidi_characters_in_the_source(env, source: str) -> None:
    api = env.api(ALICE)
    with pytest.raises(InvalidRequest) as caught:
        api.policy_put("trojan", PolicyHook.PLACEMENT, source, env.op())
    assert "policy 'trojan' holds a raw control, bidirectional or tag character" in caught.value.message
    assert caught.value.details["field"] == "source" and "CEL escape" in caught.value.details["fix"]
    assert all(p.name != "trojan" for p in api.policy_list())


def test_policy_put_takes_ordinary_text_with_joiners_in_a_comment_and_a_literal(env) -> None:
    """R5 review: every format character was refused, so a Persian comment (a zero-width non-joiner)
    or an emoji ZWJ sequence in a string literal could not be put."""
    api = env.api(ALICE)
    source = (
        'host.labels.team != "\U0001f469\u200d\U0001f4bb" // \u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645'
    )
    put = api.policy_put("joiners", PolicyHook.PLACEMENT, source, env.op())
    assert put.result.version == 1 and "\u200c" in put.result.source and "\u200d" in put.result.source


def test_policy_put_names_the_line_of_a_raw_character_in_the_text_it_was_sent(env) -> None:
    """A source sent with its header lines (a whole policy file's text) counts the position of the
    refused character in that text, as a CEL parse error does; a bare one-line source by position."""
    api = env.api(ALICE)
    with pytest.raises(InvalidRequest, match=r"U\+001B \(\\x1b\) at line 3, column 2"):
        sent = '// hook: placement\n// fix: f\n"\x1b" != ""'
        api.policy_put("trojan", PolicyHook.PLACEMENT, sent, env.op())
    with pytest.raises(InvalidRequest, match=r"U\+001B \(\\x1b\) at position 2"):
        api.policy_put("trojan", PolicyHook.PLACEMENT, '"\x1b" != ""', env.op())


def test_policy_put_takes_the_escaped_source_and_plain_text_metadata(env) -> None:
    api = env.api(ALICE)
    put = api.policy_put(
        "trojan",
        PolicyHook.PLACEMENT,
        '"\\u001b[8mhidden\\u001b[0m" != "\\u202e"',
        env.op(),
        description="א\u200f right-to-left text with a mark",
    )
    assert put.result.version == 1 and "\u200f" in put.result.description
