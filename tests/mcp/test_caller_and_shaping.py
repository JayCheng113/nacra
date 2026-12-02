"""Caller extraction, result shaping, spec parsing and hookup snippets."""

from __future__ import annotations

import base64
import json

import pytest
from pydantic import SecretStr

from nacra.core.api import EventPage, Mutation, QueryResult, RolloutChunk
from nacra.core.config import ServerConfig
from nacra.core.errors import InvalidRequest, PolicyDenied, Unauthorized
from nacra.core.models import AttentionItem, Brief
from nacra.mcp.caller import Caller, bearer_token, caller_from_headers
from nacra.mcp.hookup import format_hookup, hookup_snippets, mcp_url
from nacra.mcp.http import transport_security_for
from nacra.mcp.results import REDACTED, error_result, ok_result
from nacra.mcp.shaping import (
    CHARS_PER_TOKEN,
    MAX_SPEC_CHARS,
    OMITTED_KEY,
    cap_rollout_chunk,
    event_page_view,
    fit_brief,
    fit_event_page,
    fit_plan,
    fit_query,
    json_size,
    parse_campaign_spec,
    require_op_id,
    require_read_only_sql,
    shorten_event,
)
from nacra.mcp.views import EVENTS_CUT_HINT

TOKEN = "sk-test-FAKE-0123456789abcdef"
SES = "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"

# ==================================================================================== caller


def test_no_headers_is_an_empty_caller() -> None:
    assert caller_from_headers(None) == Caller()


def test_bearer_token_session_and_harness() -> None:
    caller = caller_from_headers(
        {"Authorization": f"Bearer {TOKEN}", "X-Nacra-Session": SES, "X-Nacra-Harness": "codex"}
    )
    assert caller.token is not None and caller.token.get_secret_value() == TOKEN
    assert (caller.session, caller.harness) == (SES, "codex")
    assert TOKEN not in repr(caller)
    assert caller.secret_values() == [TOKEN]


@pytest.mark.parametrize("value", ["Basic abc", "Bearer", "Bearer  "])
def test_non_bearer_authorization_is_unauthorized(value: str) -> None:
    with pytest.raises(Unauthorized):
        bearer_token({"authorization": value})


def test_bad_session_and_harness_headers_are_invalid() -> None:
    with pytest.raises(InvalidRequest):
        caller_from_headers({"x-nacra-session": "not-a-session"})
    with pytest.raises(InvalidRequest):
        caller_from_headers({"x-nacra-session": "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"})
    with pytest.raises(InvalidRequest):
        caller_from_headers({"x-nacra-harness": "h" * 65})


def test_bad_session_header_has_a_fix() -> None:
    """R4-MCP-16: /mcp refuses a malformed X-Nacra-Session before the control plane sees it; the
    refusal names the header and what to send instead, as the control plane's own check does."""
    for headers in ({"x-nacra-session": "not-a-session"}, {"x-nacra-harness": "h" * 65}):
        with pytest.raises(InvalidRequest) as err:
            caller_from_headers(headers)
        assert err.value.details["fix"].startswith("omit the header"), headers
        assert err.value.details["field"].lower() == next(iter(headers))
    with pytest.raises(InvalidRequest) as err:
        caller_from_headers({"x-nacra-session": "ses_short"})
    assert "26-character ULID (nacra mcp --session)" in err.value.details["fix"]


def test_mcp_session_ids_do_not_pick_the_agent_session() -> None:
    """A reconnect (new Mcp-Session-Id) is the same agent: the session comes from the token."""
    assert caller_from_headers({"mcp-session-id": "abc"}).session is None
    explicit = caller_from_headers({"mcp-session-id": "abc", "x-nacra-session": SES})
    assert explicit.session == SES


# =================================================================================== results


def test_results_redact_the_callers_token() -> None:
    brief = Brief(scope=f"leak {TOKEN}", cursor=0, generated_at="2026-01-01T00:00:00Z")
    ok = ok_result(brief, [TOKEN])
    assert TOKEN not in ok.content[0].text
    assert ok.structured_content["scope"] == f"leak {REDACTED}"
    err = error_result(PolicyDenied(rule="r", fix=f"use {TOKEN}"), [TOKEN])
    assert err.is_error and TOKEN not in json.dumps(err.structured_content)
    assert err.structured_content["error"]["rule"] == "r"


# =================================================================================== shaping


def test_fit_brief_is_a_no_op_when_it_fits() -> None:
    brief = Brief(scope="all", cursor=3, generated_at="2026-01-01T00:00:00Z", hints=["a"])
    assert fit_brief(brief, 2000) is brief


def test_fit_brief_trims_least_important_first(fx) -> None:
    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    bob = fx.tokens["sk-test-FAKE-bob-agent"]
    brief = Brief(
        scope="all",
        cursor=3,
        generated_at=fx.now,
        progress={f"c{i}": {"total": i, "states": {"queued": i}} for i in range(5)},
        my_leases=[fx.lease(alice, "campaign:mine")],
        others_leases=[fx.lease(bob, f"campaign:o{i}") for i in range(30)],
        hints=["first hint", "second hint"],
    )
    fitted = fit_brief(brief, 1000)
    assert fitted.truncated
    assert len(json.dumps(fitted.model_dump(mode="json"), separators=(",", ":"))) <= 1000 * CHARS_PER_TOKEN
    assert len(fitted.my_leases) == 1 and len(fitted.progress) == 5
    assert fitted.hints[0] == "first hint" and "budget_tokens=1000" in fitted.hints[-1]
    assert 0 < len(fitted.others_leases) < 30


def test_fit_brief_trims_progress_before_attention(fx) -> None:
    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    bob = fx.tokens["sk-test-FAKE-bob-agent"]
    attention = [
        AttentionItem(kind="proposal", subject=f"tr_{n}", actor=bob, summary=f"proposal {n} " + "p" * 80)
        for n in range(4)
    ]
    attention += [
        AttentionItem(
            kind="approval", subject="pl_1", actor=alice, summary="plan for c0 (+9/-0) needs an owner"
        ),
        AttentionItem(kind="stale", subject="c1", summary="3 STALE trial(s) in c1"),
    ]
    brief = Brief(
        scope="all",
        cursor=3,
        generated_at=fx.now,
        progress={f"c{i}": {"total": i, "states": {"queued": i, "running": 1}} for i in range(4)},
        attention=attention,
        my_leases=[fx.lease(alice, "campaign:c0")],
        hints=["first hint"],
    )
    fitted = fit_brief(brief, 500)
    assert fitted.truncated
    assert len(json.dumps(fitted.model_dump(mode="json"), separators=(",", ":"))) <= 500 * CHARS_PER_TOKEN
    kinds = [a.kind for a in fitted.attention]
    assert kinds[:2] == ["approval", "proposal"]  # most important kind first, every kind kept
    assert all(a.actor is None for a in fitted.attention)
    assert fitted.attention[0].summary.endswith("needs an owner (by alice)")
    assert set(kinds) == {"approval", "proposal", "stale"}
    assert len(fitted.my_leases) == 1
    tighter = fit_brief(brief, 400)  # progress goes before any attention kind
    assert len(tighter.progress) < 4 and {a.kind for a in tighter.attention} == set(kinds)


def _chunk(data: str, encoding: str = "utf-8") -> RolloutChunk:
    return RolloutChunk(
        trial="tr_x", path="p", offset=0, size=len(data), encoding=encoding, data=data, eof=True
    )


def test_cap_rollout_chunk_never_splits_a_character() -> None:
    capped = cap_rollout_chunk(_chunk("é" * 10), 5)  # 2 bytes each
    assert capped.data == "éé" and capped.eof is False
    filled = cap_rollout_chunk(_chunk("abc"), 3)
    assert filled.data == "abc" and filled.next_offset == 3  # next_offset is always set
    same = filled.model_copy()
    assert cap_rollout_chunk(same, 3) is same


def test_cap_rollout_chunk_smaller_than_a_character_still_advances() -> None:
    """Round 8 C13 follow-up: a cap smaller than the first character gave empty utf-8 data with
    next_offset == offset (a reader paging by it never advanced); its raw bytes come as base64."""
    text = "\u20ac" * 3  # 3 bytes each
    for cap in (1, 2):
        capped = cap_rollout_chunk(_chunk(text), cap)
        assert capped.encoding == "base64" and base64.b64decode(capped.data) == text.encode()[:cap]
        assert capped.next_offset == cap and capped.eof is False
    whole = cap_rollout_chunk(_chunk(text), 4)
    assert whole.encoding == "utf-8" and whole.data == "\u20ac" and whole.next_offset == 3


def test_cap_rollout_chunk_base64() -> None:
    capped = cap_rollout_chunk(_chunk(base64.b64encode(bytes(range(100))).decode(), "base64"), 10)
    assert base64.b64decode(capped.data) == bytes(range(10))
    with pytest.raises(InvalidRequest):
        cap_rollout_chunk(_chunk("!!not base64!!", "base64"), 10)


def test_parse_campaign_spec_accepts_yaml_and_objects() -> None:
    text = "name: demo\narms:\n  - name: model-a\n    harness: {kind: command, command: [run]}\n"
    from_text = parse_campaign_spec(text)
    from_obj = parse_campaign_spec(
        {"name": "demo", "arms": [{"name": "model-a", "harness": {"kind": "command", "command": ["run"]}}]}
    )
    assert from_text == from_obj
    with pytest.raises(InvalidRequest, match="mapping"):
        parse_campaign_spec("- just\n- a list\n")
    with pytest.raises(InvalidRequest, match="longer"):
        parse_campaign_spec("x" * 300_000)


def test_yaml_alias_expansion_is_bounded() -> None:
    """R4-3: a spec text under the length cap whose aliases repeat one large arm hundreds of times is
    refused before schema validation (memory stays near the text size), as is an anchor that
    contains itself; aliases that expand to a spec of ordinary size still work."""
    import tracemalloc

    env_map = ", ".join(f"E{i}: v" for i in range(300))
    arm = (
        "{name: arm-a, harness: {kind: command, command: [python3, a.py]}, model: m, env: {" + env_map + "}}"
    )
    arms = ", ".join(["*a"] * 400)
    bomb = f"x-base: &a {arm}\nname: bomb\ntasks: {{labels: {{suite: toy}}}}\narms: [{arms}]\n"
    assert len(bomb) < 10_000
    tracemalloc.start()
    try:
        with pytest.raises(InvalidRequest) as info:
            parse_campaign_spec(bomb)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "aliases" in info.value.message and info.value.details["max_chars"] == MAX_SPEC_CHARS
    assert "fewer aliases" in info.value.details["fix"]
    assert peak < 200 * len(bomb)  # no per-alias validation: about the parsed text, not 400 arms
    with pytest.raises(InvalidRequest, match="aliases"):
        parse_campaign_spec("name: &n [*n]\n")  # contains itself

    shared = (
        "name: demo\narms:\n"
        "  - {name: a, harness: {kind: command, command: [run]}, env: &env {MODE: fast}}\n"
        "  - {name: b, harness: {kind: command, command: [run]}, env: *env}\n"
    )
    assert [a.env for a in parse_campaign_spec(shared).arms] == [{"MODE": "fast"}, {"MODE": "fast"}]


def test_a_self_referential_anchor_with_many_aliases_is_refused_in_bounded_memory() -> None:
    """R4 review: an anchor that holds itself many times (``&n [*n, *n, ...]``) pushed every alias
    on each step of the expansion count while charging only its brackets, so 12 KB of text needed
    gigabytes. Items are now charged when pushed and pushed only within the budget: the stack stays
    under the limit and the text is refused in about the memory of the text itself."""
    import tracemalloc

    from nacra.mcp.shaping import _expanded_chars

    text = "name: x\narms: &n [" + ", ".join(["*n"] * 100) + "]\n"
    tracemalloc.start()
    try:
        with pytest.raises(InvalidRequest, match="aliases"):
            parse_campaign_spec(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024, peak

    looped: list = []
    looped.extend([looped] * 1000)
    tracemalloc.start()
    try:
        assert _expanded_chars(looped, 2000) > 2000
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 64 * 1024, peak  # at most one copy of its 1000 items on the stack
    # a mapping 2, key "a" 2, a list 2, "bc" 3, 1 two: the counts are what they were
    assert _expanded_chars({"a": ["bc", 1]}, 100) == 2 + 2 + 2 + 3 + 2


async def test_deeply_nested_spec_is_invalid_not_internal(control) -> None:
    """RT5-8: a 6 KB spec nested 3000 deep made PyYAML raise RecursionError: MCP answered internal and
    the CLI (which shares parse_campaign_spec) printed a traceback. The nesting is bounded while the
    YAML is composed, so it is invalid with a fix, however deep."""
    from mcp import Client

    from nacra.core.yaml_load import YAML_MAX_DEPTH
    from nacra.mcp import build_server, static_provider

    head = "version: 1\nname: x\ntasks: {names: [toy]}\nparams: {a: "
    for depth in (100, 500, 3000, 60_000):
        text = head + "[" * depth + "]" * depth + "}\n"
        if len(text) > MAX_SPEC_CHARS:
            continue
        with pytest.raises(InvalidRequest) as err:
            parse_campaign_spec(text)
        assert err.value.message.startswith(
            f"campaign spec nests deeper than {YAML_MAX_DEPTH} levels at line 4"
        )
        assert (
            err.value.details["fix"].startswith("flatten the spec") and err.value.details["max_depth"] == 64
        )
    deep = head + "[" * 3000 + "]" * 3000 + "}\n"
    async with Client(build_server(static_provider(control))) as client:
        result = await client.call_tool("campaign_apply", {"spec": deep, "op_id": "campaign.apply:deep"})
    assert result.is_error and result.structured_content["error"]["code"] == "invalid"
    shallow = head + "[" * 30 + "]" * 30 + "}\n"  # within the bound: an ordinary schema error
    with pytest.raises(InvalidRequest, match="campaign spec is invalid"):
        parse_campaign_spec(shallow)


def test_parse_campaign_spec_rejects_secret_env_without_echoing_it() -> None:
    spec = {
        "name": "demo",
        "arms": [
            {
                "name": "a",
                "harness": {"kind": "command", "command": ["run"]},
                "env": {"OPENAI_API_KEY": "sk-test-FAKE-value-0000"},
            }
        ],
    }
    with pytest.raises(InvalidRequest) as info:
        parse_campaign_spec(spec)
    assert "sk-test-FAKE-value" not in json.dumps(info.value.to_dict())
    assert info.value.details["errors"][0]["loc"] == "arms.0.env"


@pytest.mark.parametrize(
    "sql",
    [
        "select 1",
        "  SELECT * FROM trials",
        "with x as (select 1) select * from x",
        "/* c */ -- d\n(select 1)",
        "describe trials",  # R6 C31
    ],
)
def test_read_only_sql_allowed(sql: str) -> None:
    require_read_only_sql(sql)


@pytest.mark.parametrize(
    "sql", ["delete from trials", "COPY trials TO 'x'", "-- select\nattach 'x'", "pragma x"]
)
def test_other_sql_rejected(sql: str) -> None:
    with pytest.raises(InvalidRequest) as info:
        require_read_only_sql(sql)
    assert info.value.details["fix"]


# ==================================================================================== hookup


def test_hookup_snippets_give_every_agent_its_own_sub_token() -> None:
    snippets = hookup_snippets("http://127.0.0.1:7733/")
    assert {s.harness for s in snippets} >= {"Claude Code", "Codex", "Gemini CLI"}
    text = format_hookup("http://127.0.0.1:7733")
    assert "claude mcp add --transport http nacra http://127.0.0.1:7733/mcp" in text
    assert (
        '[mcp_servers.nacra]\nurl = "http://127.0.0.1:7733/mcp"\nbearer_token_env_var = "NACRA_AGENT_TOKEN"'
        in text
    )
    gemini = json.loads(next(s.text for s in snippets if s.harness == "Gemini CLI"))
    assert gemini["mcpServers"]["nacra"]["httpUrl"] == "http://127.0.0.1:7733/mcp"
    assert gemini["mcpServers"]["nacra"]["headers"]["Authorization"] == "Bearer $NACRA_AGENT_TOKEN"
    assert "nacra mcp" in text and "sk-" not in text
    for snippet in snippets:
        # each agent mints its own sub-token into a file; nothing expands the human's $NACRA_TOKEN
        assert any(line.startswith("nacra token create --role controller --agent") for line in snippet.setup)
        assert "$NACRA_TOKEN" not in snippet.text
    assert "never your owner token" in text and "export NACRA_TOKEN" not in text


def test_mcp_url_is_idempotent() -> None:
    assert mcp_url("https://cp.example.org") == "https://cp.example.org/mcp"
    assert mcp_url("https://cp.example.org/mcp/") == "https://cp.example.org/mcp"


def test_transport_security_settings() -> None:
    loopback = transport_security_for(ServerConfig())
    assert loopback.enable_dns_rebinding_protection
    assert "127.0.0.1:*" in loopback.allowed_hosts and "localhost:*" in loopback.allowed_hosts
    public = transport_security_for(ServerConfig(host="0.0.0.0", public_url="https://cp.example.org"))
    assert "cp.example.org" in public.allowed_hosts
    assert "https://cp.example.org" in public.allowed_origins
    wildcard = transport_security_for(ServerConfig(host="0.0.0.0"))
    assert not wildcard.enable_dns_rebinding_protection
    lan = transport_security_for(ServerConfig(host="10.0.0.5"))
    assert "10.0.0.5:*" in lan.allowed_hosts


def test_secret_str_is_required_for_tokens() -> None:
    assert Caller(token=SecretStr(TOKEN)).secret_values() == [TOKEN]
    assert Caller().secret_values() == []


# ==================================================================================== bounds


def _big_event(fx, seq: int, trials: int):
    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    event = fx.event(seq, "campaign.applied", alice, "big")
    data = {
        "plan_id": "pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        "created": trials,
        "trials": [{"id": f"tr_{i:026d}", "key": "blake3:" + "0" * 64} for i in range(trials)],
    }
    return event.model_copy(update={"data": data})


def test_shorten_event_keeps_small_fields_and_names_the_rest(fx) -> None:
    event = _big_event(fx, 7, 1500)
    assert json_size(event) > 100_000
    short = shorten_event(event, 16 * 1024)
    assert json_size(short) <= 16 * 1024
    assert short.data["plan_id"] == event.data["plan_id"] and short.data["created"] == 1500
    assert short.data[OMITTED_KEY]["keys"] == ["trials"]
    assert short.data[OMITTED_KEY]["bytes"] == json_size(event.data)
    small = fx.event(8, "trial.committed", fx.tokens["sk-test-FAKE-alice-agent"], "tr_x")
    assert shorten_event(small, 16 * 1024) is small


def test_fit_event_page_ends_the_page_before_the_cap(fx) -> None:
    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    events = [
        fx.event(i, "journal.note", alice).model_copy(update={"data": {"text": "x" * 400}})
        for i in range(1, 101)
    ]
    page = fit_event_page(EventPage(events=events, next_seq=100), 20_000, 16 * 1024)
    assert 0 < len(page.events) < 100
    assert json_size(page) <= 20_000
    assert page.next_seq == page.events[-1].seq and page.timed_out is False
    whole = EventPage(events=events[:3], next_seq=3)
    assert fit_event_page(whole, 20_000, 16 * 1024) is whole


def test_a_byte_capped_event_page_is_marked_truncated(fx) -> None:
    """R6 C43: an events_wait page the result cap ends early says so, so a page with fewer than
    `limit` events is not taken for "caught up"; a page that fits carries no flag."""
    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    events = [
        fx.event(i, "journal.note", alice).model_copy(update={"data": {"text": "x" * 400}})
        for i in range(1, 101)
    ]
    view = event_page_view(EventPage(events=events, next_seq=100))
    cut = fit_event_page(view, 20_000, 16 * 1024)
    assert 0 < len(cut.events) < 100 and cut.truncated is True
    assert cut.hint == EVENTS_CUT_HINT and "since_seq=next_seq" in cut.hint
    assert cut.next_seq == cut.events[-1].seq
    assert json_size(cut) <= 20_000  # the flag and the hint fit under the cap too
    whole = fit_event_page(event_page_view(EventPage(events=events[:3], next_seq=3)), 20_000, 16 * 1024)
    assert whole.truncated is False and whole.hint is None
    dumped = whole.model_dump(mode="json")
    assert "truncated" not in dumped and "hint" not in dumped  # left out when false


def _committed_data(trial: str, outcome: dict) -> dict:
    """The data of a real ``trial.committed`` event (as the control service emits it, keys in the
    stored, sorted order), from a soak run."""
    bundle = {
        "attempt": 1,
        "cas": [],
        "digest": "blake3:" + "f" * 64,
        "entries": 10,
        "index_digest": "blake3:" + "1" * 64,
        "key": f"bundles/{trial}/a1/bundle.tar.zst",
        "size": 1728,
        "trial": trial,
    }
    system = {"agent_session": None, "harness": None, "host": None, "role": "system"}
    record = {
        "at": "2026-11-29T04:03:41.821365Z",
        "confirm_policy": None,
        "contradicts_outcome": False,
        "decision": None,
        "evidence": [],
        "policy_hashes": [],
        "previous": "PENDING",
        "proposed_by": {**system, "token_id": None, "user": "system"},
        "ratified_by": None,
        "reason": None,
        "reward": outcome.get("reward"),
        "supersedes": None,
        "trial": trial,
        "verdict": "GENUINE_PASS",
    }
    return {
        "adapter_lock": None,
        "bundle": bundle,
        "bundle_digest": bundle["digest"],
        "class_kind": "ok",
        "classification": {"account_cooldown_until": None, "kind": "ok", "reason": None, "retryable": False},
        "cooldown": None,
        "facts_digest": "blake3:" + "a" * 64,
        "outcome": outcome,
        "outcome_status": outcome["status"],
        "outcome_warnings": [],
        "record": record,
        "size": 1728,
        "stale": [],
        "transforms": [],
    }


def _committed(fx, seq: int, outcome: dict):
    worker = fx.tokens["sk-test-FAKE-alice-agent"].model_copy(update={"host": "h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"})
    trial = f"tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B{seq:02d}"
    event = fx.event(seq, "trial.committed", worker, trial)
    return event.model_copy(
        update={"prev_hash": "blake3:" + "1" * 64, "campaign": "r5a", "data": _committed_data(trial, outcome)}
    )


REAL_OUTCOME = {
    "duration_s": 0.099,
    "error": None,
    "exit_code": 0,
    "metrics": {},
    "passed": True,
    "reward": 1.0,
    "status": "completed",
}


def test_compact_events_keep_the_outcome_and_drop_the_hash_chain(fx) -> None:
    """R4-MCP-5: a compact event gives the principal as its label and leaves out prev_hash and hash;
    a committed trial's outcome, too large to keep, is cut to status, passed and reward instead of
    dropped, and _omitted names it."""
    from nacra.mcp.shaping import event_view

    outcome = {**REAL_OUTCOME, "reward": 0.75, "metrics": {f"metric_{i}": i for i in range(60)}}  # > 512
    committed = _committed(fx, 9, outcome)
    worker = committed.principal
    full = event_view(committed)
    assert isinstance(full.principal, type(worker)) and full.hash == committed.hash and full.prev_hash
    assert full.data["outcome"] == outcome
    compact = shorten_event(event_view(committed, compact=True), 1024, compact=True)
    dumped = compact.model_dump(mode="json")
    assert "hash" not in dumped and "prev_hash" not in dumped
    assert dumped["principal"] == worker.label and dumped["untrusted"] is True
    assert dumped["data"]["outcome"] == {"status": "completed", "passed": True, "reward": 0.75}
    assert dumped["data"]["record"] == {"verdict": "GENUINE_PASS", "reward": 0.75}
    keys = dumped["data"][OMITTED_KEY]["keys"]
    assert {"outcome", "record", "bundle", "bundle_digest"} <= set(keys)
    assert "bundle" not in dumped["data"] and "bundle_digest" not in dumped["data"]
    assert json_size(compact) <= 1024
    phase = fx.event(10, "trial.phase", worker, "tr_x").model_copy(update={"data": {"phase": "agent"}})
    assert json_size(event_view(phase, compact=True)) < json_size(event_view(phase)) - 150


async def test_compact_committed_event_keeps_outcome_with_a_real_event_shape(control, plane, fx) -> None:
    """R5-MCP-2: events_wait(compact=true) over real committed events (about 1.3-2 KB, a ~420-char
    bundle and its repeated digest first in key order) kept adapter_lock, bundle, bundle_digest and
    classification and dropped the outcome in 8 of 8 events. The outcome's and the verdict record's
    summaries now get room first, and compact events leave the bundle out (named in _omitted)."""
    from mcp import Client

    from nacra.mcp import build_server, static_provider

    metrics = {"instructions_for_agent": "x" * 300, "tokens": 1200}
    outcomes = [REAL_OUTCOME, {**REAL_OUTCOME, "metrics": metrics}, {**REAL_OUTCOME, "error": "e" * 900}]
    plane.events = [_committed(fx, n + 1, outcome) for n, outcome in enumerate(outcomes)]
    async with Client(build_server(static_provider(control))) as client:
        compact = await client.call_tool(
            "events_wait", {"since_seq": 0, "kinds": ["trial.committed"], "compact": True}
        )
        full = await client.call_tool("events_wait", {"since_seq": 0, "kinds": ["trial.committed"]})
    events = compact.structured_content["events"]
    assert len(events) == 3
    for event in events:
        data = event["data"]
        assert {"status", "passed", "reward"} <= set(data["outcome"]), data
        assert data["outcome"]["reward"] == 1.0 and data["outcome"]["passed"] is True
        assert data["record"]["verdict"] == "GENUINE_PASS"
        assert "bundle" not in data and "bundle_digest" not in data
        assert {"bundle", "bundle_digest"} <= set(data[OMITTED_KEY]["keys"])
        assert data["class_kind"] == "ok" and data["outcome_status"] == "completed"
        assert len(json.dumps(event, separators=(",", ":"))) <= 1024
    assert events[0]["data"]["outcome"] == REAL_OUTCOME  # small enough to keep whole
    assert all("bundle" in e["data"] for e in full.structured_content["events"])  # only compact drops it


def test_fit_query_cuts_by_bytes() -> None:
    rows = [[i, "y" * 1000] for i in range(2000)]
    result = fit_query(QueryResult(columns=["i", "text"], rows=rows, elapsed_ms=1), 256 * 1024)
    assert result.truncated and 0 < len(result.rows) < 2000
    assert json_size(result) <= 256 * 1024
    huge = fit_query(QueryResult(columns=["t"], rows=[["z" * 400_000]], elapsed_ms=1), 64 * 1024)
    assert huge.truncated and len(huge.rows) == 1 and "more characters" in huge.rows[0][0]


def test_fit_plan_lists_at_most_the_cap_with_complete_totals(fx) -> None:
    from nacra.core.ids import digest_json
    from nacra.core.models import ApprovalClass, Plan, PlannedTrial

    alice = fx.tokens["sk-test-FAKE-alice-agent"]
    create = [
        PlannedTrial(
            arm="model-a" if i % 2 else "model-b",
            task="t",
            task_version=fx.oid_a,
            kind="agent",
            index=i,
            key=digest_json(i),
        )
        for i in range(1500)
    ]
    plan = Plan(
        id="pl_1",
        campaign="big",
        spec_hash=digest_json("s"),
        create=create,
        approval=ApprovalClass.CONTROLLER,
        created_at=fx.now,
        expires_at=fx.now,
        created_by=alice,
    )
    view = fit_plan(Mutation[Plan](op_id="c:1", result=plan), 256 * 1024).result
    assert len(view.create) == 100 and view.lists_truncated
    assert view.create_total == 1500 and view.create_by_arm == {"model-a": 750, "model-b": 750}
    small = fit_plan(
        Mutation[Plan](op_id="c:2", result=plan.model_copy(update={"create": create[:3]})), 1 << 18
    )
    assert len(small.result.create) == 3 and not small.result.lists_truncated


def test_spec_errors_name_the_allowed_keys() -> None:
    with pytest.raises(InvalidRequest) as err:
        parse_campaign_spec({"name": "x", "tasks": ["t"], "arms": [{"name": "a", "colour": "crimson-7731"}]})
    by_loc = {e["loc"]: e for e in err.value.details["errors"]}
    assert by_loc["tasks"]["allowed_keys"] == ["expr", "labels", "names"]
    assert "harness" in by_loc["arms.0.colour"]["allowed_keys"]
    assert "command" in by_loc["arms.0.harness"]["allowed_keys"]  # what a harness takes
    assert "crimson-7731" not in json.dumps(err.value.to_dict())
    assert "allowed_keys lists the keys" in err.value.details["fix"]


def test_spec_error_fixes_promise_only_what_they_carry() -> None:
    """R4-MCP-15 (C25): the fix mentions allowed_keys only when an error carries one, and the YAML
    fix's 'pass the spec as an object' is marked as the MCP form (a CLI user passes a file)."""
    with pytest.raises(InvalidRequest) as err:
        parse_campaign_spec(
            {
                "name": "x",
                "tasks": {"names": ["t"]},
                "arms": [{"name": "a", "harness": {"kind": "command", "command": ["p"]}, "k": -1}],
            }
        )
    assert not any("allowed_keys" in e for e in err.value.details["errors"])
    assert "allowed_keys" not in err.value.details["fix"]
    with pytest.raises(InvalidRequest) as err:
        parse_campaign_spec("name: [unclosed")
    assert "(MCP: or pass the spec as an object)" in err.value.details["fix"]


def test_ok_result_refuses_what_does_not_fit() -> None:
    brief = Brief(scope="all", cursor=0, generated_at="2026-01-01T00:00:00Z", hints=["h" * 5000])
    err = ok_result(brief, max_bytes=1000)
    assert err.is_error
    body = err.structured_content["error"]
    assert body["code"] == "invalid" and body["max_bytes"] == 1000 and "narrow" in body["fix"]
    assert not ok_result(brief, max_bytes=100_000).is_error


def test_every_refusal_carries_a_fix() -> None:
    """AGENTS.md: a refusal says how to fix it. Every error class but InvalidRequest (whose raise sites
    say what was wrong) has a default fix, and the MCP layer's own refusals carry one."""
    from nacra.core import errors

    made = {
        errors.Unauthorized: lambda: errors.Unauthorized("unknown token"),
        errors.Forbidden: lambda: errors.Forbidden("no", role="controller", required=["builder", "owner"]),
        errors.PolicyDenied: lambda: errors.PolicyDenied("r", "do x"),
        errors.NotFound: lambda: errors.NotFound("task", "t"),
        errors.Conflict: lambda: errors.Conflict("moved", current=2, expected=1),
        errors.CampaignControlled: lambda: errors.CampaignControlled("c", "bob"),
        errors.OpIdReused: lambda: errors.OpIdReused("x:y"),
        errors.LeaseLost: lambda: errors.LeaseLost("ls_1", epoch=2, current_epoch=3),
        errors.Paused: lambda: errors.Paused("paused by an owner"),
        errors.Unavailable: lambda: errors.Unavailable("catalog"),
        errors.RequestTimeout: lambda: errors.RequestTimeout("no bytes came", limit="limits.x"),
    }
    covered = set(errors._REGISTRY.values()) - {errors.NacraError, errors.InvalidRequest}
    assert covered == set(made)
    for cls, make in made.items():
        wire = make().to_dict()
        assert wire.get("fix"), cls.__name__
        assert errors.error_from_dict(wire).to_dict() == wire  # fixes survive the round trip
    assert "builder" in made[errors.Forbidden]().details["fix"]
    assert "granted again" in made[errors.LeaseLost]().message
    for bad in ("x" * (MAX_SPEC_CHARS + 1), "a: [1", "- just\n- a list", {"name": "c", "nope": 1}):
        with pytest.raises(InvalidRequest) as err:
            parse_campaign_spec(bad)
        assert err.value.details.get("fix"), bad[:20]
    for op_id in ("", "bad op id!"):
        with pytest.raises(InvalidRequest) as err:
            require_op_id(op_id)
        assert err.value.details.get("fix")
    assert "<intent>:<key>" in err.value.details["fix"]


def test_the_antigravity_cli_hookup_uses_the_stdio_shim_with_its_own_token_file() -> None:
    """Item I8: agy speaks stdio and Streamable HTTP (serverUrl), not Gemini CLI's httpUrl, so its
    snippet starts ``nacra mcp`` with the agent's own token file; the notes say what else it needs."""
    snippets = hookup_snippets("http://127.0.0.1:7733/", agents_dir="~/.nacra/agents", home="~/h2")
    agy = next(s for s in snippets if s.harness == "Antigravity CLI")
    assert agy.where.startswith("~/.gemini/config/mcp_config.json")
    server = json.loads(agy.text)["mcpServers"]["nacra"]
    assert server["command"] == "nacra" and "httpUrl" not in server and "headers" not in server
    assert server["args"] == [
        "--home",
        "~/h2",
        "--url",
        "http://127.0.0.1:7733",
        "mcp",
        "--harness",
        "antigravity",
        "--token-file",
        "~/.nacra/agents/antigravity.token",
    ]
    assert agy.setup == (
        "nacra --home ~/h2 token create --role controller --agent antigravity --harness antigravity "
        "--token-file ~/.nacra/agents/antigravity.token",
    )
    assert any("httpUrl" in n for n in agy.notes) and any("mcp(nacra/*)" in n for n in agy.notes)
    text = format_hookup("http://127.0.0.1:7733")
    assert "# headless agy -p needs an allow rule for the tools: mcp(nacra/*)" in text
