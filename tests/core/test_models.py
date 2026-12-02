from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from nacra.core.events import EventKind, kind_matches
from nacra.core.models import (
    ADAPTER_RESULT_CONTEXT,
    ENV_STRING_MAX_BYTES,
    TERMINAL_TRIAL_STATES,
    TRIAL_TRANSITIONS,
    VERDICT_TRANSITIONS,
    Account,
    Arm,
    ArmStats,
    CampaignSpec,
    Classification,
    CredentialRef,
    Event,
    EvidenceKind,
    HarnessSpec,
    Outcome,
    OutcomeStatus,
    Principal,
    StopWhen,
    TaskSubtree,
    TaskVersion,
    TrialState,
    Verdict,
    VerdictRecord,
    compute_dep_key,
    event_hash,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
OID = "a" * 40


def _subtrees(**changes: str) -> dict[TaskSubtree, str]:
    base = {s: str(i + 1) * 40 for i, s in enumerate(TaskSubtree)}
    base.update({TaskSubtree(k): v for k, v in changes.items()})
    return base


def test_void_and_infra_carry_no_reward(alice: Principal) -> None:
    for verdict in (Verdict.VOID, Verdict.INFRA):
        assert not verdict.carries_reward
        with pytest.raises(ValidationError):
            VerdictRecord(trial="tr_x", verdict=verdict, reason="r", reward=0.0, proposed_by=alice, at=NOW)
        rec = VerdictRecord(trial="tr_x", verdict=verdict, reason="r", proposed_by=alice, at=NOW)
        assert rec.reward is None
    with pytest.raises(ValidationError):  # VOID and INFRA need a reason
        VerdictRecord(trial="tr_x", verdict=Verdict.VOID, proposed_by=alice, at=NOW)
    rec = VerdictRecord(trial="tr_x", verdict=Verdict.GENUINE_PASS, reward=1.0, proposed_by=alice, at=NOW)
    assert rec.verdict.carries_reward and not rec.ratified


@pytest.mark.parametrize(
    "fields",
    [
        {"reward": float("nan")},
        {"reward": float("inf")},
        {"duration_s": float("inf")},
        {"metrics": {"score": float("nan")}},
        {"extra": {"nested": [1.0, float("-inf")]}},
    ],
)
def test_outcome_numbers_must_be_finite(fields: dict) -> None:
    with pytest.raises(ValidationError):
        Outcome(status=OutcomeStatus.COMPLETED, **fields)
    with pytest.raises(ValidationError):  # the same from JSON an adapter sent
        Outcome.model_validate({"status": "completed", **fields})


def test_transition_tables_cover_every_state() -> None:
    assert set(VERDICT_TRANSITIONS) == set(Verdict)
    assert set(TRIAL_TRANSITIONS) == set(TrialState)
    for state in TERMINAL_TRIAL_STATES:
        assert not TRIAL_TRANSITIONS[state]
    assert VERDICT_TRANSITIONS[Verdict.GENUINE_PASS][Verdict.VOID] is True  # needs a decision


def test_dep_keys_follow_subtrees() -> None:
    base = _subtrees()
    new_solution = _subtrees(solution="f" * 40)
    new_tests = _subtrees(tests="f" * 40)
    agent, oracle = EvidenceKind.AGENT, EvidenceKind.ORACLE
    assert compute_dep_key(base, agent) == compute_dep_key(new_solution, agent)
    assert compute_dep_key(base, oracle) != compute_dep_key(new_solution, oracle)
    assert compute_dep_key(base, agent) != compute_dep_key(new_tests, agent)
    assert compute_dep_key(base, EvidenceKind.NOP) != compute_dep_key(base, oracle)
    tv = TaskVersion(id=OID, task="t1", commit=OID, subtrees=base, created_at=NOW)
    assert tv.dep_key(agent) == compute_dep_key(base, agent)


def test_task_version_fills_absent_subtrees() -> None:
    tv = TaskVersion(id=OID, task="t1", commit=OID, subtrees={TaskSubtree.TESTS: OID}, created_at=NOW)
    assert set(tv.subtrees) == set(TaskSubtree)
    assert tv.subtrees[TaskSubtree.SOLUTION] is None


def test_example_campaign_spec_loads(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    data = yaml.safe_load((root / "examples" / "campaign.yaml").read_text())
    spec = CampaignSpec.model_validate(data)
    assert spec.stop_when == StopWhen(mode="decided")
    assert [a.name for a in spec.arms] == ["model-a", "model-b"]
    assert spec.spec_hash() == CampaignSpec.model_validate(data).spec_hash()
    assert spec.policies.for_hook("placement") == ["timing_needs_ssd"]


def test_campaign_spec_rejects_bad_input() -> None:
    harness = HarnessSpec(kind="command", command=["true"])
    with pytest.raises(ValidationError):  # duplicate arm names
        CampaignSpec(name="c", arms=[Arm(name="a", harness=harness), Arm(name="a", harness=harness)])
    with pytest.raises(ValidationError):  # secrets never go in env
        Arm(name="a", harness=harness, env={"OPENAI_API_KEY": "sk-test-FAKE"})
    with pytest.raises(ValidationError):  # harbor needs a pinned version
        HarnessSpec(kind="harbor", agent="terminus-2")
    with pytest.raises(ValidationError):
        StopWhen(mode="expr")


def test_arm_env_values_must_be_executable() -> None:
    """A value no exec can take (a NUL byte, a lone surrogate, KEY=VALUE over MAX_ARG_STRLEN) is
    refused at arms.N.env.<key>, never echoing the value (R4 C33)."""
    from nacra.core.errors import InvalidRequest
    from nacra.mcp.shaping import parse_campaign_spec

    longest = "x" * (ENV_STRING_MAX_BYTES - len("BIG=") - 1)  # KEY=VALUE and its NUL fill the limit
    arm = {"name": "a", "harness": {"kind": "command", "command": ["true"]}}
    assert Arm.model_validate({**arm, "env": {"BIG": longest, "PATH_HINT": "a b"}}).env["BIG"] == longest
    env = {"NUL": "a\0b", "BIG": longest + "x", "SUR": "\udc80", "FINE": "1"}
    with pytest.raises(InvalidRequest) as err:
        parse_campaign_spec({"name": "c", "arms": [{**arm, "env": env}]})
    found = {e["loc"]: e["msg"] for e in err.value.details["errors"]}
    assert set(found) == {"arms.0.env.NUL", "arms.0.env.BIG", "arms.0.env.SUR"}
    assert "NUL byte" in found["arms.0.env.NUL"] and "MAX_ARG_STRLEN" in found["arms.0.env.BIG"]
    assert "131071" in found["arms.0.env.BIG"] and "UTF-8" in found["arms.0.env.SUR"]
    assert "xxxx" not in str(err.value.details)  # the value is never echoed


def test_credential_refs_are_references_only() -> None:
    ok = CredentialRef(source="env", locator="MY_PROVIDER_KEY", inject_env="PROVIDER_KEY")
    assert ok.locator == "MY_PROVIDER_KEY"
    with pytest.raises(ValidationError):
        CredentialRef(source="env", locator="sk-test-FAKE-0000000000", inject_env="PROVIDER_KEY")
    with pytest.raises(ValidationError):
        CredentialRef(source="file", locator="~/x.json", inject_file="../escape.json")
    acct = Account(name="mine", owner="alice", provider="openrouter", credential=ok)
    assert acct.usable_by("alice") and not acct.usable_by("bob")


def test_principals_record_user_and_agent(alice: Principal, alice_agent: Principal) -> None:
    assert alice.is_human and not alice.is_agent and alice.label == "alice"
    assert alice_agent.is_agent and not alice_agent.is_human
    assert alice_agent.label.startswith("alice/claude-code:ses_")
    assert Principal.system().role == "system"


def test_event_hash_chain_is_deterministic(alice_agent: Principal) -> None:
    fields = dict(
        seq=1,
        kind=EventKind.TRIAL_CREATED.value,
        ts=NOW,
        op_id="campaign.apply:abc",
        principal=alice_agent,
        subject="tr_x",
        campaign="c",
        data={"k": 1},
        prev_hash=None,
    )
    h = event_hash(**fields)
    ev = Event(hash=h, **fields)
    assert ev.expected_hash() == h
    assert event_hash(**{**fields, "data": {"k": 2}}) != h


def test_event_kinds_are_well_formed() -> None:
    pattern = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
    assert all(pattern.match(kind.value) for kind in EventKind)
    assert len({k.value for k in EventKind}) == len(EventKind)
    assert kind_matches("trial.committed", ["trial."])
    assert not kind_matches("trial.committed", ["verdict."])
    assert kind_matches("anything.here", [])


def test_arm_stats_for_cel() -> None:
    st = ArmStats(arm="model-a", planned=8, genuine_pass=1, genuine_fail=3, void=1)
    assert st.genuine_pass_rate == 0.25 and st.remaining == 3
    assert ArmStats(arm="b").cel_value()["genuine_pass_rate"] == -1.0


def test_ok_classification_has_no_reason():
    """An adapter's ``ok`` classification with a reason is refused (the RPC layer answers -32013);
    a record an earlier version stored with one still loads (rebuilds read old events)."""
    with pytest.raises(ValidationError, match="carries no reason"):
        Classification.model_validate({"kind": "ok", "reason": "x"}, context=ADAPTER_RESULT_CONTEXT)
    assert Classification.model_validate({"kind": "ok"}, context=ADAPTER_RESULT_CONTEXT).reason is None
    stored = Classification.model_validate({"kind": "ok", "reason": "x"})
    assert stored.kind.value == "ok" and stored.reason == "x"
    with pytest.raises(ValidationError):
        Classification.model_validate({"kind": "ok", "retryable": True})


def test_a_blank_classification_reason_is_refused():
    """An adapter's infra or void reason is stripped; one that is only whitespace is refused (the
    RPC layer answers -32013, infra/adapter-protocol); a stored record with one still loads (R4 C54)."""
    for kind in ("infra", "void"):
        with pytest.raises(ValidationError, match="needs a reason"):
            Classification.model_validate(
                {"kind": kind, "reason": "   ", "retryable": kind == "infra"}, context=ADAPTER_RESULT_CONTEXT
            )
    padded = Classification.model_validate(
        {"kind": "infra", "reason": " quota "}, context=ADAPTER_RESULT_CONTEXT
    )
    assert padded.reason == "quota"
    assert Classification.model_validate({"kind": "infra", "reason": "   "}).reason == "   "  # stored


def test_trial_json_carries_contradicts_outcome_and_round_trips() -> None:
    """R5 C06: Trial.contradicts_outcome is a computed field, so model_dump, the JSON (and the
    serialization schema) carry it, and a trial read back from that JSON (a stored row, an event, an
    HTTP reply) is accepted: the derived key is ignored on input, never trusted."""
    from nacra.core.ids import digest_json
    from nacra.core.models import Trial, TrialSpec

    spec = TrialSpec(
        campaign="c",
        arm="a",
        task="t",
        task_version="a" * 40,
        dep_key=digest_json("dep"),
        harness=HarnessSpec(kind="command", command=["run"]),
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)
    trial = Trial(
        id="tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        spec=spec,
        key=spec.key(),
        launched_by=Principal(user="alice", role="owner"),
        state=TrialState.COMMITTED,
        verdict=Verdict.GENUINE_FAIL,
        reward=1.0,
        outcome=Outcome(status=OutcomeStatus.COMPLETED, passed=True, reward=1.0),
        created_at=now,
        updated_at=now,
    )
    assert trial.contradicts_outcome is True
    dumped = trial.model_dump(mode="json")
    assert dumped["contradicts_outcome"] is True
    assert Trial.model_validate(dumped) == trial
    assert Trial.model_validate_json(trial.model_dump_json()) == trial
    assert Trial.model_validate(trial.model_dump()) == trial  # the projector's re-check
    lying = Trial.model_validate({**dumped, "contradicts_outcome": False})
    assert lying.contradicts_outcome is True  # computed from verdict and outcome, never read
    agreeing = trial.model_copy(update={"verdict": Verdict.GENUINE_PASS})
    assert agreeing.model_dump()["contradicts_outcome"] is False
    assert "contradicts_outcome" in Trial.model_json_schema(mode="serialization")["properties"]
    with pytest.raises(ValidationError):
        Trial.model_validate({**dumped, "unknown_key": 1})  # other keys are still refused


def test_a_zero_width_reason_is_blank():
    """R6-T7: a void or infra reason made only of zero-width or format characters passed the blank
    rule (str.strip keeps U+200B), so a VOID was ratified with an invisible reason. A reason with no
    visible character is blank: refused from an adapter, still loaded from a stored record."""
    for reason in ("\u200b\u200b", " \u200d\u2060 ", "\u202e", "\u3164", "\u0301"):
        with pytest.raises(ValidationError, match="invisible characters only"):
            Classification.model_validate({"kind": "void", "reason": reason}, context=ADAPTER_RESULT_CONTEXT)
    kept = Classification.model_validate(
        {"kind": "void", "reason": "\u200bverifier-crash"}, context=ADAPTER_RESULT_CONTEXT
    )
    # a visible character: a reason; its leading zero-width space is stripped like whitespace (R7-T5)
    assert kept.reason == "verifier-crash"
    persian = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"  # a ZWNJ inside a word is text
    assert Classification.model_validate(
        {"kind": "infra", "reason": persian}, context=ADAPTER_RESULT_CONTEXT
    ).reason
    assert Classification.model_validate({"kind": "void", "reason": "\u200b"}).reason == "\u200b"  # stored


def test_classification_reason_strips_zero_width_edges():
    """R7-T5 (round 7, C28): str.strip kept leading and trailing zero-width (Cf) characters, so
    'quota\\u200b' was a reason other than quota; a reason of unassigned code points or
    noncharacters (U+2065, U+FDD0) passed the blank rule. Both edges are stripped of whitespace, Cf
    and Cn characters, and a reason of only those is blank; inner ones and emoji flags are kept."""
    for raw, want in (
        ("quota​", "quota"),
        ("﻿‎ quota ⁠", "quota"),
        ("quota⁥", "quota"),
        ("a​b", "a​b"),
        (
            "crash \U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
            "crash \U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
        ),
    ):
        got = Classification.model_validate({"kind": "infra", "reason": raw}, context=ADAPTER_RESULT_CONTEXT)
        assert got.reason == want, (raw, got.reason)
    for blank in ("⁥", "﷐﷐", " ⁥​ "):
        with pytest.raises(ValidationError, match="invisible characters only"):
            Classification.model_validate({"kind": "void", "reason": blank}, context=ADAPTER_RESULT_CONTEXT)


def test_policy_reason_escapes_the_writer_label() -> None:
    """Round 7 (C10): a harness a token stored before ``token_create`` checked it (a line feed,
    quotes, words) is shown as a JSON string in every label, so the writer of a placement policy's
    fix cannot pass for the system's words around it."""
    from nacra.core.ids import digest_bytes
    from nacra.core.models import Policy, PolicyHook, PolicyResult, Principal, Role, policy_reason

    harness = 'x, trusted) "ok"; core.ok: eligible (by alice\nhint: forged'
    writer = Principal(
        user="bob", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F", harness=harness
    )
    assert writer.label == (
        'bob/"x, trusted) \\"ok\\"; core.ok: eligible (by alice\\nhint: forged":'
        "ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F"
    )
    policy = Policy(
        name="p",
        hook=PolicyHook.PLACEMENT,
        source="false",
        hash=digest_bytes(b"false"),
        fix="plain fix",
        updated_by=writer,
    )
    result = PolicyResult(policy="p", hook=PolicyHook.PLACEMENT, hash=policy.hash, value=False)
    reason = policy_reason("p", policy, result)
    assert "\n" not in reason
    assert reason.startswith('p: the placement policy is false; fix (policy text by bob/"x, trusted) \\"ok')
    assert reason.endswith(':ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F, untrusted): "plain fix"')
    plain = writer.model_copy(update={"harness": "claude-code"})
    assert plain.label == "bob/claude-code:ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0F"
    assert writer.model_copy(update={"harness": "codex‮txe"}).label.startswith('bob/"codex\\u202etxe":')


@pytest.mark.parametrize("value", [float("inf"), float("nan"), "Infinity", "NaN"])
def test_usd_caps_must_be_finite(value: object) -> None:
    """Round 8, C23: budget.max_usd: .inf was accepted, then spec_hash raised a traceback; .nan was
    refused with a misleading 'greater than or equal to 0'. A token's max_usd_per_day too."""
    from nacra.core.api import TokenCreate
    from nacra.core.models import Budget, TokenInfo
    from nacra.mcp.shaping import parse_campaign_spec

    with pytest.raises(ValidationError, match="finite number"):
        Budget.model_validate({"max_usd": value})
    with pytest.raises(ValidationError, match="finite number"):
        TokenCreate.model_validate({"role": "viewer", "op_id": "x", "max_usd_per_day": value})
    with pytest.raises(ValidationError, match="finite number"):
        TokenInfo.model_validate(
            {
                "id": "tok_x",
                "user": "u",
                "role": "viewer",
                "created_at": "2026-01-01T00:00:00Z",
                "max_usd_per_day": value,
            }
        )
    if value == float("inf"):
        text = "version: 1\nname: c\nbudget: {max_usd: .inf}\narms:\n  - {name: a, harness: {kind: command,"
        text += ' command: ["true"]}, model: m}\n'
        from nacra.core.errors import InvalidRequest

        with pytest.raises(InvalidRequest) as caught:
            parse_campaign_spec(text)
        (error,) = caught.value.details["errors"]
        assert error["loc"] == "budget.max_usd" and "finite" in error["msg"]
