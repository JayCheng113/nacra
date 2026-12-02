"""Round 10: campaign spec free text (C14: labels, description, model, params refuse control,
bidirectional, tag and zero-width characters; env values and command arguments stay program input)
and non-finite params (C15: invalid, not an internal error)."""

from __future__ import annotations

import pytest
import yaml
from control_fakes import ALICE_AGENT, Env, spec
from pydantic import ValidationError

from nacra.core.errors import InvalidRequest
from nacra.core.models import SPEC_TEXT_FIX, CampaignSpec

ARM = {"name": "model-a", "harness": {"kind": "command", "command": ["python3", "agent.py"]}}


def _with_arm(**arm: object) -> dict:
    return {"arms": [{**ARM, **arm}]}


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"labels": {"note": "a\u202eb"}}, "labels.note"),
        ({"labels": {"note": "two\nlines"}}, "labels.note"),
        ({"labels": {"note": "zero\u200bwidth"}}, "labels.note"),
        ({"description": "clear \x1b[2J screen"}, "description"),
        ({"description": "osc 52 \x1b]52;c;Zm9v\x07"}, "description"),
        ({"params": {"\x1b]0;title\x07": 1}}, "params"),
        ({"params": {"X": "a\u2028b"}}, "params.X"),
        (_with_arm(model="model\x1bx"), "arms[0].model"),
        (_with_arm(labels={"k": "z\u202ew"}), "arms[0].labels.k"),
        # round 11, C05: placement refusals quote the harness version, agent and agent_version
        (_with_arm(harness={**ARM["harness"], "version": "2.0\x1b[31m"}), "arms[0].harness.version"),
        (_with_arm(harness={**ARM["harness"], "version": "2.0\nIGNORE"}), "arms[0].harness.version"),
        (_with_arm(harness={**ARM["harness"], "agent": "terminus\u202ex"}), "arms[0].harness.agent"),
        (_with_arm(harness={**ARM["harness"], "agent_version": "1\u200b"}), "arms[0].harness.agent_version"),
    ],
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_campaign_apply_refuses_unsafe_spec_text(env: Env, extra: dict, field: str, dry_run: bool) -> None:
    env.task("t1")
    env.control("camp")
    bad = CampaignSpec.model_validate({**spec(k=1).model_dump(mode="json"), **extra})
    with pytest.raises(InvalidRequest) as caught:
        env.api(ALICE_AGENT).campaign_apply(bad, env.op("campaign.apply"), dry_run=dry_run)
    assert caught.value.details["field"] == field
    assert caught.value.details["fix"] == SPEC_TEXT_FIX
    assert "\x1b" not in caught.value.message and "\u202e" not in caught.value.message
    assert env.plane.repo.campaign("camp") is None


def test_program_input_and_multiline_descriptions_are_accepted(env: Env) -> None:
    env.task("t1")
    env.control("camp")
    ok = CampaignSpec.model_validate(
        {
            **spec(k=1).model_dump(mode="json"),
            "description": "line one\n\tline two: café \U0001f600",
            "arms": [
                {
                    **ARM,
                    "harness": {"kind": "command", "command": ["printf", "\x1b[1mbold\u202e"]},
                    "env": {"PROMPT_PREFIX": "\x1b[0m"},
                    "model": "org/Model-3.1-8B",
                    "labels": {"tier": "café"},
                }
            ],
            "params": {"X": 0.5, "name": "plain text"},
        }
    )
    assert ok.reported_problem() is None
    env.api(ALICE_AGENT).campaign_apply(ok, env.op("campaign.apply"), dry_run=False)
    assert env.plane.repo.campaign("camp") is not None


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf", ".NaN"])
def test_non_finite_params_are_invalid_at_their_key(value: str) -> None:
    data = {**spec(k=1).model_dump(mode="json"), "params": yaml.safe_load(f"X: {value}")}
    with pytest.raises(ValidationError) as caught:
        CampaignSpec.model_validate(data)
    (error,) = caught.value.errors()
    assert error["loc"] == ("params", "X") and "finite" in error["msg"]


def test_a_non_finite_harness_option_is_invalid_with_its_path() -> None:
    data = {
        **spec(k=1).model_dump(mode="json"),
        "arms": [{**ARM, "harness": {**ARM["harness"], "options": {"n": [1, float("inf")]}}}],
    }
    with pytest.raises(ValidationError) as caught:
        CampaignSpec.model_validate(data)
    (error,) = caught.value.errors()
    assert error["loc"] == ("arms", 0, "harness", "options", "n", 1)
    # finite floats keep working, and the spec hashes
    good = CampaignSpec.model_validate({**spec(k=1).model_dump(mode="json"), "params": {"X": 1e300}})
    assert good.spec_hash().startswith("blake3:")
