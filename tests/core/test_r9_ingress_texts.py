"""Round 9, G1 (core): host-fact labels and format characters (C21), the int64 bound (C01) and
credential-free account base URLs (C02)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from nacra.core.errors import InvalidRequest
from nacra.core.models import Account, CampaignSpec, DiskFacts, HostFacts
from nacra.core.secrets import redact_url, url_credential_problem
from nacra.core.types import INT64_MAX, INT64_MIN, int64_problem
from nacra.policy.engine import CelPolicyEngine

KEY = "sk-proj-" + "Ab3dE" * 8


def _facts(**update: object) -> HostFacts:
    facts = HostFacts(
        host="h1",
        os="linux",
        arch="x86_64",
        cpu_count=8,
        mem_bytes=1 << 34,
        work_disk=DiskFacts(path="/work"),
        nacra_version="0.1.0",
        probed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return facts.model_copy(update=update)


# ======================================================================================== C21


@pytest.mark.parametrize(
    ("update", "field"),
    [
        ({"labels": {"trusted": "yes\x1b[31m"}}, "facts.labels.trusted"),
        ({"labels": {"k": "v\u2028x"}}, "facts.labels.k"),
        ({"labels": {"a": "ok", "k": "v\u202ex"}}, "facts.labels.k"),
        ({"labels": {"k": "v\u200bx"}}, "facts.labels.k"),
        ({"kernel": "6.1\u200b"}, "facts.kernel"),
        ({"cpu_model": "Xeon\u2060"}, "facts.cpu_model"),
        ({"os": "lin\u200dux"}, "facts.os"),
    ],
)
def test_host_facts_refuse_control_separator_and_format_characters(update: dict, field: str) -> None:
    found = _facts(**update).reported_problem()
    assert found is not None and found[0] == field


def test_plain_host_fact_labels_pass() -> None:
    assert _facts(labels={"zone": "eu-1", "gpu": "none", "team": "équipe"}).reported_problem() is None


# ======================================================================================== C01


def test_int64_problem_names_the_path_and_keeps_bools() -> None:
    assert int64_problem({"a": [1, {"b": INT64_MAX + 1}]}, "x") == (
        "x.a[1].b",
        int64_problem(INT64_MAX + 1, "x.a[1].b")[1],  # type: ignore[index]
    )
    assert int64_problem([INT64_MIN, INT64_MAX, True, 1.5e300, "9" * 30], "v") is None
    assert int64_problem(10**5000, "big") is not None  # no str() of a huge int


def test_host_facts_and_campaign_spec_report_ints_above_int64() -> None:
    assert _facts(cpu_count=10**30).reported_problem()[0] == "facts.cpu_count"  # type: ignore[index]
    spec = CampaignSpec.model_validate(
        {
            "name": "bigparam",
            "params": {"X": 10**30},
            "priority": 10**30,
            "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}],
        }
    )
    assert spec.params["X"] == 10**30  # still loads (a stored spec must), but ingress refuses it:
    assert spec.reported_problem()[0] == "params.X"  # type: ignore[index]
    assert spec.model_copy(update={"params": {}}).reported_problem()[0] == "priority"  # type: ignore[index]


def test_an_unconvertible_policy_variable_names_its_field() -> None:
    with pytest.raises(InvalidRequest) as caught:
        CelPolicyEngine._variables({"host": {"facts": {"cpu_count": 10**30}}, "params": {"Y": 1}})
    assert caught.value.details == {"variable": "host", "field": "host.facts.cpu_count"}


# ======================================================================================== C02


@pytest.mark.parametrize(
    "url",
    [
        "https://u:p@x.invalid/v1",
        "https://user@x.invalid/v1",
        f"https://x.invalid/v1?api_key={KEY}",
        "https://x.invalid/v1?key=short",
        "https://x.invalid/v1?X-Api-Key=abc",
        "https://x.invalid/v1#access_token=abc",
        "https://x.invalid/v1?q=" + "A" * 48,
        f"https://x.invalid/{KEY}",
        "ftp://x.invalid/v1",
        "x.invalid/v1",
        "https://x.invalid:port/v1",
    ],
)
def test_base_urls_with_a_credential_are_refused(url: str) -> None:
    assert url_credential_problem(url) is not None
    account = Account(name="acc", owner="carol", provider="openai-compatible", base_url=url)
    found = account.reported_problem()
    assert found is not None and found[0] == "base_url"


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.invalid/v1",
        "http://127.0.0.1:8000/v1",
        "https://x.invalid/openai/deployments/m?api-version=2024-02-01",
        "https://openrouter.example.invalid/api/v1/",
    ],
)
def test_plain_endpoints_pass_and_are_shown_as_is(url: str) -> None:
    assert url_credential_problem(url) is None and redact_url(url) == url
    account = Account(name="acc", owner="carol", provider="openai-compatible", base_url=url)
    assert account.reported_problem() is None and account.model_dump()["base_url"] == url


def test_redact_url_drops_userinfo_and_keys() -> None:
    url = f"https://fakeuser:FAKEPASS@x.invalid/v1?api_key={KEY}&model=m"
    assert redact_url(url) == "https://x.invalid/v1?api_key=REDACTED&model=m"
    assert redact_url(f"https://x.invalid/{KEY}/v1") == "https://x.invalid/REDACTED/v1"
