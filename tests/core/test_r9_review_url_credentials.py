"""Round 9 review: credential placements in an account's ``base_url`` that the C02 check missed
(a bare query or fragment token, a ``;``-separated key, a percent-encoded key in the path)."""

from __future__ import annotations

import pytest

from nacra.core.models import Account
from nacra.core.secrets import redact_url, url_credential_problem

OPAQUE = "Zq9" * 14  # a 42-character opaque token
KEY = "sk-proj-" + "Ab3dE" * 8


@pytest.mark.parametrize(
    ("url", "redacted"),
    [
        (f"https://h.invalid/v1?{OPAQUE}", "https://h.invalid/v1?REDACTED"),
        (f"https://h.invalid/v1#{OPAQUE}", "https://h.invalid/v1#REDACTED"),
        (f"https://h.invalid/v1?model=m&{OPAQUE}", "https://h.invalid/v1?model=m&REDACTED"),
        ("https://h.invalid/v1?q=1;key=FAKEKEY", "https://h.invalid/v1?q=1;key=REDACTED"),
        ("https://h.invalid/v1?q=1;" + OPAQUE, "https://h.invalid/v1?q=1;REDACTED"),
        ("https://h.invalid/" + KEY.replace("-", "%2D", 1) + "/v1", "https://h.invalid/REDACTED/v1"),
        ("https://h.invalid/v1?x=" + KEY.replace("-", "%2D", 1), "https://h.invalid/v1?x=REDACTED"),
    ],
)
def test_missed_credential_placements_are_refused_and_redacted(url: str, redacted: str) -> None:
    assert url_credential_problem(url) is not None
    account = Account(name="acc", owner="carol", provider="openai-compatible", base_url=url)
    found = account.reported_problem()
    assert found is not None and found[0] == "base_url"
    assert redact_url(url) == redacted
    assert account.model_dump()["base_url"] == redacted


@pytest.mark.parametrize(
    "url",
    [
        "https://h.invalid/v1?debug",
        "https://h.invalid/v1#section-2",
        "https://h.invalid/v1?a=1;b=2",
        "https://h.invalid/v1/some%20path?api-version=2024-02-01",
    ],
)
def test_short_bare_items_and_plain_encodings_still_pass(url: str) -> None:
    assert url_credential_problem(url) is None and redact_url(url) == url
