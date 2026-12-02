"""Round 10 (C16): credential shapes in an account's ``base_url`` that the round 9 check missed."""

from __future__ import annotations

import pytest

from nacra.core.secrets import redact_url, url_credential_problem

RANDOM_39 = "X0NhrIXnqqQ6Es4Ull026alq50Fypub46cqKZ"
RANDOM_64 = "dCBRxWQRopHqHmHr2bVhKjZGp4psfFFYQ560ffDht5rdC6sZzds6RSzfOZGiLULU"


@pytest.mark.parametrize(
    ("url", "redacted"),
    [
        ("https://x.invalid/v1?pass=hunter2", "https://x.invalid/v1?pass=REDACTED"),
        ("https://x.invalid/v1?bearer=abcdef", "https://x.invalid/v1?bearer=REDACTED"),
        ("https://x.invalid/v1?session=abcdef1234", "https://x.invalid/v1?session=REDACTED"),
        ("https://x.invalid/v1?X-Session-Token=abc", "https://x.invalid/v1?X-Session-Token=REDACTED"),
        ("https://x.invalid/v1;key=abcdef", "https://x.invalid/v1;key=REDACTED"),
        ("https://x.invalid/v1;v=2;sig=abc/chat", "https://x.invalid/v1;v=2;sig=REDACTED/chat"),
        ("https://x.invalid/v1?sig%3Dabcdef", "https://x.invalid/v1?REDACTED"),
        ("https://x.invalid/v1#pass%3Dhunter2", "https://x.invalid/v1#REDACTED"),
        (f"https://x.invalid/v1?q={RANDOM_39}", "https://x.invalid/v1?q=REDACTED"),
        (f"https://x.invalid/v1/{RANDOM_64}", "https://x.invalid/v1/REDACTED"),
        (f"https://x.invalid/{RANDOM_64[:33]}/v1", "https://x.invalid/REDACTED/v1"),
    ],
)
def test_reported_shapes_are_refused_and_redacted(url: str, redacted: str) -> None:
    assert url_credential_problem(url) is not None
    assert redact_url(url) == redacted


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com/v1",
        "http://localhost:8000/v1?api-version=2024-02-01",
        "https://x.invalid/openai/deployments/gpt-4o-mini/chat",
        "https://x.invalid/v1/projects/123e4567-e89b-12d3-a456-426614174000/models",
        "https://x.invalid/v1/0123456789abcdef0123456789abcdef/gateway/openai",
        "https://x.invalid/v1/" + "0123456789abcdef" * 4,  # a lower-case hex id in the path
        "https://x.invalid/v1?model=meta-llama/Llama-3.1-8B-Instruct",
        "https://x.invalid/v1/Meta-Llama-3-8B-Instruct-Turbo-v2",
        "https://x.invalid/v1;v=2",
        "https://x.invalid/compat/v1beta/openai",
        "https://x.invalid/v1?authuser=0&passive=true&sessions=all",
    ],
)
def test_ordinary_endpoints_are_accepted(url: str) -> None:
    assert url_credential_problem(url) is None
    assert redact_url(url) == url
