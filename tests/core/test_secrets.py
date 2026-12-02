from __future__ import annotations

import json

import pytest

from nacra.core.secrets import SECRETISH_RE, looks_like_secret

WORDS = [
    "ran the flask-upgrade-check task and the risk-assessment step",
    "campaign arm m-sk-hex-cache",
    "the ta-sk-runner and desk-booking-service tasks",
    "sk-learn-regression-baseline",  # an abbreviation of a library name, all lower-case words
    "the kiosk-display-controller host",
    "task_sk-something-longer",
]

SECRETS = [
    "OPENAI_API_KEY=sk-test-FAKE-pasted-0123456789",
    "key sk-proj-FAKEAb3dE5fG7hJ9kL1mN3pQ",
    "token: ghp_FAKE0123456789abcdefghij0123",
    "PROVIDER_TOKEN_ghp_FAKE0123456789abcdefghij0123",
    "id AKIAFAKE0123456789AB",
    "Authorization: Bearer FAKEtoken0123456789abcdef",
    "yhr_FAKE0123456789abcdefghij",
    "stripe sk_live_FAKE01234567",
]


@pytest.mark.parametrize("text", WORDS)
def test_hyphenated_words_are_not_credentials(text: str) -> None:
    assert not looks_like_secret(text)
    assert not SECRETISH_RE.search(json.dumps({"note": text}))  # specs are checked as JSON text


@pytest.mark.parametrize("text", SECRETS)
def test_credential_shapes_are_still_refused(text: str) -> None:
    assert looks_like_secret(text)


def test_a_key_after_an_escape_or_percent_byte_is_refused() -> None:
    key = "sk-test-FAKE-0123456789"
    assert looks_like_secret(json.dumps({"note": "line one\n" + key}))  # "...\\nsk-..." in JSON
    assert looks_like_secret("q=api_key%3D" + key)
    assert looks_like_secret(json.dumps({"note": "clé" + key}))


def test_a_distinctive_prefix_after_a_dash_is_refused() -> None:
    """A branch name or slug holding a key (round 5: R5-ST-1): the distinctive prefixes may follow
    '-' as they may follow '_'; a plain sk- after '-' stays a word."""
    assert looks_like_secret("pushed Fix-Rotate-AWS-Keys-Hotfix-ghp_FAKE0123456789abcdefghij0123")
    assert looks_like_secret("saved Prod-Backup-AKIAFAKE0123456789AB-Restore")
    assert not looks_like_secret("campaign arm flask-sk-upgrade-check")
