from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from nacra.adapters.quota import find_quota_message, parse_reset_time, quota_classification
from nacra.core.models import ClassKind

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "text",
    [
        "Claude AI usage limit reached|1780329600",
        "Error: You've hit your usage limit. Upgrade or wait.",
        "anthropic.RateLimitError: Error code: 429 - {'type': 'rate_limit_error'}",
        "openai.RateLimitError: You exceeded your current quota, please check your plan",
        "{'error': {'code': 'insufficient_quota'}}",
        "google.api_core.exceptions: 429 RESOURCE_EXHAUSTED",
        "HTTP/1.1 429 Too Many Requests",
        "status_code=429",
        "Weekly limit reached for this account",
        "quota exceeded for model-a",
    ],
)
def test_quota_messages_are_recognised(text):
    assert find_quota_message(["unrelated line", f"prefix\n{text}\nsuffix"]) is not None


@pytest.mark.parametrize(
    "text",
    [
        "the task asks you to implement a rate limiter",
        "processed 429 files",
        "all tests passed",
        "",
    ],
)
def test_ordinary_text_is_not_quota(text):
    assert find_quota_message([text]) is None


def test_reset_from_unix_seconds_after_pipe():
    ts = int((NOW + timedelta(hours=3)).timestamp())
    assert parse_reset_time(f"Claude AI usage limit reached|{ts}", NOW) == NOW + timedelta(hours=3)


def test_reset_from_iso_timestamp():
    assert parse_reset_time("limit resets at 2026-06-01T15:30:00Z", NOW) == datetime(
        2026, 6, 1, 15, 30, tzinfo=UTC
    )


def test_reset_from_retry_after():
    assert parse_reset_time("Retry-After: 90", NOW) == NOW + timedelta(seconds=90)


def test_reset_from_duration():
    assert parse_reset_time("Please try again in 1h 20m 5s.", NOW) == NOW + timedelta(
        hours=1, minutes=20, seconds=5
    )
    assert parse_reset_time("try again in 2 hours and 30 minutes", NOW) == NOW + timedelta(
        hours=2, minutes=30
    )


def test_reset_from_clock_time_with_zone():
    # 12:00 UTC is 08:00 in New York (EDT); "5pm" is the same day 21:00 UTC.
    assert parse_reset_time("Your limit resets 5pm (America/New_York)", NOW) == datetime(
        2026, 6, 1, 21, tzinfo=UTC
    )
    # a time already past today rolls over to tomorrow
    assert parse_reset_time("resets at 9am (UTC)", NOW) == datetime(2026, 6, 2, 9, tzinfo=UTC)


def test_reset_times_outside_the_window_are_ignored():
    assert parse_reset_time("resets at 2020-01-01T00:00:00Z", NOW) is None
    assert parse_reset_time("resets at 2099-01-01T00:00:00Z", NOW) is None
    assert parse_reset_time("no time here", NOW) is None


def test_quota_classification():
    cls = quota_classification(["rate_limit_error", "retry-after: 30"], NOW)
    assert cls is not None
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "quota", True)
    assert cls.account_cooldown_until == NOW + timedelta(seconds=30)
    assert quota_classification(["fine"], NOW) is None


def test_naive_now_is_rejected():
    with pytest.raises(ValueError):
        parse_reset_time("retry-after: 5", datetime(2026, 1, 1))


def test_free_text_patterns_are_opt_in():
    from nacra.adapters.quota import QUOTA_PATTERNS, text_quota_patterns

    assert text_quota_patterns(None) == () and text_quota_patterns(False) == ()
    assert text_quota_patterns(True) == QUOTA_PATTERNS
    own = text_quota_patterns(["provider says: slow down"])
    assert quota_classification(["PROVIDER SAYS: slow down"], NOW, own) is not None
    assert quota_classification(["HTTP/1.1 429 Too Many Requests"], NOW, ()) is None
    for bad in ("yes", [1], ["("]):
        with pytest.raises(ValueError):
            text_quota_patterns(bad)


def test_quota_exception_types():
    from nacra.adapters.quota import QUOTA_EXCEPTION

    for name in ("RateLimitError", "ResourceExhausted", "InsufficientQuotaError", "TooManyRequestsError"):
        assert QUOTA_EXCEPTION.search(name), name
    for name in ("AgentTimeoutError", "RewardFileNotFoundError", "EnvironmentStartTimeoutError"):
        assert not QUOTA_EXCEPTION.search(name), name


def test_quota_on_pass_option():
    from nacra.adapters.quota import quota_on_pass

    assert quota_on_pass(None) == "infra" and quota_on_pass("infra") == "infra"
    assert quota_on_pass("count") == "count"
    with pytest.raises(ValueError):
        quota_on_pass(True)
