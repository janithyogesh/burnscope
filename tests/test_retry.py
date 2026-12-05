"""Tests for retry waits (no network)."""

import pytest

from burnscope.providers.retry import RetryPolicy, backoff_delay, requested_delay


@pytest.mark.parametrize(("attempt", "expected"), [(1, 1.0), (2, 2.0), (3, 4.0), (8, 60.0)])
def test_backoff_doubles_up_to_the_limit(attempt: int, expected: float) -> None:
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=60.0)

    assert backoff_delay(policy, attempt, random=lambda: 1.0) == expected


def test_jitter_waits_between_half_and_all_of_the_delay() -> None:
    policy = RetryPolicy(base_delay_s=1.0)

    assert backoff_delay(policy, 3, random=lambda: 0.0) == 2.0
    assert backoff_delay(policy, 3, random=lambda: 0.5) == 3.0


def test_retry_after_in_seconds_is_used() -> None:
    assert requested_delay({"retry-after": "2.5"}, None) == 2.5


def test_retry_after_as_a_date_falls_back_to_our_backoff() -> None:
    assert requested_delay({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None) is None


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"details": [{"retryDelay": "13s"}]}},
        [{"error": {"details": [{"@type": "x"}, {"retryDelay": "13s"}]}}],
    ],
)
def test_gemini_retry_delay_is_read_from_the_error_body(body: object) -> None:
    assert requested_delay({}, body) == 13.0


@pytest.mark.parametrize("body", [None, "oops", {"error": "x"}, [{"error": {"details": 5}}]])
def test_no_requested_wait_when_the_provider_gives_none(body: object) -> None:
    assert requested_delay({}, body) is None
