"""Tests for converting provider usage reports into token kinds (no network)."""

import json
from pathlib import Path
from typing import Any

import pytest

from burnscope.models import TokenUsage
from burnscope.providers.usage import UsageError, token_usage_from_report

RESPONSES = Path(__file__).parent / "fixtures" / "responses"
RECORDED = sorted(RESPONSES.glob("*/*.json"))


def recorded_usage(provider: str, probe: str) -> dict[str, Any]:
    record = json.loads((RESPONSES / provider / f"{probe}.json").read_text(encoding="utf-8"))
    usage: dict[str, Any] = record["body"]["usage"]
    return usage


# --- real recorded responses --------------------------------------------------


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_recorded_response_adds_up_to_the_reported_total(path: Path) -> None:
    usage = json.loads(path.read_text(encoding="utf-8"))["body"]["usage"]

    assert token_usage_from_report(usage).total == usage["total_tokens"]


def test_groq_reasoning_is_taken_out_of_the_completion_count() -> None:
    # 71 completion tokens, of which 61 are reasoning: only 10 are visible output.
    usage = token_usage_from_report(recorded_usage("groq", "short"))

    assert usage == TokenUsage(uncached_input=78, output=10, reasoning=61)


def test_gemini_hidden_thinking_is_found_in_the_gap_to_the_total() -> None:
    # prompt 30 + completion 2 = 32, but the total is 172: 140 tokens of hidden thinking.
    usage = token_usage_from_report(recorded_usage("google", "reasoning"))

    assert usage == TokenUsage(uncached_input=30, output=2, reasoning=140)


def test_gemini_cached_tokens_are_taken_out_of_the_prompt_count() -> None:
    usage = token_usage_from_report(recorded_usage("google", "cache_repeat_2"))

    assert usage == TokenUsage(uncached_input=3318, cached_input=6121, output=244)


def test_a_first_call_without_cache_details_counts_zero_cached_tokens() -> None:
    usage = token_usage_from_report(recorded_usage("google", "cache_repeat_1"))

    assert usage.cached_input == 0
    assert usage.uncached_input == 9439


# --- made-up reports that don't add up ------------------------------------------


def report(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    return base | fields


def test_null_details_count_as_zero() -> None:
    usage = token_usage_from_report(
        report(prompt_tokens_details=None, completion_tokens_details={"reasoning_tokens": None})
    )

    assert usage == TokenUsage(uncached_input=100, output=50)


def test_reasoning_reported_and_matching_the_gap_is_counted_once() -> None:
    usage = token_usage_from_report(
        report(total_tokens=170, completion_tokens_details={"reasoning_tokens": 20})
    )

    assert usage == TokenUsage(uncached_input=100, output=50, reasoning=20)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"total_tokens": None}, "no 'total_tokens' field"),
        ({"prompt_tokens": -1}, "whole number of 0 or more"),
        ({"completion_tokens": 2.5}, "whole number of 0 or more"),
        ({"prompt_tokens": True}, "whole number of 0 or more"),
        ({"prompt_tokens_details": {"cached_tokens": 101}}, "larger than prompt_tokens"),
        ({"prompt_tokens_details": "lots"}, "should be an object"),
        ({"total_tokens": 149}, "don't add up"),
        ({"completion_tokens_details": {"reasoning_tokens": 51}}, "larger than completion"),
        (
            {"total_tokens": 170, "completion_tokens_details": {"reasoning_tokens": 5}},
            "doesn't match the 20 tokens",
        ),
    ],
)
def test_inconsistent_reports_raise_a_clear_error(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(UsageError, match=message):
        token_usage_from_report(report(**fields))


def test_a_missing_field_is_an_error() -> None:
    with pytest.raises(UsageError, match="no 'prompt_tokens' field"):
        token_usage_from_report({"completion_tokens": 1, "total_tokens": 1})
