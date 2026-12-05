"""Tests for call records and run recordings."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from burnscope.models import TokenUsage
from burnscope.recorder import CallRecord, RunRecording

START = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def call(**fields: Any) -> CallRecord:
    values: dict[str, Any] = {
        "provider": "google",
        "requested_model": "gemini-3.1-flash-lite",
        "reported_model": "gemini-3.1-flash-lite",
        "started_at": START,
        "latency_s": 1.0,
        "usage": TokenUsage(uncached_input=100, output=10),
        "raw_usage": {},
        "finish_reason": "stop",
        "content": "hi",
        "response_message": {"role": "assistant", "content": "hi"},
        "request_messages": ({"role": "user", "content": "hello"},),
    }
    return CallRecord(**(values | fields))


def test_a_run_adds_up_the_tokens_of_its_calls() -> None:
    run = RunRecording()
    run.add(call(usage=TokenUsage(uncached_input=100, output=10)))
    run.add(call(usage=TokenUsage(cached_input=90, uncached_input=20, reasoning=5)))

    assert run.usage == TokenUsage(uncached_input=120, cached_input=90, output=10, reasoning=5)
    assert run.started_at == START


def test_an_empty_run_has_no_start_time() -> None:
    assert RunRecording().started_at is None
    assert RunRecording().usage.total == 0


def test_a_models_prefix_alone_is_not_a_model_change() -> None:
    assert not call(reported_model="models/gemini-3.1-flash-lite").model_changed
    assert call(reported_model="gemini-3.5-flash-lite").model_changed


def test_start_times_must_carry_a_time_zone() -> None:
    with pytest.raises(ValidationError):
        call(started_at=datetime(2026, 12, 5, 12, 0))
    assert call(started_at=START + timedelta(hours=5)).started_at.tzinfo is not None
