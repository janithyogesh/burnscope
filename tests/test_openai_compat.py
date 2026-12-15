"""Tests for the OpenAI-compatible client, using recorded responses (no network)."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from burnscope.models import TokenUsage, ToolCall
from burnscope.providers.openai_compat import ChatClient, ProviderCallError
from burnscope.providers.registry import get_provider
from burnscope.providers.retry import RetryPolicy
from burnscope.providers.usage import UsageError
from burnscope.recorder import CallRecord

RESPONSES = Path(__file__).parent / "fixtures" / "responses"
KEY = "test-key-not-real-123"
START = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
ASK = [{"role": "user", "content": "What's the weather in Colombo?"}]


def recorded_body(provider: str, probe: str) -> dict[str, Any]:
    record = json.loads((RESPONSES / provider / f"{probe}.json").read_text(encoding="utf-8"))
    body: dict[str, Any] = record["body"]
    return body


class Fake:
    """A provider that answers with prepared responses, and a clock that never waits."""

    def __init__(self, provider: str, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []
        self.sleeps: list[float] = []
        self.ticks = 0.0
        self.client = ChatClient(
            get_provider(provider),
            SecretStr(KEY),
            retry=RetryPolicy(max_attempts=3, max_delay_s=60),
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._answer)),
            sleep=self._sleep,
            now=lambda: START,
            perf_counter=self._perf_counter,
            random=lambda: 0.0,  # backoff jitter at its smallest: exactly half the delay
        )

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    async def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def _perf_counter(self) -> float:
        self.ticks += 0.25  # each reading is 0.25s later: a call takes 0.25s
        return self.ticks

    def chat(self, **kwargs: Any) -> CallRecord:
        return asyncio.run(self.client.chat(**kwargs))

    def sent(self, index: int = 0) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[index].content)
        return body


def ok(body: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=body)


def error(status: int, body: object = None, **headers: str) -> httpx2.Response:
    return httpx2.Response(status, json=body or {"error": {"message": "nope"}}, headers=headers)


# --- recording a successful call -------------------------------------------------


def test_a_groq_tool_call_is_recorded_with_tokens_timing_and_arguments() -> None:
    fake = Fake("groq", ok(recorded_body("groq", "tool_call")))
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    record = fake.chat(model="openai/gpt-oss-20b", messages=ASK, tools=tools, tool_choice="auto")

    assert record.tool_calls == (
        ToolCall(
            id="fc_4d3bcb95-688a-4ebe-abd6-d43a0428f4e3",
            name="get_weather",
            arguments='{"city":"Colombo"}',
        ),
    )
    assert record.finish_reason == "tool_calls"
    assert record.usage == TokenUsage(uncached_input=130, output=24, reasoning=31)
    assert record.raw_usage["completion_tokens"] == 55
    assert (record.started_at, record.latency_s, record.attempts) == (START, 0.25, 1)
    assert record.reported_model == "openai/gpt-oss-20b"
    assert record.warnings == ()
    assert record.request_messages == tuple(ASK)
    assert record.request_tools == tuple(tools)
    assert record.request_params == {"tool_choice": "auto"}


def test_the_request_goes_to_the_providers_url_with_the_key() -> None:
    fake = Fake("groq", ok(recorded_body("groq", "short")))

    fake.chat(model="openai/gpt-oss-20b", messages=ASK, max_tokens=50)

    request = fake.requests[0]
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert fake.sent() == {"model": "openai/gpt-oss-20b", "messages": ASK, "max_tokens": 50}


def test_gemini_hidden_thinking_and_thought_signature_are_kept() -> None:
    fake = Fake("google", ok(recorded_body("google", "reasoning")))

    record = fake.chat(model="gemini-3.1-flash-lite", messages=ASK)

    assert record.usage == TokenUsage(uncached_input=30, output=2, reasoning=140)
    assert record.content == "42"
    assert "thought_signature" in record.response_message["extra_content"]["google"]


def test_a_different_reported_model_is_flagged() -> None:
    body = recorded_body("google", "short") | {"model": "gemini-3.5-flash-lite"}
    fake = Fake("google", ok(body))

    record = fake.chat(model="gemini-2.5-flash", messages=ASK)

    assert record.model_changed
    assert record.reported_model == "gemini-3.5-flash-lite"
    assert "reports that gemini-3.5-flash-lite answered" in record.warnings[0]


def test_usage_that_does_not_add_up_names_the_provider_and_model() -> None:
    body = recorded_body("groq", "short")
    body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 3}
    fake = Fake("groq", ok(body))

    with pytest.raises(UsageError, match=r"groq/openai/gpt-oss-20b: .*don't add up"):
        fake.chat(model="openai/gpt-oss-20b", messages=ASK)


def test_a_response_without_usage_is_an_error() -> None:
    body = recorded_body("groq", "short")
    del body["usage"]
    fake = Fake("groq", ok(body))

    with pytest.raises(ProviderCallError, match="Unexpected response"):
        fake.chat(model="openai/gpt-oss-20b", messages=ASK)


# --- retries -------------------------------------------------------------------------


def test_a_rate_limit_waits_as_long_as_retry_after_says() -> None:
    fake = Fake("groq", error(429, **{"retry-after": "2"}), ok(recorded_body("groq", "short")))

    record = fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert fake.sleeps == [2.0]
    assert (record.attempts, record.retry_wait_s) == (2, 2.0)


def test_a_retried_call_starts_when_its_first_attempt_started() -> None:
    fake = Fake("groq", error(429, **{"retry-after": "2"}), ok(recorded_body("groq", "short")))
    clock = iter([START, START + timedelta(seconds=5)])
    fake.client._now = lambda: next(clock)

    record = fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert record.started_at == START


def test_a_gemini_rate_limit_waits_for_its_retry_delay() -> None:
    gemini_429 = [
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"}
                ],
            }
        }
    ]
    fake = Fake("google", error(429, gemini_429), ok(recorded_body("google", "short")))

    fake.chat(model="gemini-3.1-flash-lite", messages=ASK)

    assert fake.sleeps == [7.0]


def test_server_errors_back_off_exponentially() -> None:
    fake = Fake("groq", error(503), error(503), ok(recorded_body("groq", "short")))

    record = fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert fake.sleeps == [0.5, 1.0]  # 1s then 2s, halved by the smallest jitter
    assert record.attempts == 3


def test_it_gives_up_after_the_last_attempt() -> None:
    fake = Fake("groq", error(429), error(429), error(429))

    with pytest.raises(ProviderCallError, match=r"kept rate limiting \(429\) after 3") as info:
        fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert info.value.attempts == 3
    assert len(fake.sleeps) == 2


def test_a_very_long_requested_wait_gives_up_instead_of_waiting() -> None:
    fake = Fake("groq", error(429, **{"retry-after": "3600"}))

    with pytest.raises(ProviderCallError, match="daily limit"):
        fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert fake.sleeps == []


def test_a_rejected_key_is_not_retried_and_the_key_is_not_shown() -> None:
    fake = Fake("groq", error(401))

    with pytest.raises(ProviderCallError) as info:
        fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    message = str(info.value)
    assert "GROQ_API_KEY" in message and "console.groq.com/keys" in message
    assert KEY not in message
    assert (info.value.status, len(fake.requests)) == (401, 1)


def test_an_unknown_model_is_not_retried() -> None:
    fake = Fake("google", error(404))

    with pytest.raises(ProviderCallError, match="doesn't know the model 'gemini-9'"):
        fake.chat(model="gemini-9", messages=ASK)

    assert len(fake.requests) == 1


# --- safety -------------------------------------------------------------------------


def test_the_key_never_appears_in_the_client_or_the_record() -> None:
    fake = Fake("groq", ok(recorded_body("groq", "short")))

    record = fake.chat(model="openai/gpt-oss-20b", messages=ASK)

    assert KEY not in repr(fake.client)
    assert KEY not in record.model_dump_json()


def test_without_a_fake_transport_the_network_is_blocked_in_tests() -> None:
    client = ChatClient(get_provider("groq"), SecretStr(KEY), retry=RetryPolicy(max_attempts=1))

    with pytest.raises(ProviderCallError, match="Could not reach groq") as info:
        asyncio.run(client.chat(model="openai/gpt-oss-20b", messages=ASK))

    assert "must not use the network" in "".join(_causes(info.value))


def _causes(error: BaseException | None) -> list[str]:
    """The messages of an exception and everything that caused it."""
    messages = []
    while error is not None:
        messages.append(str(error))
        error = error.__cause__ or error.__context__
    return messages
