"""One client for every OpenAI-compatible provider (Groq, Gemini), recording each call.

It uses the `openai` package pointed at the provider's base URL. That is only the
request format: no request goes to OpenAI. The package's own retries are switched
off, so every attempt, and every wait, is ours and visible in the record.
"""

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

import httpx2
import openai
from pydantic import SecretStr

from burnscope.models import ToolCall
from burnscope.providers.registry import ProviderInfo
from burnscope.providers.retry import (
    RETRYABLE_STATUS,
    RetryPolicy,
    backoff_delay,
    requested_delay,
)
from burnscope.providers.usage import UsageError, token_usage_from_report
from burnscope.recorder import CallRecord

logger = logging.getLogger(__name__)


class ProviderCallError(RuntimeError):
    """A call failed and retrying didn't (or couldn't) help."""

    def __init__(self, message: str, *, status: int | None = None, attempts: int = 1) -> None:
        super().__init__(message)
        self.status = status
        self.attempts = attempts


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ChatClient:
    """Send chat requests to one provider and return a `CallRecord` for each.

    `sleep`, `now`, `perf_counter`, `random` and `http_client` can be replaced in tests,
    so retries run instantly and no request leaves the machine.
    """

    def __init__(
        self,
        provider: ProviderInfo,
        api_key: SecretStr,
        *,
        retry: RetryPolicy | None = None,
        timeout_s: float = 120.0,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], datetime] = _utc_now,
        perf_counter: Callable[[], float] = time.perf_counter,
        random: Callable[[], float] = random.random,
    ) -> None:
        self.provider = provider
        self.retry = retry or RetryPolicy()
        self._client = openai.AsyncOpenAI(
            base_url=provider.base_url,
            api_key=api_key.get_secret_value(),
            max_retries=0,
            timeout=timeout_s,
            http_client=http_client,
        )
        self._sleep = sleep
        self._now = now
        self._perf_counter = perf_counter
        self._random = random

    def __repr__(self) -> str:
        return f"ChatClient(provider={self.provider.name!r})"  # never show the key

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord:
        """Send one chat request (retrying when that can help) and record it.

        `params` are passed to the API unchanged, e.g. `max_tokens=500` or
        `reasoning_effort="low"`. Raises `ProviderCallError` when the call fails.
        """
        request: dict[str, Any] = {"model": model, "messages": list(messages), **params}
        if tools:
            request["tools"] = list(tools)

        retry_wait = 0.0
        started_at = self._now()  # the first attempt: a retried call starts when it was asked
        for attempt in range(1, self.retry.max_attempts + 1):
            start = self._perf_counter()
            try:
                raw = await self._client.chat.completions.with_raw_response.create(
                    **cast(Any, request)
                )
                body = raw.http_response.json()
            except openai.APIStatusError as error:
                delay = self._delay_after_status(error, model, attempt)
            except openai.APIConnectionError as error:
                if attempt == self.retry.max_attempts:
                    raise ProviderCallError(
                        f"Could not reach {self.provider.name} after {attempt} attempts "
                        f"({error}). Check your internet connection.",
                        attempts=attempt,
                    ) from error
                delay = backoff_delay(self.retry, attempt, self._random)
            else:
                latency = self._perf_counter() - start
                return self._record(
                    request, body, started_at, latency, attempt=attempt, retry_wait=retry_wait
                )
            logger.info("%s: attempt %d failed, waiting %.1fs", self.provider.name, attempt, delay)
            await self._sleep(delay)
            retry_wait += delay
        raise AssertionError("unreachable: the loop always returns or raises")

    def _delay_after_status(self, error: openai.APIStatusError, model: str, attempt: int) -> float:
        """How long to wait before retrying, or raise if retrying won't help."""
        status = error.status_code
        name = self.provider.name
        if status not in RETRYABLE_STATUS:
            raise ProviderCallError(
                _status_message(self.provider, model, status, _body_text(error)),
                status=status,
                attempts=attempt,
            ) from error
        if attempt == self.retry.max_attempts:
            what = "kept rate limiting (429)" if status == 429 else f"kept failing ({status})"
            raise ProviderCallError(
                f"{name} {what} after {attempt} attempts. Wait a minute and try again, "
                "or run fewer calls at the same time.",
                status=status,
                attempts=attempt,
            ) from error

        asked = requested_delay(error.response.headers, _body_json(error))
        if asked is None:
            return backoff_delay(self.retry, attempt, self._random)
        if asked > self.retry.max_delay_s:
            raise ProviderCallError(
                f"{name} asked us to wait {asked:.0f}s before retrying, longer than the "
                f"{self.retry.max_delay_s:.0f}s limit. A daily limit may have been reached; "
                "try again later.",
                status=status,
                attempts=attempt,
            ) from error
        return asked

    def _record(
        self,
        request: dict[str, Any],
        body: Any,
        started_at: datetime,
        latency: float,
        *,
        attempt: int,
        retry_wait: float,
    ) -> CallRecord:
        model = request["model"]
        where = f"{self.provider.name}/{model}"
        try:
            choice = body["choices"][0]
            message: dict[str, Any] = choice["message"]
            raw_usage: dict[str, Any] = body["usage"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderCallError(
                f"Unexpected response from {where}: no choices, message or usage ({error!r})."
            ) from error
        try:
            usage = token_usage_from_report(raw_usage)
        except UsageError as error:
            raise UsageError(f"{where}: {error}") from error

        warnings: list[str] = []
        reported = body.get("model")
        if not isinstance(reported, str) or not reported:
            warnings.append(f"{where}: the response did not say which model answered.")
            reported = model

        params = {k: v for k, v in request.items() if k not in ("model", "messages", "tools")}
        record = CallRecord(
            provider=self.provider.name,
            requested_model=model,
            reported_model=reported,
            started_at=started_at,
            latency_s=max(0.0, latency),
            retry_wait_s=retry_wait,
            attempts=attempt,
            usage=usage,
            raw_usage=raw_usage,
            finish_reason=choice.get("finish_reason"),
            content=message.get("content"),
            tool_calls=_tool_calls(message),
            response_message=message,
            request_messages=tuple(dict(m) for m in request["messages"]),
            request_tools=tuple(dict(t) for t in request.get("tools", ())),
            request_params=params,
            warnings=tuple(warnings),
        )
        if record.model_changed:
            note = (
                f"Requested {self.provider.name}/{model}, but the API reports that "
                f"{reported} answered."
            )
            logger.warning(note)
            record = record.model_copy(update={"warnings": (*record.warnings, note)})
        return record


def _tool_calls(message: Mapping[str, Any]) -> tuple[ToolCall, ...]:
    calls = []
    for call in message.get("tool_calls") or ():
        function = call.get("function") or {}
        calls.append(
            ToolCall(
                id=call.get("id"),
                name=function.get("name", ""),
                arguments=function.get("arguments") or "",
            )
        )
    return tuple(calls)


def _status_message(provider: ProviderInfo, model: str, status: int, detail: str) -> str:
    """A clear message for errors that retrying can't fix."""
    name = provider.name
    if status in (401, 403):
        return (
            f"{name} rejected the API key ({status}). Check {provider.key_variable} in your "
            f"environment or .env file; you can create a new key at {provider.key_url}."
        )
    if status == 404:
        return f"{name} doesn't know the model {model!r} (404). Check the model ID. {detail}"
    return f"{name} refused the request ({status}): {detail}"


def _body_json(error: openai.APIStatusError) -> object:
    try:
        return error.response.json()
    except ValueError:
        return None


def _body_text(error: openai.APIStatusError) -> str:
    try:
        return error.response.text[:500]
    except Exception:
        return ""
