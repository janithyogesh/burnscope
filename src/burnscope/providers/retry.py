"""When to retry a failed call, and how long to wait first.

Free tiers have tight rate limits, so a 429 ("too many requests") is normal. We retry
it, and temporary server errors, with exponential backoff: wait about 1s, 2s, 4s, ...
with some randomness ("jitter") so parallel runs don't all retry at the same moment.
When the provider says how long to wait (Groq's `retry-after` header, or Gemini's
`retryDelay` in the error body), we wait exactly that long instead.

Errors that a retry can't fix, such as a bad API key (401) or an unknown model (404),
are not retried.
"""

import re
from collections.abc import Callable, Mapping

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class RetryPolicy(BaseModel):
    """How many times to try a call and how long to wait between tries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: PositiveInt = 5
    base_delay_s: PositiveFloat = 1.0
    max_delay_s: PositiveFloat = Field(default=60.0)
    """Longest wait we accept. A longer requested wait (e.g. a daily limit) gives up."""


def backoff_delay(policy: RetryPolicy, attempt: int, random: Callable[[], float]) -> float:
    """Seconds to wait after failed attempt number `attempt` (1, 2, ...), with jitter.

    The wait doubles each attempt, capped at `max_delay_s`, and is then multiplied by a
    random factor between 0.5 and 1.0.
    """
    delay = min(policy.max_delay_s, policy.base_delay_s * 2.0 ** (attempt - 1))
    return delay * (0.5 + random() / 2)


def requested_delay(headers: Mapping[str, str], body: object) -> float | None:
    """The wait the provider asked for, in seconds, or None if it didn't say."""
    retry_after = headers.get("retry-after")
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass  # an HTTP date instead of seconds: fall back to our own backoff
    return _google_retry_delay(body)


_SECONDS = re.compile(r"^(\d+(?:\.\d+)?)s$")


def _google_retry_delay(body: object) -> float | None:
    """Gemini puts e.g. {"retryDelay": "13s"} in the error's details list."""
    errors = body if isinstance(body, list) else [body]
    for item in errors:
        error = item.get("error") if isinstance(item, dict) else None
        details = error.get("details") if isinstance(error, dict) else None
        for detail in details if isinstance(details, list) else []:
            delay = detail.get("retryDelay") if isinstance(detail, dict) else None
            match = _SECONDS.match(delay) if isinstance(delay, str) else None
            if match:
                return float(match.group(1))
    return None
