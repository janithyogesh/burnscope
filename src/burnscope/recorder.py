"""What burnscope keeps about every model call.

A `CallRecord` holds one call: when it started, how long it took, its tokens, its tool
calls, and enough of the request to diagnose waste later (for example, a timestamp at
the start of the prompt that stops the cache from working). A `RunRecording` collects
the calls of one agent run. Records live in memory for now; the SQLite store comes in
a later milestone.
"""

from datetime import datetime
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveInt

from burnscope.models import TokenUsage, ToolCall


class CallRecord(BaseModel):
    """Everything recorded about one model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    requested_model: str
    reported_model: str
    """The model the API says answered. Differs from `requested_model` if it was rerouted."""
    started_at: AwareDatetime
    """UTC time the successful attempt started. Prices are looked up by this date."""
    latency_s: NonNegativeFloat
    """Time from sending the successful attempt to receiving the full response."""
    retry_wait_s: NonNegativeFloat = 0.0
    """Time spent waiting between failed attempts (rate limits, server errors)."""
    attempts: PositiveInt = 1

    usage: TokenUsage
    raw_usage: dict[str, Any]
    """The provider's usage object exactly as received, so the split can be re-checked."""

    finish_reason: str | None
    """Why the model stopped: 'stop', 'tool_calls', 'length' (hit the output limit), ..."""
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    response_message: dict[str, Any]
    """The assistant message as received, including provider extras such as Gemini's
    thought signatures, which must be sent back unchanged in the next request."""

    request_messages: tuple[dict[str, Any], ...]
    request_tools: tuple[dict[str, Any], ...] = ()
    request_params: dict[str, Any] = Field(default_factory=dict)
    """Other request settings, such as max_tokens, temperature or reasoning_effort."""

    warnings: tuple[str, ...] = ()

    @property
    def model_changed(self) -> bool:
        """True when the API reports a different model from the one requested."""
        return _bare(self.reported_model) != _bare(self.requested_model)


class RunRecording(BaseModel):
    """The calls made during one agent run, in order."""

    model_config = ConfigDict(extra="forbid")

    calls: list[CallRecord] = Field(default_factory=list)

    def add(self, call: CallRecord) -> None:
        """Append one call."""
        self.calls.append(call)

    @property
    def usage(self) -> TokenUsage:
        """All tokens of the run, by kind."""
        return TokenUsage(
            uncached_input=sum(c.usage.uncached_input for c in self.calls),
            cached_input=sum(c.usage.cached_input for c in self.calls),
            cache_write=sum(c.usage.cache_write for c in self.calls),
            output=sum(c.usage.output for c in self.calls),
            reasoning=sum(c.usage.reasoning for c in self.calls),
        )

    @property
    def started_at(self) -> datetime | None:
        """When the first call started, or None for a run without calls."""
        return self.calls[0].started_at if self.calls else None


def _bare(model: str) -> str:
    """Model name without the 'models/' prefix some Google APIs add."""
    return model.removeprefix("models/")
