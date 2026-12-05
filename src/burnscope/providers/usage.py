"""Turn a provider's reported `usage` into burnscope's non-overlapping token kinds.

OpenAI-compatible APIs report `prompt_tokens`, `completion_tokens` and `total_tokens`,
but providers differ in what those include. Measured on real responses (see
tests/fixtures/responses), in December 2026:

- Cached input is *inside* `prompt_tokens`, reported as
  `prompt_tokens_details.cached_tokens`. Both Groq and Gemini leave the field out when
  nothing was cached.
- Groq reports reasoning *inside* `completion_tokens`, as
  `completion_tokens_details.reasoning_tokens`, and prompt + completion = total.
- Gemini reports no reasoning field: its hidden thinking is outside
  `completion_tokens` and shows up only in the total, so total > prompt + completion.

Rather than hard-coding each provider, one rule covers both: the parts must add up to
`total_tokens`. Any gap between prompt + completion and the total is hidden reasoning.
Numbers that cannot add up raise `UsageError` instead of being recorded wrongly.

Known limitation: a gap caused by something other than reasoning (for example a
provider counting tool-use prompt tokens only in the total) would be counted as
reasoning. Neither provider did this in the recorded responses.
"""

from collections.abc import Mapping

from burnscope.models import TokenUsage


class UsageError(ValueError):
    """A provider's usage numbers are missing or don't add up."""


def token_usage_from_report(usage: Mapping[str, object]) -> TokenUsage:
    """Split an OpenAI-style `usage` object into non-overlapping token kinds.

    The returned `TokenUsage.total` always equals the reported `total_tokens`.
    Raises `UsageError` with an explanation when a field is missing or the numbers
    are inconsistent.
    """
    prompt = _count(usage, "prompt_tokens")
    completion = _count(usage, "completion_tokens")
    total = _count(usage, "total_tokens")
    cached = _detail(usage, "prompt_tokens_details", "cached_tokens")
    reported_reasoning = _detail(usage, "completion_tokens_details", "reasoning_tokens")

    if cached > prompt:
        raise UsageError(
            f"cached_tokens ({cached}) is larger than prompt_tokens ({prompt}); "
            "cached tokens should be part of the prompt."
        )

    gap = total - prompt - completion
    if gap < 0:
        raise UsageError(
            f"total_tokens ({total}) is smaller than prompt_tokens + completion_tokens "
            f"({prompt} + {completion}); the provider's numbers don't add up."
        )

    if gap == 0:
        # Reasoning (if any) is counted inside completion_tokens, as Groq does.
        if reported_reasoning > completion:
            raise UsageError(
                f"reasoning_tokens ({reported_reasoning}) is larger than completion_tokens "
                f"({completion}), but the total says reasoning is inside the completion."
            )
        reasoning = reported_reasoning
        output = completion - reasoning
    else:
        # Hidden reasoning is outside completion_tokens, as Gemini does.
        if reported_reasoning not in (0, gap):
            raise UsageError(
                f"reasoning_tokens ({reported_reasoning}) doesn't match the {gap} tokens "
                "missing from the total (total - prompt - completion)."
            )
        reasoning = gap
        output = completion

    return TokenUsage(
        uncached_input=prompt - cached,
        cached_input=cached,
        output=output,
        reasoning=reasoning,
    )


def _count(usage: Mapping[str, object], name: str) -> int:
    """A required token count: present, a whole number and not negative."""
    if name not in usage or usage[name] is None:
        raise UsageError(f"The usage report has no {name!r} field: {dict(usage)}")
    return _check_count(usage[name], name)


def _detail(usage: Mapping[str, object], group: str, name: str) -> int:
    """An optional nested count such as prompt_tokens_details.cached_tokens; missing = 0."""
    details = usage.get(group)
    if details is None:
        return 0
    if not isinstance(details, Mapping):
        raise UsageError(f"{group!r} should be an object, got {details!r}")
    value = details.get(name)
    return 0 if value is None else _check_count(value, f"{group}.{name}")


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UsageError(f"{name!r} should be a whole number of 0 or more, got {value!r}")
    return value
