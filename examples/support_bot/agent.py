"""Example agent: a bookshop help bot with two tools (search_help, lookup_order).

It comes in two versions so burnscope's findings can be checked against a known truth.

`naive_agent` is a typical first version, with three common mistakes planted on purpose:

1. The system prompt starts with the current date and time, to the second. Every call
   therefore starts differently, so the provider's prompt cache never matches, and the
   long handbook is paid for at full price on every call.
2. The loop keeps only the latest tool exchange, not the whole conversation, "to keep
   prompts short". The model forgets what it already looked up and repeats searches.
3. `max_tokens` is set low "to save money". Reasoning models spend those tokens
   thinking, so some runs stop before giving any answer, and their cost is wasted.

`fixed_agent` is the same agent with the three fixes: the date moves to the end of the
system prompt (and only the day, not the second), the whole conversation is kept, and
`max_tokens` leaves room for reasoning.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from shop import TOOLS, handbook, run_tool

from burnscope.agent import AgentContext, reply_message

MAX_TURNS = 6
NAIVE_MAX_TOKENS = 350
FIXED_MAX_TOKENS = 4000


def _utc_now() -> datetime:
    return datetime.now(UTC)


def system_prompt(now: datetime, *, fixed: bool) -> str:
    """The system prompt: the long handbook plus the current date."""
    if fixed:
        return f"{handbook()}\n\nToday's date: {now:%Y-%m-%d}."
    return f"Current date and time: {now:%Y-%m-%d %H:%M:%S} UTC.\n\n{handbook()}"


async def run_agent(
    task_input: str,
    ctx: AgentContext,
    *,
    fixed: bool,
    now: Callable[[], datetime] = _utc_now,
) -> str | None:
    """Answer one customer question, calling tools as the model asks."""
    user = {"role": "user", "content": task_input}
    history: list[dict[str, Any]] = []
    max_tokens = FIXED_MAX_TOKENS if fixed else NAIVE_MAX_TOKENS

    for _ in range(MAX_TURNS):
        system = {"role": "system", "content": system_prompt(now(), fixed=fixed)}
        record = await ctx.chat([system, user, *history], tools=TOOLS, max_tokens=max_tokens)
        if not record.tool_calls:
            return record.content
        exchange = [reply_message(record)] + [
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": run_tool(call.name, call.arguments),
            }
            for call in record.tool_calls
        ]
        # Mistake 2 in the naive version: forget everything but the latest exchange.
        history = [*history, *exchange] if fixed else exchange
    return None


async def naive_agent(task_input: str, ctx: AgentContext) -> str | None:
    """The first version, with the three planted mistakes."""
    return await run_agent(task_input, ctx, fixed=False)


async def fixed_agent(task_input: str, ctx: AgentContext) -> str | None:
    """The same agent with the three mistakes fixed."""
    return await run_agent(task_input, ctx, fixed=True)
