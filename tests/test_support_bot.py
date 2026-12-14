"""Tests for the example support agent and its tools (scripted model, no network)."""

import asyncio
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from burnscope.agent import AgentContext, CallLimitError
from burnscope.checks import check_answer
from burnscope.models import TokenUsage, ToolCall
from burnscope.recorder import CallRecord
from burnscope.tasks import load_tasks

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "support_bot"


def load(name: str) -> ModuleType:
    if str(EXAMPLE) not in sys.path:
        sys.path.insert(0, str(EXAMPLE))  # the agent imports its sibling `shop`
    spec = importlib.util.spec_from_file_location(f"support_bot_{name}", EXAMPLE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


agent = load("agent")
shop = load("shop")


def reply(*tool_calls: tuple[str, str], content: str | None = None) -> CallRecord:
    """A recorded model reply that asks for tool calls, or gives a final answer."""
    calls = tuple(ToolCall(id=f"c{i}", name=n, arguments=a) for i, (n, a) in enumerate(tool_calls))
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in calls
        ]
        message["reasoning"] = "private notes"
    return CallRecord(
        provider="fake",
        requested_model="m",
        reported_model="m",
        started_at=datetime(2026, 12, 14, tzinfo=UTC),
        latency_s=0.1,
        usage=TokenUsage(uncached_input=10, output=5),
        raw_usage={},
        finish_reason="tool_calls" if calls else "stop",
        content=content,
        tool_calls=calls,
        response_message=message,
        request_messages=(),
    )


class Scripted:
    """A fake model that gives prepared replies and remembers what it was sent."""

    def __init__(self, *replies: CallRecord) -> None:
        self.replies = list(replies)
        self.sent: list[list[dict[str, Any]]] = []
        self.params: list[dict[str, Any]] = []

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord:
        self.sent.append([dict(m) for m in messages])
        self.params.append(params)
        return self.replies.pop(0)


def three_step_script() -> Scripted:
    return Scripted(
        reply(("lookup_order", '{"order_id": "1093"}')),
        reply(("search_help", '{"query": "returns gift card"}')),
        reply(content="Yes, within 30 days; the refund goes to your gift card."),
    )


class Clock:
    """Each reading is one second later."""

    def __init__(self) -> None:
        self.time = datetime(2026, 12, 14, 9, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.time += timedelta(seconds=1)
        return self.time


def run(script: Scripted, *, fixed: bool) -> tuple[str | None, AgentContext]:
    ctx = AgentContext(script, "m")
    answer = asyncio.run(agent.run_agent("return 1093?", ctx, fixed=fixed, now=Clock()))
    return answer, ctx


# --- the planted mistakes, and their fixes ------------------------------------------


def test_naive_prompt_starts_with_a_timestamp_that_changes_every_call() -> None:
    script = three_step_script()
    run(script, fixed=False)

    systems = [messages[0]["content"] for messages in script.sent]
    assert all(s.startswith("Current date and time: 2026-12-14 09:00:0") for s in systems)
    assert len(set(systems)) == 3  # a different prompt start on every call


def test_fixed_prompt_starts_with_the_handbook_and_stays_identical() -> None:
    script = three_step_script()
    run(script, fixed=True)

    systems = {messages[0]["content"] for messages in script.sent}
    assert len(systems) == 1
    (system,) = systems
    assert system.startswith(f"You are the customer help assistant for {shop.SHOP}")
    assert system.endswith("Today's date: 2026-12-14.")


def test_naive_loop_forgets_earlier_tool_results_and_fixed_keeps_them() -> None:
    naive, fixed = three_step_script(), three_step_script()
    run(naive, fixed=False)
    run(fixed, fixed=True)

    def tool_results(messages: list[dict[str, Any]]) -> list[str]:
        return [m["content"][:20] for m in messages if m["role"] == "tool"]

    assert tool_results(naive.sent[2]) == [shop.search_help("returns gift card")[:20]]
    assert tool_results(fixed.sent[2]) == [
        shop.lookup_order("1093")[:20],
        shop.search_help("returns gift card")[:20],
    ]


def test_naive_max_tokens_is_low_and_fixed_leaves_room_for_reasoning() -> None:
    naive, fixed = three_step_script(), three_step_script()
    run(naive, fixed=False)
    run(fixed, fixed=True)

    assert {p["max_tokens"] for p in naive.params} == {agent.NAIVE_MAX_TOKENS}
    assert {p["max_tokens"] for p in fixed.params} == {agent.FIXED_MAX_TOKENS}


# --- the loop -----------------------------------------------------------------------


def test_the_answer_and_every_call_are_recorded() -> None:
    answer, ctx = run(three_step_script(), fixed=True)

    assert answer == "Yes, within 30 days; the refund goes to your gift card."
    assert len(ctx.recording.calls) == 3


def test_replies_are_sent_back_without_groqs_reasoning_text() -> None:
    script = three_step_script()
    run(script, fixed=True)

    assistant = [m for m in script.sent[1] if m["role"] == "assistant"]
    assert assistant and "reasoning" not in assistant[0]
    assert script.sent[1][-1] == {
        "role": "tool",
        "tool_call_id": "c0",
        "content": shop.lookup_order("1093"),
    }


def test_no_answer_after_too_many_turns() -> None:
    script = Scripted(*[reply(("search_help", '{"query": "x"}'))] * agent.MAX_TURNS)

    answer, ctx = run(script, fixed=True)

    assert answer is None
    assert len(ctx.recording.calls) == agent.MAX_TURNS


def test_the_context_stops_a_runaway_agent() -> None:
    ctx = AgentContext(Scripted(reply(content="a"), reply(content="b")), "m", max_calls=1)
    asyncio.run(ctx.chat([]))

    with pytest.raises(CallLimitError, match="1 model calls"):
        asyncio.run(ctx.chat([]))


# --- tools and tasks ----------------------------------------------------------------


def test_search_finds_the_relevant_article() -> None:
    assert shop.search_help("my book arrived damaged with a torn cover").startswith(
        "# Damaged or faulty items"
    )


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("lookup_order", '{"order_id": "#1042"}', '"expected_delivery": "December 18"'),
        ("lookup_order", '{"order_id": "999"}', "No order found"),
        ("lookup_order", "not json", "not valid JSON"),
        ("refund_everything", "{}", "unknown tool"),
    ],
)
def test_tools_answer_bad_calls_with_text_not_exceptions(
    name: str, arguments: str, expected: str
) -> None:
    assert expected in shop.run_tool(name, arguments)


def test_the_handbook_is_long_enough_to_be_cached() -> None:
    assert len(shop.handbook()) > 16_000  # roughly 4,500 tokens


@pytest.mark.parametrize(
    ("task_id", "good", "bad"),
    [
        ("order-status", "It has shipped and should arrive December 18.", "It is on its way."),
        (
            "gift-card-return",
            "Yes, you have 30 days; the refund goes back to your gift card.",
            "Yes, refunded to your card.",
        ),
        (
            "damaged-book",
            "Send us a photo and we'll post a free replacement.",
            "Sorry about that! Please return it.",
        ),
    ],
)
def test_the_example_tasks_pass_good_answers_and_fail_bad_ones(
    task_id: str, good: str, bad: str
) -> None:
    tasks = load_tasks(EXAMPLE / "tasks.yaml")
    task = tasks.task(task_id)

    assert check_answer(tasks, task, good).passed
    result = check_answer(tasks, task, bad)
    assert not result.passed and "missing" in result.reason
