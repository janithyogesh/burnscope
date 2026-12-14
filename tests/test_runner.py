"""Tests for the runner and run costs (fake providers, no network)."""

import asyncio
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from burnscope.agent import AgentContext, AgentLoadError, load_agent
from burnscope.costs import call_cost, run_cost
from burnscope.data import load_default_pricing
from burnscope.models import TokenUsage
from burnscope.providers.openai_compat import ProviderCallError
from burnscope.recorder import CallRecord, RunRecording
from burnscope.runner import RunPlan, RunResult, Target, run_all
from burnscope.tasks import TaskFile, load_tasks

PRICING = load_default_pricing()
FLASH_LITE = Target(provider="google", model="gemini-3.1-flash-lite")
GPT_OSS = Target(provider="groq", model="openai/gpt-oss-20b")
DAY = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)


def record(
    provider: str, model: str, *, reported: str | None = None, content: str = "ok"
) -> CallRecord:
    return CallRecord(
        provider=provider,
        requested_model=model,
        reported_model=reported or model,
        started_at=DAY,
        latency_s=0.1,
        usage=TokenUsage(uncached_input=1000, output=100),
        raw_usage={},
        finish_reason="stop",
        content=content,
        response_message={"role": "assistant", "content": content},
        request_messages=(),
    )


class FakeProvider:
    """Answers every call with the task input echoed back, and counts parallel calls."""

    def __init__(self, provider: str, *, fail: Exception | None = None) -> None:
        self.provider = provider
        self.fail = fail
        self.calls = 0
        self.active = 0
        self.most_active = 0

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord:
        self.calls += 1
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        if self.fail is not None:
            raise self.fail
        return record(self.provider, model, content=str(messages[-1]["content"]))


async def echo_agent(task_input: str, ctx: AgentContext) -> str | None:
    reply = await ctx.chat([{"role": "user", "content": task_input}])
    return reply.content


def task_file(tmp_path: Path) -> TaskFile:
    path = tmp_path / "tasks.yaml"
    path.write_text(
        """\
name: demo
tasks:
  - {id: say-yes, input: "yes please", check: {contains: ["yes"]}}
  - {id: say-no, input: "no thanks", check: {contains: ["yes"]}}
""",
        encoding="utf-8",
    )
    return load_tasks(path)


def run(
    tmp_path: Path,
    plan: RunPlan,
    backends: Mapping[str, Any],
    agent: Any = echo_agent,
) -> list[RunResult]:
    return asyncio.run(run_all(agent, task_file(tmp_path), plan, backends, PRICING))


# --- costs ----------------------------------------------------------------------------


def test_a_call_is_priced_at_the_list_price_on_its_start_date() -> None:
    cost = call_cost(record("google", "gemini-3.1-flash-lite"), PRICING)

    # 1,000 input tokens at $0.25/M + 100 output tokens at $1.50/M
    assert cost.breakdown is not None
    assert cost.breakdown.total == pytest.approx(0.00025 + 0.00015)
    assert cost.priced_as == "google/gemini-3.1-flash-lite"


def test_an_unpriced_reported_model_falls_back_to_the_requested_one() -> None:
    cost = call_cost(record("google", "gemini-3.1-flash-lite", reported="gemini-x"), PRICING)

    assert cost.priced_as == "google/gemini-3.1-flash-lite"
    assert cost.note is not None and "gemini-x has no price" in cost.note


def test_a_model_without_any_price_has_no_cost() -> None:
    recording = RunRecording(calls=[record("google", "gemini-unknown")])

    assert call_cost(recording.calls[0], PRICING).breakdown is None
    assert run_cost(recording, PRICING) is None


# --- the runner -----------------------------------------------------------------------


def test_every_task_repeat_and_model_is_run_and_checked(tmp_path: Path) -> None:
    plan = RunPlan(targets=(FLASH_LITE, GPT_OSS), repeats=2)

    results = run(tmp_path, plan, {"google": FakeProvider("google"), "groq": FakeProvider("groq")})

    assert len(results) == plan.run_count(task_file(tmp_path)) == 8
    assert [(r.repeat, r.task_id, str(r.target)) for r in results[:4]] == [
        (1, "say-yes", "google/gemini-3.1-flash-lite"),
        (1, "say-yes", "groq/openai/gpt-oss-20b"),
        (1, "say-no", "google/gemini-3.1-flash-lite"),
        (1, "say-no", "groq/openai/gpt-oss-20b"),
    ]
    assert {r.status for r in results if r.task_id == "say-yes"} == {"passed"}
    assert {r.status for r in results if r.task_id == "say-no"} == {"failed"}
    assert all(len(r.recording.calls) == 1 and r.cost_usd for r in results)
    assert len({r.run_id for r in results}) == 8


def test_each_provider_stays_within_its_concurrency_limit(tmp_path: Path) -> None:
    google, groq = FakeProvider("google"), FakeProvider("groq")
    plan = RunPlan(targets=(FLASH_LITE, GPT_OSS), repeats=3, concurrency={"google": 2, "groq": 1})

    run(tmp_path, plan, {"google": google, "groq": groq})

    assert (google.most_active, groq.most_active) == (2, 1)


def test_an_agent_crash_is_an_error_and_keeps_the_calls_made(tmp_path: Path) -> None:
    async def crashing_agent(task_input: str, ctx: AgentContext) -> str | None:
        await ctx.chat([{"role": "user", "content": task_input}])
        raise KeyError("oops")

    results = run(
        tmp_path,
        RunPlan(targets=(FLASH_LITE,), repeats=1),
        {"google": FakeProvider("google")},
        crashing_agent,
    )

    assert {r.status for r in results} == {"error"}
    assert results[0].error == "KeyError: 'oops'"
    assert len(results[0].recording.calls) == 1 and results[0].cost_usd


def test_a_provider_that_keeps_rate_limiting_is_skipped_for_the_rest(tmp_path: Path) -> None:
    limited = FakeProvider("groq", fail=ProviderCallError("daily limit", status=429))
    plan = RunPlan(targets=(GPT_OSS, FLASH_LITE), repeats=2)

    results = run(tmp_path, plan, {"groq": limited, "google": FakeProvider("google")})

    groq = [r.status for r in results if r.target == GPT_OSS]
    assert groq == ["error", "skipped", "skipped", "skipped"]
    assert limited.calls == 1
    assert {r.status for r in results if r.target == FLASH_LITE} == {"passed", "failed"}


def test_runs_stop_starting_once_the_spend_cap_is_reached(tmp_path: Path) -> None:
    plan = RunPlan(targets=(FLASH_LITE,), repeats=3, max_cost_usd=0.001, concurrency={"google": 1})

    results = run(tmp_path, plan, {"google": FakeProvider("google")})

    # each run costs $0.0004: after 3 runs ($0.0012) the rest are skipped
    assert [r.status != "skipped" for r in results] == [True, True, True, False, False, False]
    assert results[-1].error is not None and "spend cap of $0.001" in results[-1].error


def test_a_missing_provider_client_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No client for provider"):
        run(tmp_path, RunPlan(targets=(GPT_OSS,)), {"google": FakeProvider("google")})


def test_targets_are_read_from_provider_slash_model() -> None:
    assert Target.parse("groq/openai/gpt-oss-20b") == GPT_OSS
    with pytest.raises(ValueError, match="should be 'provider/model'"):
        Target.parse("gemini-3.1-flash-lite")


def test_the_same_model_twice_is_rejected() -> None:
    with pytest.raises(ValueError, match="more than once"):
        RunPlan(targets=(GPT_OSS, GPT_OSS))


# --- loading an agent -----------------------------------------------------------------


def test_the_example_agent_loads_by_file_and_name() -> None:
    example = Path(__file__).resolve().parent.parent / "examples" / "support_bot" / "agent.py"

    assert load_agent(f"{example}:naive_agent").__name__ == "naive_agent"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("agent.py", "should be 'file.py:function'"),
        ("missing.py:agent", "Agent file not found"),
        ("{tmp}/sync.py:agent", "no async function 'agent'"),
        ("{tmp}/sync.py:nope", "no async function 'nope'"),
    ],
)
def test_bad_agent_specs_explain_the_problem(tmp_path: Path, spec: str, message: str) -> None:
    (tmp_path / "sync.py").write_text(
        "def agent(task_input, ctx):\n    return 'x'\n", encoding="utf-8"
    )

    with pytest.raises(AgentLoadError, match=message):
        load_agent(spec.format(tmp=tmp_path))


class OneModelLimited(FakeProvider):
    """A provider where only one model has run out of its daily quota."""

    def __init__(self, limited_model: str) -> None:
        super().__init__("google")
        self.limited_model = limited_model

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> CallRecord:
        if model == self.limited_model:
            raise ProviderCallError("daily limit", status=429)
        return await super().chat(model, messages, tools=tools, **params)


def test_a_rate_limited_model_does_not_stop_other_models_of_the_same_provider(
    tmp_path: Path,
) -> None:
    flash = Target(provider="google", model="gemini-3.8-flash")
    plan = RunPlan(targets=(flash, FLASH_LITE), repeats=2, concurrency={"google": 1})

    results = run(tmp_path, plan, {"google": OneModelLimited("gemini-3.8-flash")})

    assert [r.status for r in results if r.target == flash] == [
        "error",
        "skipped",
        "skipped",
        "skipped",
    ]
    assert {r.status for r in results if r.target == FLASH_LITE} == {"passed", "failed"}
