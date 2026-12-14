"""Tests for metrics and waste detectors, on hand-made runs with known answers."""

from datetime import UTC, datetime
from typing import Any

import pytest

from burnscope.analysis.detectors import (
    detect_cache_misses,
    detect_output_limit_hits,
    detect_repeated_tool_calls,
)
from burnscope.analysis.findings import detect_all
from burnscope.analysis.metrics import model_metrics
from burnscope.costs import run_cost
from burnscope.data import load_default_pricing
from burnscope.models import TokenUsage, ToolCall
from burnscope.recorder import CallRecord, RunRecording
from burnscope.runner import RunResult, RunStatus, Target

PRICING = load_default_pricing()
LITE = Target(provider="google", model="gemini-3.1-flash-lite")
GROQ = Target(provider="groq", model="openai/gpt-oss-20b")
DAY = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
HANDBOOK = "You are the help assistant. " + "Policy text. " * 400


def call(
    target: Target = LITE,
    *,
    prompt: int = 5000,
    cached: int = 0,
    output: int = 20,
    reasoning: int = 0,
    tools: tuple[tuple[str, str], ...] = (),
    finish: str | None = None,
    system: str = HANDBOOK,
    max_tokens: int = 350,
) -> CallRecord:
    return CallRecord(
        provider=target.provider,
        requested_model=target.model,
        reported_model=target.model,
        started_at=DAY,
        latency_s=1.0,
        usage=TokenUsage(
            uncached_input=prompt - cached, cached_input=cached, output=output, reasoning=reasoning
        ),
        raw_usage={},
        finish_reason=finish or ("tool_calls" if tools else "stop"),
        content=None if tools else "answer",
        tool_calls=tuple(
            ToolCall(id=f"c{i}", name=n, arguments=a) for i, (n, a) in enumerate(tools)
        ),
        response_message={"role": "assistant"},
        request_messages=({"role": "system", "content": system}, {"role": "user", "content": "q"}),
        request_params={"max_tokens": max_tokens},
    )


def run(
    *calls: CallRecord, status: RunStatus = "passed", target: Target = LITE, run_id: str = "r"
) -> RunResult:
    recording = RunRecording(calls=list(calls))
    return RunResult(
        run_id=run_id,
        task_id="t",
        target=target,
        repeat=1,
        status=status,
        started_at=DAY,
        cost_usd=run_cost(recording, PRICING) if status != "skipped" else None,
        recording=recording,
    )


def stamped(second: int, **kwargs: Any) -> CallRecord:
    """A call whose prompt starts with a timestamp, like the naive example agent."""
    return call(
        system=f"Current date and time: 2026-12-14 09:00:{second:02d} UTC.\n" + HANDBOOK, **kwargs
    )


# --- metrics --------------------------------------------------------------------------


def test_cost_per_success_includes_the_cost_of_failed_runs() -> None:
    runs = [run(call()), run(call(), call(), status="failed"), run(status="skipped")]

    (m,) = model_metrics(runs, PRICING)

    one_call = run_cost(RunRecording(calls=[call()]), PRICING) or 0
    assert (m.runs, m.passed, m.calls) == (2, 1, 3)  # the skipped run is left out
    assert m.total_cost == pytest.approx(3 * one_call)
    assert m.cost_per_success == pytest.approx(3 * one_call)
    assert m.success_rate == 0.5


def test_cost_spread_and_token_breakdown() -> None:
    runs = [run(*[call()] * n) for n in (1, 1, 1, 4)]

    (m,) = model_metrics(runs, PRICING)

    one = run_cost(RunRecording(calls=[call()]), PRICING) or 0
    assert m.p50_cost == pytest.approx(one)
    assert m.p90_cost == pytest.approx(one * 3.1)  # between the 3rd (1x) and 4th (4x) run
    assert m.tokens == TokenUsage(uncached_input=35000, output=140)
    assert m.token_costs.total == pytest.approx(m.total_cost or 0)


def test_no_successes_means_no_cost_per_success() -> None:
    (m,) = model_metrics([run(call(), status="failed")], PRICING)

    assert m.cost_per_success is None


# --- repeated tool calls -----------------------------------------------------------


def test_identical_tool_calls_in_a_run_are_found_and_their_calls_priced() -> None:
    lookup = ("lookup_order", '{"order_id": "1093"}')
    same_lookup = ("lookup_order", '{ "order_id":"1093" }')  # same arguments, other spacing
    waste = run(call(tools=(lookup,)), call(tools=(same_lookup,)), call(tools=(lookup,)), call())

    (finding,) = detect_repeated_tool_calls([waste, run(call())], PRICING)

    one = run_cost(RunRecording(calls=[call(tools=(lookup,))]), PRICING) or 0
    assert finding.affected_runs == 1 and finding.total_runs == 2
    assert finding.estimated_saving_usd == pytest.approx(2 * one)
    assert 'lookup_order({"order_id": "1093"}) was called 3 times' in finding.evidence[1]


def test_different_arguments_are_not_repeats() -> None:
    fine = run(
        call(tools=(("lookup_order", '{"order_id": "1"}'),)),
        call(tools=(("lookup_order", '{"order_id": "2"}'),)),
    )

    assert detect_repeated_tool_calls([fine], PRICING) == []


def test_a_call_with_one_new_tool_request_is_not_counted_as_waste() -> None:
    a, b = ("search_help", '{"query": "returns"}'), ("lookup_order", '{"order_id": "1"}')
    mixed = run(call(tools=(a,)), call(tools=(a, b)))

    (finding,) = detect_repeated_tool_calls([mixed], PRICING)

    assert finding.estimated_saving_usd == 0


# --- output limit -----------------------------------------------------------------


def test_a_failed_run_with_a_cut_off_call_wastes_its_whole_cost() -> None:
    cut = call(finish="length", output=13, reasoning=332)
    failed = run(call(tools=(("x", "{}"),)), cut, status="failed")

    (finding,) = detect_output_limit_hits([failed, run(call())], PRICING)

    assert finding.estimated_saving_usd == pytest.approx(failed.cost_usd or 0)
    assert "max_tokens: 350" in finding.evidence[0]
    assert "345 tokens used, 332 of them reasoning" in finding.evidence[1]


def test_a_passed_run_wastes_only_its_cut_off_calls() -> None:
    cut = call(finish="length", output=10, reasoning=340)
    passed = run(cut, call())

    (finding,) = detect_output_limit_hits([passed], PRICING)

    assert finding.estimated_saving_usd == pytest.approx(
        run_cost(RunRecording(calls=[cut]), PRICING) or 0
    )


def test_no_cut_off_calls_no_finding() -> None:
    assert detect_output_limit_hits([run(call(), call())], PRICING) == []


# --- cache misses -----------------------------------------------------------------


def test_a_timestamp_at_the_start_of_the_prompt_is_found() -> None:
    runs = [
        run(stamped(1), stamped(3), stamped(5), run_id="a"),
        run(stamped(9), stamped(11), run_id="b"),
    ]

    (finding,) = detect_cache_misses(runs, PRICING)

    assert finding.affected_runs == 2
    assert "Only 0% of prompt tokens" in finding.evidence[0]
    assert "In 3 of 3 pairs" in finding.evidence[1]
    assert 'started: "Current date and time: 2026-12-14 09:00:01 UTC.' in finding.evidence[2]
    assert "an assumption" in finding.saving_note
    # 3 affected calls x 5,000 tokens x 50% x ($0.25 - $0.025) per million
    assert finding.estimated_saving_usd == pytest.approx(3 * 2500 * 0.225 / 1e6)


def test_the_cache_share_comes_from_calls_that_did_hit_the_cache() -> None:
    runs = [run(stamped(1), stamped(3)), run(call(), call(cached=2000))]

    (finding,) = detect_cache_misses(runs, PRICING)

    assert "40% of its prompt" in finding.saving_note
    assert "median share in this model's calls that did get cache hits (1)" in finding.saving_note


def test_a_stable_prompt_start_is_not_reported_even_without_cache_hits() -> None:
    # Like Groq in our measurements: the prompt start is fixed but nothing gets cached.
    runs = [run(call(GROQ), call(GROQ), target=GROQ)]

    assert detect_cache_misses(runs, PRICING) == []


def test_good_cache_use_or_short_prompts_are_not_reported() -> None:
    cached = [run(stamped(1, cached=4000), stamped(2, cached=4000))]
    short = [run(stamped(1, prompt=500), stamped(2, prompt=500))]

    assert detect_cache_misses(cached, PRICING) == []
    assert detect_cache_misses(short, PRICING) == []


# --- all detectors ------------------------------------------------------------------


def test_detect_all_ranks_findings_by_saving() -> None:
    lookup = ("lookup_order", '{"order_id": "1093"}')
    runs = [
        run(
            stamped(1, tools=(lookup,)),
            stamped(2, tools=(lookup,)),
            stamped(3, tools=(lookup,)),
            status="failed",
        ),
        run(stamped(4), stamped(5, finish="length", reasoning=340), status="failed"),
    ]

    findings = detect_all(runs, PRICING)

    assert {f.detector for f in findings} == {"cache-miss", "repeated-tool-call", "output-limit"}
    savings = [f.estimated_saving_usd for f in findings]
    assert savings == sorted(savings, reverse=True)
