"""Detector: calls that stopped at the output token limit (`finish_reason: length`).

Reasoning models spend output tokens thinking before they answer, so a low
`max_tokens` can cut a call off before any answer. If that run then failed, all of
its cost bought nothing; if it still passed, the cut-off calls were wasted.
"""

from collections.abc import Sequence

from burnscope.analysis.detectors._common import dollars, plural, runs_by_target, runs_cost, share
from burnscope.analysis.findings import Finding
from burnscope.pricing import PricingTable
from burnscope.runner import RunResult

FIX = (
    "Raise max_tokens so the model has room to reason and still answer, or lower "
    "reasoning_effort. Treat finish_reason 'length' as a failed step the agent should "
    "handle, not as an answer."
)


def detect_output_limit_hits(results: Sequence[RunResult], pricing: PricingTable) -> list[Finding]:
    """Find calls cut off by the output limit, and the runs they spoiled."""
    findings = []
    for target, runs in runs_by_target(results):
        hit_runs = []
        hits = []
        saving = 0.0
        for run in runs:
            cut = [c for c in run.recording.calls if c.finish_reason == "length"]
            if not cut:
                continue
            hit_runs.append(run)
            hits.extend(cut)
            if run.status == "passed":
                saving += sum(dollars(c, pricing) for c in cut)
            else:
                saving += run.cost_usd or 0.0
        if not hits:
            continue

        failed = sum(r.status != "passed" for r in hit_runs)
        limits = sorted({str(c.request_params.get("max_tokens", "not set")) for c in hits})
        example = max(hits, key=lambda c: c.usage.reasoning)
        used = example.usage.output + example.usage.reasoning
        total = runs_cost(runs)
        findings.append(
            Finding(
                detector="output-limit",
                title="Calls hit the output token limit",
                target=target,
                evidence=(
                    f"{plural(len(hits), 'call')} in {plural(len(hit_runs), 'run')} stopped "
                    f"with finish_reason 'length' (max_tokens: {', '.join(limits)}).",
                    f"Example: {used} tokens used, {example.usage.reasoning} of them "
                    f"reasoning and {example.usage.output} visible output.",
                    f"{plural(failed, 'run')} with a cut-off call failed its check.",
                ),
                fix=FIX,
                affected_runs=len(hit_runs),
                total_runs=len(runs),
                estimated_saving_usd=saving,
                share_of_cost=share(saving, total),
                saving_note=(
                    "The whole cost of failed runs with a cut-off call, plus the cut-off "
                    "calls of runs that still passed."
                ),
                example_run_ids=tuple(r.run_id for r in hit_runs[:5]),
            )
        )
    return findings
