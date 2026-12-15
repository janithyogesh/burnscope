"""Per-model metrics over stored runs: success, cost per success, cost spread, tokens.

Skipped runs (never started) are left out. Failed and errored runs count: their cost is
part of what each success really costs.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from burnscope.analysis.stats import percentile
from burnscope.costs import call_cost
from burnscope.models import TokenUsage
from burnscope.pricing import CostBreakdown, PricingTable
from burnscope.runner import RunResult, Target


class ModelMetrics(BaseModel):
    """What one model's runs achieved and cost."""

    model_config = ConfigDict(frozen=True)

    target: Target
    runs: int
    passed: int
    errors: int
    total_cost: float | None
    """Sum of priced runs' list-price cost; None if no run could be priced."""
    cost_per_success: float | None
    """Total cost of all runs divided by successes; None without successes or prices."""
    p50_cost: float | None
    p90_cost: float | None
    calls: int
    tokens: TokenUsage
    token_costs: CostBreakdown
    unpriced_runs: int = 0

    @property
    def success_rate(self) -> float:
        """Share of completed runs that passed their check."""
        return self.passed / self.runs if self.runs else 0.0

    @property
    def cache_hit_share(self) -> float:
        """Share of prompt tokens served from the provider's cache."""
        prompt = self.tokens.cached_input + self.tokens.uncached_input
        return self.tokens.cached_input / prompt if prompt else 0.0


def sum_usage(usages: Sequence[TokenUsage]) -> TokenUsage:
    """Add token counts kind by kind."""
    return TokenUsage(
        uncached_input=sum(u.uncached_input for u in usages),
        cached_input=sum(u.cached_input for u in usages),
        cache_write=sum(u.cache_write for u in usages),
        output=sum(u.output for u in usages),
        reasoning=sum(u.reasoning for u in usages),
    )


def _sum_costs(costs: Sequence[CostBreakdown]) -> CostBreakdown:
    return CostBreakdown(
        uncached_input=sum(c.uncached_input for c in costs),
        cached_input=sum(c.cached_input for c in costs),
        cache_write=sum(c.cache_write for c in costs),
        output=sum(c.output for c in costs),
        reasoning=sum(c.reasoning for c in costs),
    )


def completed(results: Sequence[RunResult]) -> list[RunResult]:
    """Runs that actually reached the model.

    Skipped runs are left out, and so are runs that errored before any model call
    (e.g. the provider's daily limit was already used up): they say nothing about the
    agent and cost nothing.
    """
    return [
        r
        for r in results
        if r.status != "skipped" and not (r.status == "error" and not r.recording.calls)
    ]


def targets_in(results: Sequence[RunResult]) -> list[Target]:
    """The models in these runs, in first-seen order."""
    return list(dict.fromkeys(r.target for r in results))


def model_metrics(results: Sequence[RunResult], pricing: PricingTable) -> list[ModelMetrics]:
    """Metrics for each model in `results`, in first-seen order."""
    runs = completed(results)
    return [
        _metrics(target, [r for r in runs if r.target == target], pricing)
        for target in targets_in(runs)
    ]


def _metrics(target: Target, runs: list[RunResult], pricing: PricingTable) -> ModelMetrics:
    calls = [call for run in runs for call in run.recording.calls]
    breakdowns = [b for c in calls if (b := call_cost(c, pricing).breakdown) is not None]
    costs = [r.cost_usd for r in runs if r.cost_usd is not None]
    passed = sum(r.status == "passed" for r in runs)
    total = sum(costs) if costs else None
    per_success = None
    if total is not None and passed and len(costs) == len(runs):
        per_success = total / passed
    return ModelMetrics(
        target=target,
        runs=len(runs),
        passed=passed,
        errors=sum(r.status == "error" for r in runs),
        total_cost=total,
        cost_per_success=per_success,
        p50_cost=percentile(costs, 0.5) if costs else None,
        p90_cost=percentile(costs, 0.9) if costs else None,
        calls=len(calls),
        tokens=sum_usage([c.usage for c in calls]),
        token_costs=_sum_costs(breakdowns),
        unpriced_runs=len(runs) - len(costs),
    )
