"""Helpers shared by the detectors."""

from collections.abc import Sequence

from burnscope.analysis.metrics import completed, targets_in
from burnscope.costs import call_cost
from burnscope.pricing import PricingTable
from burnscope.recorder import CallRecord
from burnscope.runner import RunResult, Target


def runs_by_target(results: Sequence[RunResult]) -> list[tuple[Target, list[RunResult]]]:
    """Completed runs grouped by model, in first-seen order."""
    runs = completed(results)
    return [(t, [r for r in runs if r.target == t]) for t in targets_in(runs)]


def dollars(call: CallRecord, pricing: PricingTable) -> float:
    """A call's list-price cost; 0 for a model without a price."""
    breakdown = call_cost(call, pricing).breakdown
    return 0.0 if breakdown is None else breakdown.total


def runs_cost(runs: Sequence[RunResult]) -> float:
    """Total cost of priced runs."""
    return sum(r.cost_usd or 0.0 for r in runs)


def share(part: float, whole: float) -> float:
    """part / whole, or 0 when whole is 0."""
    return part / whole if whole > 0 else 0.0


def plural(n: int, word: str) -> str:
    """'1 run', '3 runs'."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
