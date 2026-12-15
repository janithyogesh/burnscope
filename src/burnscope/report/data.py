"""Everything a report shows, gathered from stored runs into one structure.

Runs are grouped by session label ("naive", "fixed", ...). With two labels, the report
also compares them model by model: the first label is "before", the second "after".
"""

from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict

from burnscope.analysis.findings import Finding, detect_all
from burnscope.analysis.metrics import ModelMetrics, completed, model_metrics
from burnscope.pricing import PricingTable
from burnscope.runner import RunResult, Target
from burnscope.store import RunStore

UNLABELLED = "all runs"


class RunPoint(BaseModel):
    """One run, as a dot on the cost chart."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    task_id: str
    target: Target
    status: str
    cost_usd: float
    calls: int


class LabelReport(BaseModel):
    """The metrics and findings of every run with one label."""

    model_config = ConfigDict(frozen=True)

    label: str
    metrics: tuple[ModelMetrics, ...]
    findings: tuple[Finding, ...]
    runs: tuple[RunPoint, ...]
    skipped: int
    tasks: tuple[str, ...]


class ModelChange(BaseModel):
    """One model, before vs. after."""

    model_config = ConfigDict(frozen=True)

    target: Target
    before: ModelMetrics
    after: ModelMetrics

    @property
    def cost_per_success_ratio(self) -> float | None:
        """How many times cheaper per success 'after' is (2.0 = half the cost)."""
        b, a = self.before.cost_per_success, self.after.cost_per_success
        return b / a if b and a else None


class Comparison(BaseModel):
    """Two labels compared model by model."""

    model_config = ConfigDict(frozen=True)

    before: str
    after: str
    changes: tuple[ModelChange, ...]


class ReportData(BaseModel):
    """Everything in a report."""

    model_config = ConfigDict(frozen=True)

    generated_at: AwareDatetime
    source: str
    price_basis: str
    labels: tuple[LabelReport, ...]
    comparison: Comparison | None


def label_report(label: str, results: Sequence[RunResult], pricing: PricingTable) -> LabelReport:
    """Metrics, findings and per-run points for one group of runs."""
    runs = completed(results)
    return LabelReport(
        label=label,
        metrics=tuple(model_metrics(runs, pricing)),
        findings=tuple(detect_all(runs, pricing)),
        runs=tuple(
            RunPoint(
                run_id=r.run_id,
                task_id=r.task_id,
                target=r.target,
                status=r.status,
                cost_usd=r.cost_usd,
                calls=len(r.recording.calls),
            )
            for r in runs
            if r.cost_usd is not None
        ),
        skipped=len(results) - len(runs),
        tasks=tuple(dict.fromkeys(r.task_id for r in results)),
    )


def compare(before: LabelReport, after: LabelReport) -> Comparison:
    """Pair up the models both labels ran, keeping only models with completed runs."""
    after_by_target = {m.target: m for m in after.metrics}
    changes = tuple(
        ModelChange(target=m.target, before=m, after=after_by_target[m.target])
        for m in before.metrics
        if m.target in after_by_target and m.runs and after_by_target[m.target].runs
    )
    return Comparison(before=before.label, after=after.label, changes=changes)


def build_report(
    store: RunStore,
    pricing: PricingTable,
    *,
    labels: Sequence[str] | None = None,
    source: str = "",
    generated_at: datetime | None = None,
) -> ReportData:
    """Build the report for the given labels (default: every label in the store).

    A store without labelled sessions is reported as a single group.
    """
    chosen = list(labels) if labels else store.labels()
    if chosen:
        groups = [label_report(label, store.load_label(label), pricing) for label in chosen]
    else:
        everything = store.load_runs([s.id for s in store.sessions()])
        groups = [label_report(UNLABELLED, everything, pricing)]
    comparison = compare(groups[0], groups[1]) if len(groups) == 2 else None
    return ReportData(
        generated_at=generated_at or datetime.now(UTC),
        source=source,
        price_basis=pricing.price_basis,
        labels=tuple(groups),
        comparison=comparison,
    )
