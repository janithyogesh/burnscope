"""A short terminal summary of a report, with Rich."""

from rich.console import Console, Group, RenderableType
from rich.table import Column, Table
from rich.text import Text

from burnscope.report.data import Comparison, LabelReport, ReportData


def money(value: float | None, digits: int = 4) -> str:
    """'$0.0024', or '-' when there is no value."""
    return "-" if value is None else f"${value:.{digits}f}"


def model_column() -> Column:
    """The 'model' column. Model names are never cut short or wrapped: in a narrow
    terminal the other columns wrap their headers instead."""
    return Column("model", no_wrap=True)


def percent(value: float) -> str:
    """'67%'."""
    return f"{value:.0%}"


def render(report: ReportData) -> RenderableType:
    """The whole summary."""
    parts: list[RenderableType] = [
        Text(f"burnscope report: costs are {report.price_basis} prices.", style="bold")
    ]
    if report.comparison is not None:
        parts.append(_comparison(report.comparison))
    for group in report.labels:
        parts.extend(_label(group))
    return Group(*parts)


def print_report(report: ReportData, console: Console | None = None) -> None:
    """Print the summary to the terminal."""
    (console or Console(width=140)).print(render(report))


def _comparison(comparison: Comparison) -> Table:
    table = Table(
        model_column(),
        f"success {comparison.before}",
        f"success {comparison.after}",
        f"per success {comparison.before}",
        f"per success {comparison.after}",
        Column("change", no_wrap=True),
        title=f"{comparison.before} vs {comparison.after}",
        title_justify="left",
    )
    for change in comparison.changes:
        ratio = change.cost_per_success_ratio
        table.add_row(
            str(change.target),
            percent(change.before.success_rate),
            percent(change.after.success_rate),
            money(change.before.cost_per_success),
            money(change.after.cost_per_success),
            "-"
            if ratio is None
            else f"{ratio:.1f}x cheaper"
            if ratio >= 1
            else f"{1 / ratio:.1f}x dearer",
        )
    return table


def _label(group: LabelReport) -> list[RenderableType]:
    table = Table(
        model_column(),
        "runs",
        "success",
        "per success",
        "p50 / p90 per run",
        "cached input",
        title=f"{group.label}: {len(group.tasks)} tasks"
        + (f", {group.skipped} skipped" if group.skipped else ""),
        title_justify="left",
    )
    for m in group.metrics:
        table.add_row(
            str(m.target),
            str(m.runs),
            percent(m.success_rate),
            money(m.cost_per_success),
            f"{money(m.p50_cost)} / {money(m.p90_cost)}",
            percent(m.cache_hit_share),
        )
    parts: list[RenderableType] = [table]
    if not group.findings:
        parts.append(Text(f"No waste found in {group.label}.", style="green"))
    for rank, finding in enumerate(group.findings, start=1):
        lines = Text()
        lines.append(f"{rank}. {finding.title} ", style="bold yellow")
        lines.append(f"({finding.target}): save about {percent(finding.share_of_cost)} ")
        lines.append(f"({money(finding.estimated_saving_usd, 5)} over these runs)\n")
        for evidence in finding.evidence:
            lines.append(f"   - {evidence}\n")
        lines.append(f"   Fix: {finding.fix}", style="cyan")
        parts.append(lines)
    return parts
