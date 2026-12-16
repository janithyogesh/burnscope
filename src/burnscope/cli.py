"""Command-line interface for burnscope."""

import asyncio
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from burnscope import __version__
from burnscope.agent import load_agent
from burnscope.api_keys import MissingApiKeyError, load_api_key
from burnscope.data import load_default_pricing
from burnscope.pricing import ModelEntry, PricePeriod, PricingError, PricingTable, load_pricing
from burnscope.providers.openai_compat import ChatClient
from burnscope.providers.registry import get_provider
from burnscope.report.data import build_report
from burnscope.report.html import write_html
from burnscope.report.terminal import model_column, print_report
from burnscope.runner import RunPlan, RunResult, Target, run_all
from burnscope.store import DEFAULT_DB, RunStore
from burnscope.tasks import load_tasks

STALE_AFTER_DAYS = 30  # warn when a price was last checked longer ago than this
UPCOMING_WITHIN_DAYS = 60  # warn about price changes this close to the chosen date

app = typer.Typer(
    name="burnscope",
    help="Find where your AI agent burns money, and how to fix it.",
    no_args_is_help=True,
)


def _console(piped_width: int = 140) -> Console:
    """A console as wide as the terminal (or $COLUMNS).

    When the output is piped to a file and $COLUMNS is not set, there is no width to
    follow, so use a wide fixed one instead of Rich's default of 80, which would wrap
    the tables.
    """
    if os.environ.get("COLUMNS") or sys.stdout.isatty():
        return Console()
    return Console(width=piped_width)


def _version_callback(value: bool) -> None:
    """Print the installed version and exit when --version is passed."""
    if value:
        typer.echo(f"burnscope {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the burnscope version and exit.",
        ),
    ] = False,
) -> None:
    """Find where your AI agent burns money, and how to fix it."""


@app.command()
def pricing(
    on: Annotated[
        datetime | None,
        typer.Option(formats=["%Y-%m-%d"], help="Show prices on this date. Default: today (UTC)."),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option(help="Pricing file to show. Default: the one bundled with burnscope."),
    ] = None,
) -> None:
    """List model prices and warn about stale, unverified or soon-changing prices."""
    today = datetime.now(UTC).date()
    day = today if on is None else on.date()
    try:
        table = load_default_pricing() if file is None else load_pricing(file)
    except PricingError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from None

    console = _console()
    console.print(f"Prices on {day} in USD per million tokens ({table.price_basis}).")
    console.print(_price_table(table, day, today))
    warnings = _warnings(table, day, today)
    for warning in warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    if not warnings:
        console.print("No warnings.")


@app.command()
def run(
    tasks: Annotated[Path, typer.Argument(help="Task file (YAML).")],
    agent: Annotated[str, typer.Option(help="The agent, as 'path/to/agent.py:function'.")],
    model: Annotated[
        list[str],
        typer.Option(help="Model to run on, as 'provider/model'. Repeat for several."),
    ],
    repeats: Annotated[int, typer.Option(min=1, help="Runs per task and model.")] = 2,
    max_cost: Annotated[
        float | None,
        typer.Option(help="Stop starting runs once they'd cost this much (USD, list price)."),
    ] = None,
    env_file: Annotated[Path, typer.Option(help="File with API keys.")] = Path(".env"),
    db: Annotated[Path, typer.Option(help="SQLite file the runs are saved to.")] = DEFAULT_DB,
    label: Annotated[
        str | None,
        typer.Option(help="Name for this set of runs, e.g. 'naive' or 'fixed'."),
    ] = None,
) -> None:
    """Run an agent on a task file, several times, on one or more models."""
    console = _console()
    try:
        task_file = load_tasks(tasks)
        agent_fn = load_agent(agent)
        plan = RunPlan(
            targets=tuple(Target.parse(m) for m in model), repeats=repeats, max_cost_usd=max_cost
        )
        backends = {
            provider: ChatClient(
                get_provider(provider), load_api_key(get_provider(provider), env_file)
            )
            for provider in sorted({t.provider for t in plan.targets})
        }
        table = load_default_pricing()
    except (ValueError, MissingApiKeyError) as error:
        # TaskFileError, AgentLoadError, UnknownProviderError and bad plans are ValueErrors.
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from None

    total = plan.run_count(task_file)
    console.print(
        f"Running {agent} on {len(task_file.tasks)} tasks x {repeats} repeats x "
        f"{len(plan.targets)} models = {total} runs. Costs are paid-tier list prices."
    )
    store = RunStore(db)
    session_id = store.new_session(
        task_set=task_file.name, task_file=tasks, agent=agent, plan=plan, label=label
    )
    console.print(f"Saving to {db} (session {session_id}, label {label or '-'}).")
    first_cost: dict[Target, float] = {}
    done = 0

    def progress(result: RunResult) -> None:
        nonlocal done
        done += 1
        store.save_run(session_id, result)
        cost = "-" if result.cost_usd is None else f"${result.cost_usd:.5f}"
        why = result.error if result.error else (result.check.reason if result.check else "")
        console.print(
            f"[{done}/{total}] {result.status.upper():7} {result.task_id:18} "
            f"{result.target!s:32} #{result.repeat}  {len(result.recording.calls)} calls  "
            f"{cost:>10}  {result.duration_s:5.1f}s  {why}",
            markup=False,
            highlight=False,
        )
        if result.cost_usd is not None and result.target not in first_cost:
            first_cost[result.target] = result.cost_usd
            runs = total // len(plan.targets)
            console.print(
                f"    estimate for all {runs} runs on {result.target}: "
                f"about ${result.cost_usd * runs:.4f}",
                markup=False,
                highlight=False,
            )

    try:
        results = asyncio.run(
            run_all(agent_fn, task_file, plan, backends, table, on_result=progress)
        )
    finally:
        store.close()
    console.print(_run_summary(results, plan))


@app.command()
def report(
    db: Annotated[Path, typer.Option(help="SQLite file with saved runs.")] = DEFAULT_DB,
    label: Annotated[
        list[str] | None,
        typer.Option(help="Label to report on; give two to compare (before, then after)."),
    ] = None,
    out: Annotated[Path, typer.Option(help="HTML file to write.")] = Path("burnscope-report.html"),
) -> None:
    """Summarise saved runs in the terminal and write an HTML report with ranked fixes."""
    if not db.is_file():
        typer.echo(f"Error: no database at {db}. Run `burnscope run` first.", err=True)
        raise typer.Exit(1)
    with RunStore(db) as store:
        unknown = sorted(set(label or ()) - set(store.labels()))
        if unknown:
            known = ", ".join(store.labels()) or "none"
            typer.echo(
                f"Error: no runs with label {', '.join(unknown)} (labels: {known}).", err=True
            )
            raise typer.Exit(1)
        data = build_report(store, load_default_pricing(), labels=label, source=str(db))
    console = _console()
    print_report(data, console)
    write_html(data, out)
    console.print(f"\nHTML report: {out}", markup=False, highlight=False)


@app.command()
def sessions(
    db: Annotated[Path, typer.Option(help="SQLite file with saved runs.")] = DEFAULT_DB,
) -> None:
    """List the saved sessions (one per `burnscope run`)."""
    if not db.is_file():
        typer.echo(f"Error: no database at {db}. Run `burnscope run` first.", err=True)
        raise typer.Exit(1)
    with RunStore(db) as store:
        rows = Table("session", "created (UTC)", "label", "tasks", "agent", "models", "runs")
        for s in store.sessions():
            rows.add_row(
                s.id,
                s.created_at.strftime("%Y-%m-%d %H:%M"),
                s.label or "-",
                s.task_set,
                s.agent,
                ", ".join(str(t) for t in s.plan.targets),
                str(s.run_count),
            )
    _console(160).print(rows)


def _run_summary(results: list[RunResult], plan: RunPlan) -> Table:
    summary = Table(
        model_column(), "runs", "passed", "failed", "errors", "skipped", "cost (list price)"
    )
    for target in plan.targets:
        mine = [r for r in results if r.target == target]
        costs = [r.cost_usd for r in mine if r.cost_usd is not None]
        counts = {
            s: sum(r.status == s for r in mine) for s in ("passed", "failed", "error", "skipped")
        }
        summary.add_row(
            str(target),
            str(len(mine)),
            *(str(counts[s]) for s in ("passed", "failed", "error", "skipped")),
            f"${sum(costs):.5f}" if costs else "-",
        )
    return summary


def _price_table(table: PricingTable, day: date, today: date) -> Table:
    rows = Table(model_column(), "input", "cached input", "output", "basis", "checked", "notes")
    for provider, models in table.providers.items():
        for name, entry in models.models.items():
            label = f"{provider}/{name}"
            if entry.unpriced is not None:
                rows.add_row(label, "-", "-", "-", "unpriced", "-", entry.unpriced)
                continue
            try:
                price = table.price_for(provider, name, on=day)
            except PricingError as error:
                rows.add_row(label, "-", "-", "-", "-", "-", str(error))
                continue
            period = price.period
            rows.add_row(
                label,
                _dollars(period.input),
                _dollars(period.effective_cached_input),
                _dollars(period.output),
                price.label,
                str(price.checked),
                "; ".join(_notes(_lender(table, provider, name), day, today)),
            )
    return rows


def _warnings(table: PricingTable, day: date, today: date) -> list[str]:
    stale = table.stale(today, max_age_days=STALE_AFTER_DAYS)
    unverified = table.unverified()
    changing = [
        f"{provider}/{name}"
        for provider, models in table.providers.items()
        for name, entry in models.models.items()
        if entry.prices is not None and _upcoming(entry, day)
    ]
    warnings = []
    if stale:
        warnings.append(
            f"price not checked in the last {STALE_AFTER_DAYS} days: {', '.join(stale)}. "
            "Re-check the source pages and update 'checked'."
        )
    if unverified:
        warnings.append(f"price could not be verified: {', '.join(unverified)}.")
    if changing:
        warnings.append(
            f"price changes within {UPCOMING_WITHIN_DAYS} days: {', '.join(changing)}. "
            "Runs are priced by the UTC date they started."
        )
    return warnings


def _lender(table: PricingTable, provider: str, model: str) -> ModelEntry:
    """The entry that holds the model's prices: itself, or the model it borrows from."""
    entry = table.providers[provider].models[model]
    ref = entry.borrowed_from
    return entry if ref is None else table.providers[ref.provider].models[ref.model]


def _notes(entry: ModelEntry, day: date, today: date) -> list[str]:
    notes = []
    for period in _upcoming(entry, day):
        notes.append(
            f"from {period.effective_from}: {_dollars(period.input)} in, "
            f"{_dollars(period.output)} out"
        )
    if entry.checked is not None and (today - entry.checked).days > STALE_AFTER_DAYS:
        notes.append(f"stale: checked {(today - entry.checked).days} days ago")
    if not entry.verified:
        notes.append("unverified")
    return notes


def _upcoming(entry: ModelEntry, day: date) -> list[PricePeriod]:
    """Price periods that start after `day` but within UPCOMING_WITHIN_DAYS of it."""
    horizon = day + timedelta(days=UPCOMING_WITHIN_DAYS)
    return [
        p
        for p in entry.prices or ()
        if p.effective_from is not None and day < p.effective_from <= horizon
    ]


def _dollars(price: float) -> str:
    """$0.60 and $1.50, keeping extra decimals only when needed ($0.0375)."""
    return f"${price:.2f}" if round(price, 2) == price else f"${price:g}"
