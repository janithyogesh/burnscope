"""Command-line interface for burnscope."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from burnscope import __version__
from burnscope.data import load_default_pricing
from burnscope.pricing import ModelEntry, PricePeriod, PricingError, PricingTable, load_pricing

STALE_AFTER_DAYS = 30  # warn when a price was last checked longer ago than this
UPCOMING_WITHIN_DAYS = 60  # warn about price changes this close to the chosen date

app = typer.Typer(
    name="burnscope",
    help="Find where your AI agent burns money, and how to fix it.",
    no_args_is_help=True,
)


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

    console = Console(width=140)
    console.print(f"Prices on {day} in USD per million tokens ({table.price_basis}).")
    console.print(_price_table(table, day, today))
    warnings = _warnings(table, day, today)
    for warning in warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    if not warnings:
        console.print("No warnings.")


def _price_table(table: PricingTable, day: date, today: date) -> Table:
    rows = Table("model", "input", "cached input", "output", "basis", "checked", "notes")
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
