"""Tests for the burnscope command-line interface."""

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from burnscope import __version__
from burnscope.cli import app

runner = CliRunner()

# Rich adds ANSI colour codes when it detects CI (e.g. GITHUB_ACTIONS=true).
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Strip ANSI colour codes so assertions don't depend on the terminal."""
    return ANSI_ESCAPE.sub("", text)


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_prints_version(flag: str) -> None:
    result = runner.invoke(app, [flag])

    assert result.exit_code == 0
    assert plain(result.output).strip() == f"burnscope {__version__}"


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    output = plain(result.output)

    assert result.exit_code == 2
    assert "Usage" in output
    assert "--version" in output


# --- burnscope pricing ---------------------------------------------------------

TODAY = datetime.now(UTC).date()


def pricing_file(tmp_path: Path) -> Path:
    """A pricing file whose dates are relative to today, so the flags stay predictable."""
    fresh = TODAY.isoformat()
    old = (TODAY - timedelta(days=45)).isoformat()
    soon = (TODAY + timedelta(days=10)).isoformat()
    later = (TODAY + timedelta(days=200)).isoformat()
    path = tmp_path / "pricing.yaml"
    path.write_text(
        f"""\
currency: USD
price_basis: paid-tier list price, Standard tier
providers:
  acme:
    models:
      "fresh-model":
        source: https://example.com
        checked: {fresh}
        prices:
          - {{input: 1.0, output: 4.0}}
          - {{effective_from: {later}, input: 2.0, output: 8.0}}
      "old-model":
        source: https://example.com
        checked: {old}
        verified: false
        prices:
          - {{input: 0.5, output: 2.0}}
      "changing-model":
        source: https://example.com
        checked: {fresh}
        prices:
          - {{input: 0.75, output: 3.75}}
          - {{effective_from: {soon}, input: 1.5, output: 7.5}}
  local:
    models:
      "copy:20b":
        borrowed_from: {{provider: acme, model: fresh-model}}
      "tiny:4b":
        unpriced: nobody sells it
""",
        encoding="utf-8",
    )
    return path


def run_pricing(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["pricing", *args])
    return result.exit_code, plain(result.output)


def test_pricing_lists_models_with_basis_and_prices(tmp_path: Path) -> None:
    code, output = run_pricing("--file", str(pricing_file(tmp_path)))

    assert code == 0
    assert "paid-tier list price, Standard tier" in output
    assert "acme/fresh-model" in output and "$1.00" in output and "$4.00" in output
    assert "borrowed from acme/fresh-model" in output
    assert "unpriced" in output and "nobody sells it" in output


def test_pricing_warns_about_stale_unverified_and_upcoming_prices(tmp_path: Path) -> None:
    code, output = run_pricing("--file", str(pricing_file(tmp_path)))

    assert code == 0  # warnings never stop anything
    assert "not checked in the last 30 days: acme/old-model" in output
    assert "could not be verified: acme/old-model" in output
    assert "changes within 60 days: acme/changing-model" in output
    assert "fresh-model" not in output.split("Warning:", 1)[1]  # its change is 200 days away


def test_pricing_on_a_given_date_shows_that_dates_price(tmp_path: Path) -> None:
    later = (TODAY + timedelta(days=250)).isoformat()

    code, output = run_pricing("--file", str(pricing_file(tmp_path)), "--on", later)

    assert code == 0
    assert f"Prices on {later}" in output
    assert "$2.00" in output and "$8.00" in output


def test_pricing_with_a_broken_file_exits_with_an_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("currency: USD\nproviders: {}\n", encoding="utf-8")

    code, output = run_pricing("--file", str(broken))

    assert code == 1
    assert "price_basis" in output


def test_pricing_uses_the_bundled_file_by_default() -> None:
    code, output = run_pricing()

    assert code == 0
    assert "groq/openai/gpt-oss-120b" in output
    assert "google/gemini-3.8-flash" in output


# --- burnscope run ------------------------------------------------------------------


def test_run_with_a_missing_task_file_exits_with_an_error(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["run", str(tmp_path / "nope.yaml"), "--agent", "a.py:f", "--model", "groq/x"],
    )

    assert result.exit_code == 1
    assert "Task file not found" in plain(result.output)


def test_run_with_a_bad_model_name_exits_with_an_error() -> None:
    example = Path(__file__).resolve().parent.parent / "examples" / "support_bot"
    result = runner.invoke(
        app,
        [
            "run",
            str(example / "tasks.yaml"),
            "--agent",
            f"{example / 'agent.py'}:naive_agent",
            "--model",
            "gemini-3.1-flash-lite",
        ],
    )

    assert result.exit_code == 1
    assert "should be 'provider/model'" in plain(result.output)
