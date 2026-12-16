"""Tests for reports: data, terminal summary, HTML and the report command."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from burnscope.cli import app
from burnscope.costs import run_cost
from burnscope.data import load_default_pricing
from burnscope.models import TokenUsage
from burnscope.recorder import CallRecord, RunRecording
from burnscope.report.data import UNLABELLED, ReportData, build_report
from burnscope.report.html import render_html
from burnscope.report.terminal import render
from burnscope.runner import RunPlan, RunResult, RunStatus, Target
from burnscope.store import RunStore

PRICING = load_default_pricing()
LITE = Target(provider="google", model="gemini-3.1-flash-lite")
DAY = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def call(second: int, cached: int = 0, system: str | None = None) -> CallRecord:
    text = (
        system or f"Current date and time: 2026-12-14 09:00:{second:02d} UTC.\n" + "Rules. " * 600
    )
    return CallRecord(
        provider="google",
        requested_model=LITE.model,
        reported_model=LITE.model,
        started_at=DAY,
        latency_s=1.0,
        usage=TokenUsage(uncached_input=5000 - cached, cached_input=cached, output=20),
        raw_usage={},
        finish_reason="stop",
        content="answer",
        response_message={"role": "assistant"},
        request_messages=({"role": "system", "content": text},),
    )


def result(run_id: str, status: RunStatus, *calls: CallRecord, answer: str = "ok") -> RunResult:
    recording = RunRecording(calls=list(calls))
    return RunResult(
        run_id=run_id,
        task_id="order-status",
        target=LITE,
        repeat=1,
        status=status,
        answer=answer,
        started_at=DAY,
        cost_usd=run_cost(recording, PRICING),
        recording=recording,
    )


def fill(path: Path, *, labelled: bool = True) -> Path:
    """A store with a wasteful 'naive' set and a cheaper 'fixed' set."""
    stable = "Rules. " * 600 + "\nToday's date: 2026-12-14."
    with RunStore(path) as store:
        plan = RunPlan(targets=(LITE,), repeats=2)
        naive = store.new_session(
            task_set="demo",
            task_file=Path("t.yaml"),
            agent="a.py:naive",
            plan=plan,
            label="naive" if labelled else None,
            created_at=DAY,
        )
        store.save_run(naive, result("n1", "passed", call(1), call(2), call(3)))
        store.save_run(naive, result("n2", "failed", call(4), call(5), call(6), call(7)))
        fixed = store.new_session(
            task_set="demo",
            task_file=Path("t.yaml"),
            agent="a.py:fixed",
            plan=plan,
            label="fixed" if labelled else None,
            created_at=NOW,
        )
        store.save_run(fixed, result("f1", "passed", call(0, system=stable), call(0, 2000, stable)))
        store.save_run(fixed, result("f2", "passed", call(0, system=stable), call(0, 2000, stable)))
    return path


def report(tmp_path: Path, **kwargs: object) -> ReportData:
    with RunStore(fill(tmp_path / "b.db", **kwargs)) as store:  # type: ignore[arg-type]
        return build_report(store, PRICING, source="b.db", generated_at=NOW)


# --- data ---------------------------------------------------------------------------


def test_two_labels_are_compared_model_by_model(tmp_path: Path) -> None:
    data = report(tmp_path)

    assert [g.label for g in data.labels] == ["naive", "fixed"]
    assert data.comparison is not None
    (change,) = data.comparison.changes
    assert (change.before.success_rate, change.after.success_rate) == (0.5, 1.0)
    ratio = change.cost_per_success_ratio
    assert ratio is not None and ratio == pytest.approx(
        (change.before.cost_per_success or 0) / (change.after.cost_per_success or 1)
    )
    assert ratio > 2


def test_waste_is_found_in_naive_and_not_in_fixed(tmp_path: Path) -> None:
    naive, fixed = report(tmp_path).labels

    assert [f.detector for f in naive.findings] == ["cache-miss"]
    assert fixed.findings == ()


def test_runs_without_labels_are_reported_as_one_group(tmp_path: Path) -> None:
    data = report(tmp_path, labelled=False)

    assert [g.label for g in data.labels] == [UNLABELLED]
    assert data.comparison is None
    assert len(data.labels[0].runs) == 4


# --- terminal and HTML --------------------------------------------------------------


def test_the_terminal_summary_shows_comparison_and_fixes(tmp_path: Path) -> None:
    console = Console(width=160, record=True)
    console.print(render(report(tmp_path)))
    text = console.export_text()

    assert "naive vs fixed" in text and "x cheaper" in text
    assert "1. Prompt cache misses" in text and "Fix: Move everything" in text
    assert "No waste found in fixed." in text


@pytest.mark.parametrize("width", [80, 100])
def test_model_names_are_never_cut_short_in_a_narrow_terminal(tmp_path: Path, width: int) -> None:
    console = Console(width=width, record=True)
    console.print(render(report(tmp_path)))
    table_rows = [line for line in console.export_text().splitlines() if line.startswith("│")]

    assert max(len(line) for line in table_rows) <= width
    assert all("google/gemini-3.1-flash-lite" in row for row in table_rows if "google/" in row)


def test_the_html_report_has_the_headline_findings_and_chart_data(tmp_path: Path) -> None:
    page = render_html(report(tmp_path))

    assert page.startswith("<!DOCTYPE html>")
    assert "x cheaper" in page and "per successful task" in page
    assert "Prompt cache misses" in page and "Fix:" in page
    assert '"group": "naive \\u00b7 gemini-3.1-flash-lite"' in page  # JSON escapes the dot
    assert "prefers-color-scheme: dark" in page


def test_text_from_runs_cannot_inject_html_or_end_the_script(tmp_path: Path) -> None:
    data = report(tmp_path)
    evil = (
        data.labels[0].findings[0].model_copy(update={"evidence": ("<script>alert(1)</script>",)})
    )
    group = data.labels[0].model_copy(update={"findings": (evil,), "tasks": ("</script><b>x",)})
    run = group.runs[0].model_copy(update={"task_id": "</script><script>alert(2)</script>"})
    group = group.model_copy(update={"runs": (run, *group.runs[1:])})

    page = render_html(data.model_copy(update={"labels": (group, *data.labels[1:])}))

    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "</script><script>alert(2)" not in page


# --- the command --------------------------------------------------------------------


def test_the_report_command_prints_a_summary_and_writes_html(tmp_path: Path) -> None:
    db = fill(tmp_path / "b.db")
    out = tmp_path / "report.html"

    result = CliRunner().invoke(app, ["report", "--db", str(db), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "naive vs fixed" in result.output
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_the_report_fits_the_terminal_width_and_shows_the_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = fill(tmp_path / "b.db")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "90")

    result = CliRunner().invoke(app, ["report", "--db", str(db), "--out", "report.html"])

    assert result.exit_code == 0, result.output
    assert max(len(line) for line in result.output.splitlines()) <= 90
    assert "HTML report: report.html" in result.output


def test_the_report_command_rejects_an_unknown_label(tmp_path: Path) -> None:
    db = fill(tmp_path / "b.db")

    result = CliRunner().invoke(app, ["report", "--db", str(db), "--label", "nope"])

    assert result.exit_code == 1
    assert "no runs with label nope (labels: naive, fixed)" in result.output


def test_the_report_command_without_a_database_says_what_to_do(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["report", "--db", str(tmp_path / "none.db")])

    assert result.exit_code == 1
    assert "Run `burnscope run` first" in result.output
