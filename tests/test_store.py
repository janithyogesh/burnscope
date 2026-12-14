"""Tests for the SQLite run store."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from burnscope.checks import CheckResult
from burnscope.cli import app
from burnscope.models import TokenUsage, ToolCall
from burnscope.recorder import CallRecord, RunRecording
from burnscope.runner import RunPlan, RunResult, Target
from burnscope.store import RunStore, StoreError

TARGET = Target(provider="google", model="gemini-3.1-flash-lite")
PLAN = RunPlan(targets=(TARGET,), repeats=2)
START = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)


def call(seq: int) -> CallRecord:
    return CallRecord(
        provider="google",
        requested_model="gemini-3.1-flash-lite",
        reported_model="gemini-3.1-flash-lite",
        started_at=START + timedelta(seconds=seq),
        latency_s=0.5,
        attempts=2,
        retry_wait_s=3.0,
        usage=TokenUsage(uncached_input=3000, cached_input=2000, output=40, reasoning=12),
        raw_usage={"prompt_tokens": 5000, "prompt_tokens_details": {"cached_tokens": 2000}},
        finish_reason="tool_calls",
        content=None,
        tool_calls=(ToolCall(id="c1", name="lookup_order", arguments='{"order_id":"1093"}'),),
        response_message={"role": "assistant", "extra_content": {"google": {"sig": "x"}}},
        request_messages=({"role": "user", "content": "return 1093?"},),
        request_params={"max_tokens": 350},
        warnings=("a warning",),
    )


def result(run_id: str, status: str = "passed", calls: int = 2) -> RunResult:
    return RunResult.model_validate(
        {
            "run_id": run_id,
            "task_id": "gift-card-return",
            "target": TARGET,
            "repeat": 1,
            "status": status,
            "answer": "Yes, within 30 days, to your gift card." if status == "passed" else None,
            "check": CheckResult(passed=True, reason="ok") if status == "passed" else None,
            "error": None if status == "passed" else "KeyError: 'x'",
            "started_at": START if status != "skipped" else None,
            "duration_s": 1.5,
            "cost_usd": 0.0012 if status != "skipped" else None,
            "recording": RunRecording(calls=[call(i) for i in range(calls)]),
        }
    )


def session(store: RunStore, label: str | None = "naive", minutes: int = 0) -> str:
    return store.new_session(
        task_set="support-bot",
        task_file=Path("tasks.yaml"),
        agent="agent.py:naive_agent",
        plan=PLAN,
        label=label,
        created_at=START + timedelta(minutes=minutes),
    )


def test_a_run_and_its_calls_come_back_exactly_as_saved(tmp_path: Path) -> None:
    saved = [result("r1"), result("r2", status="error", calls=1), result("r3", "skipped", 0)]
    with RunStore(tmp_path / "b.db") as store:
        sid = session(store)
        for r in saved:
            store.save_run(sid, r)

    with RunStore(tmp_path / "b.db") as store:
        assert store.load_runs([sid]) == saved


def test_token_counts_are_plain_columns_for_queries(tmp_path: Path) -> None:
    with RunStore(tmp_path / "b.db") as store:
        store.save_run(session(store), result("r1"))

    db = sqlite3.connect(tmp_path / "b.db")
    row = db.execute(
        "SELECT SUM(cached_input), SUM(uncached_input), COUNT(*) FROM calls"
    ).fetchone()
    assert row == (4000, 6000, 2)


def test_sessions_are_listed_oldest_first_and_filtered_by_label(tmp_path: Path) -> None:
    with RunStore(tmp_path / "b.db") as store:
        later = session(store, "fixed", minutes=5)
        first = session(store, "naive", minutes=0)
        day_two = session(store, "naive", minutes=60 * 24)
        store.save_run(first, result("a"))
        store.save_run(day_two, result("b"))

        assert [s.id for s in store.sessions()] == [first, later, day_two]
        assert [s.id for s in store.sessions("naive")] == [first, day_two]
        assert store.labels() == ["naive", "fixed"]
        assert [r.run_id for r in store.load_label("naive")] == ["a", "b"]
        assert store.sessions("naive")[0].plan == PLAN
        assert store.sessions("naive")[0].run_count == 1


def test_a_run_id_cannot_be_saved_twice(tmp_path: Path) -> None:
    with RunStore(tmp_path / "b.db") as store:
        sid = session(store)
        store.save_run(sid, result("r1"))
        with pytest.raises(sqlite3.IntegrityError):
            store.save_run(sid, result("r1"))
        assert len(store.load_runs([sid])) == 1  # the failed save left nothing behind


def test_a_database_from_a_newer_burnscope_is_refused(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / "b.db")
    db.execute("PRAGMA user_version = 99")
    db.close()

    with pytest.raises(StoreError, match="newer burnscope"):
        RunStore(tmp_path / "b.db")


def test_the_sessions_command_lists_saved_sessions(tmp_path: Path) -> None:
    with RunStore(tmp_path / "b.db") as store:
        store.save_run(session(store, "naive"), result("r1"))

    output = CliRunner().invoke(app, ["sessions", "--db", str(tmp_path / "b.db")]).output

    assert "naive" in output and "support-bot" in output and "gemini-3.1-flash-lite" in output


def test_the_sessions_command_without_a_database_says_what_to_do(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["sessions", "--db", str(tmp_path / "none.db")])

    assert result.exit_code == 1
    assert "Run `burnscope run` first" in result.output
