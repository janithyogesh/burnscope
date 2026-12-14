"""Save runs to a SQLite file, so reports can be rebuilt without making new calls.

One file per project (default `burnscope.db`) holds three tables:

- `sessions`: one row per `burnscope run`, with a label such as "naive" or "fixed".
  Sessions with the same label are analysed together, so runs can be spread over days
  (for example to stay under a free tier's daily limit).
- `runs`: one row per run: task, model, status, answer, check, error, cost.
- `calls`: one row per model call. The full call record is kept as JSON, so nothing is
  lost, and the token counts and timing are also plain columns, easy to query.

Each run is saved as soon as it finishes, so a crash halfway keeps the finished runs.
"""

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict

from burnscope.checks import CheckResult
from burnscope.recorder import CallRecord, RunRecording
from burnscope.runner import RunPlan, RunResult, Target

SCHEMA_VERSION = 1
DEFAULT_DB = Path("burnscope.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    label       TEXT,
    task_set    TEXT NOT NULL,
    task_file   TEXT NOT NULL,
    agent       TEXT NOT NULL,
    plan_json   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL REFERENCES sessions(id),
    task_id       TEXT NOT NULL,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    repeat        INTEGER NOT NULL,
    status        TEXT NOT NULL,
    answer        TEXT,
    check_passed  INTEGER,
    check_reason  TEXT,
    error         TEXT,
    started_at    TEXT,
    duration_s    REAL NOT NULL,
    cost_usd      REAL
);
CREATE TABLE IF NOT EXISTS calls (
    run_id           TEXT NOT NULL REFERENCES runs(id),
    seq              INTEGER NOT NULL,
    provider         TEXT NOT NULL,
    requested_model  TEXT NOT NULL,
    reported_model   TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    latency_s        REAL NOT NULL,
    attempts         INTEGER NOT NULL,
    finish_reason    TEXT,
    uncached_input   INTEGER NOT NULL,
    cached_input     INTEGER NOT NULL,
    cache_write      INTEGER NOT NULL,
    output           INTEGER NOT NULL,
    reasoning        INTEGER NOT NULL,
    record_json      TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE INDEX IF NOT EXISTS runs_by_session ON runs(session_id);
"""


class StoreError(RuntimeError):
    """The database can't be used, e.g. it was made by a newer burnscope."""


class SessionInfo(BaseModel):
    """One `burnscope run` invocation, as stored."""

    model_config = ConfigDict(frozen=True)

    id: str
    created_at: AwareDatetime
    label: str | None
    task_set: str
    task_file: str
    agent: str
    plan: RunPlan
    run_count: int = 0


class RunStore:
    """A SQLite file of sessions, runs and calls. Use as a context manager."""

    def __init__(self, path: Path = DEFAULT_DB) -> None:
        self.path = path
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA foreign_keys = ON")
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            self._db.close()
            raise StoreError(
                f"{path} was written by a newer burnscope (schema {version}); upgrade "
                "burnscope to read it."
            )
        self._db.executescript(_SCHEMA)
        self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._db.commit()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the database file."""
        self._db.close()

    # --- writing ----------------------------------------------------------------------

    def new_session(
        self,
        *,
        task_set: str,
        task_file: Path,
        agent: str,
        plan: RunPlan,
        label: str | None = None,
        created_at: datetime | None = None,
    ) -> str:
        """Start a session and return its id."""
        session_id = uuid.uuid4().hex[:12]
        when = created_at or datetime.now(UTC)
        with self._db:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    when.isoformat(),
                    label,
                    task_set,
                    str(task_file),
                    agent,
                    plan.model_dump_json(),
                ),
            )
        return session_id

    def save_run(self, session_id: str, result: RunResult) -> None:
        """Save one finished run and all its calls, in one transaction."""
        check = result.check
        with self._db:
            self._db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    result.run_id,
                    session_id,
                    result.task_id,
                    result.target.provider,
                    result.target.model,
                    result.repeat,
                    result.status,
                    result.answer,
                    None if check is None else int(check.passed),
                    None if check is None else check.reason,
                    result.error,
                    None if result.started_at is None else result.started_at.isoformat(),
                    result.duration_s,
                    result.cost_usd,
                ),
            )
            self._db.executemany(
                "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        result.run_id,
                        seq,
                        call.provider,
                        call.requested_model,
                        call.reported_model,
                        call.started_at.isoformat(),
                        call.latency_s,
                        call.attempts,
                        call.finish_reason,
                        call.usage.uncached_input,
                        call.usage.cached_input,
                        call.usage.cache_write,
                        call.usage.output,
                        call.usage.reasoning,
                        call.model_dump_json(),
                    )
                    for seq, call in enumerate(result.recording.calls)
                ],
            )

    # --- reading ----------------------------------------------------------------------

    def sessions(self, label: str | None = None) -> list[SessionInfo]:
        """Stored sessions, oldest first; only those with `label` if given."""
        query = (
            "SELECT s.*, (SELECT COUNT(*) FROM runs r WHERE r.session_id = s.id) FROM sessions s"
        )
        params: tuple[str, ...] = ()
        if label is not None:
            query += " WHERE s.label = ?"
            params = (label,)
        rows = self._db.execute(query + " ORDER BY s.created_at, s.rowid", params).fetchall()
        return [
            SessionInfo(
                id=row[0],
                created_at=datetime.fromisoformat(row[1]),
                label=row[2],
                task_set=row[3],
                task_file=row[4],
                agent=row[5],
                plan=RunPlan.model_validate_json(row[6]),
                run_count=row[7],
            )
            for row in rows
        ]

    def labels(self) -> list[str]:
        """Every label used, in the order first used."""
        rows = self._db.execute(
            "SELECT label FROM sessions WHERE label IS NOT NULL "
            "GROUP BY label ORDER BY MIN(created_at)"
        ).fetchall()
        return [row[0] for row in rows]

    def load_runs(self, session_ids: list[str]) -> list[RunResult]:
        """The runs of these sessions, with their calls, in the order they were saved."""
        if not session_ids:
            return []
        marks = ", ".join("?" * len(session_ids))
        runs = self._db.execute(
            f"SELECT * FROM runs WHERE session_id IN ({marks}) ORDER BY rowid", session_ids
        ).fetchall()
        return [self._run(row) for row in runs]

    def load_label(self, label: str) -> list[RunResult]:
        """Every run of every session with this label."""
        return self.load_runs([s.id for s in self.sessions(label)])

    def _run(self, row: tuple[object, ...]) -> RunResult:
        (run_id, _, task_id, provider, model, repeat, status, answer) = row[:8]
        (check_passed, check_reason, error, started_at, duration_s, cost_usd) = row[8:]
        calls = self._db.execute(
            "SELECT record_json FROM calls WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()
        check = None
        if check_passed is not None:
            check = CheckResult(passed=bool(check_passed), reason=str(check_reason))
        return RunResult.model_validate(
            {
                "run_id": run_id,
                "task_id": task_id,
                "target": Target(provider=str(provider), model=str(model)),
                "repeat": repeat,
                "status": status,
                "answer": answer,
                "check": check,
                "error": error,
                "started_at": started_at,
                "duration_s": duration_s,
                "cost_usd": cost_usd,
                "recording": RunRecording(
                    calls=[CallRecord.model_validate(json.loads(c[0])) for c in calls]
                ),
            }
        )
