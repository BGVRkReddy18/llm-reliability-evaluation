"""
SQLite storage for evaluation runs, results, and traces.

Uses aiosqlite for async access from FastAPI and a synchronous helper
for CLI usage.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from app.schemas import (
    EvalStatus,
    EvaluationResult,
    RegressionItem,
    RegressionReport,
    RunSummary,
)

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    prompt_version TEXT NOT NULL,
    model          TEXT NOT NULL,
    total          INTEGER NOT NULL DEFAULT 0,
    passed         INTEGER NOT NULL DEFAULT 0,
    failed         INTEGER NOT NULL DEFAULT 0,
    errors         INTEGER NOT NULL DEFAULT 0,
    pass_rate      REAL NOT NULL DEFAULT 0.0,
    avg_duration_ms REAL NOT NULL DEFAULT 0.0,
    timestamp      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    test_case_id   TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model          TEXT NOT NULL,
    status         TEXT NOT NULL,
    checks_json    TEXT NOT NULL DEFAULT '[]',
    failure_reasons TEXT NOT NULL DEFAULT '[]',
    duration_ms    REAL NOT NULL DEFAULT 0.0,
    token_usage    TEXT,
    timestamp      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
"""


class Storage:
    """Synchronous SQLite storage for evaluation data."""

    def __init__(self, db_path: str | Path = "data/llm_checkpoint.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    # -- connection management ------------------------------------------------

    def connect(self) -> None:
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        logger.info("Connected to SQLite database at %s", self.db_path)

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    # -- write ----------------------------------------------------------------

    def save_run(self, summary: RunSummary) -> None:
        """Persist a run summary and all its individual results."""
        self.conn.execute(
            """INSERT OR REPLACE INTO runs
               (run_id, prompt_version, model, total, passed, failed, errors,
                pass_rate, avg_duration_ms, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                summary.run_id,
                summary.prompt_version,
                summary.model,
                summary.total,
                summary.passed,
                summary.failed,
                summary.errors,
                summary.pass_rate,
                summary.avg_duration_ms,
                summary.timestamp,
            ),
        )
        for result in summary.results:
            self.save_result(result)
        self.conn.commit()
        logger.info("Saved run %s with %d results", summary.run_id, len(summary.results))

    def save_result(self, result: EvaluationResult) -> None:
        """Persist a single evaluation result (trace)."""
        self.conn.execute(
            """INSERT INTO results
               (run_id, test_case_id, prompt_version, model, status,
                checks_json, failure_reasons, duration_ms, token_usage, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.run_id,
                result.test_case_id,
                result.prompt_version,
                result.model,
                result.status.value,
                json.dumps([c.model_dump() for c in result.checks]),
                json.dumps(result.failure_reasons),
                result.duration_ms,
                json.dumps(result.token_usage) if result.token_usage else None,
                result.timestamp,
            ),
        )

    # -- read -----------------------------------------------------------------

    def list_runs(self) -> list[RunSummary]:
        """Return all run summaries (without individual results)."""
        rows = self.conn.execute(
            "SELECT * FROM runs ORDER BY timestamp DESC"
        ).fetchall()
        return [
            RunSummary(
                run_id=r["run_id"],
                prompt_version=r["prompt_version"],
                model=r["model"],
                total=r["total"],
                passed=r["passed"],
                failed=r["failed"],
                errors=r["errors"],
                pass_rate=r["pass_rate"],
                avg_duration_ms=r["avg_duration_ms"],
                timestamp=r["timestamp"],
            )
            for r in rows
        ]

    def get_run(self, run_id: str) -> RunSummary | None:
        """Retrieve a single run with its results."""
        row = self.conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        results = self._get_results(run_id)
        return RunSummary(
            run_id=row["run_id"],
            prompt_version=row["prompt_version"],
            model=row["model"],
            total=row["total"],
            passed=row["passed"],
            failed=row["failed"],
            errors=row["errors"],
            pass_rate=row["pass_rate"],
            avg_duration_ms=row["avg_duration_ms"],
            timestamp=row["timestamp"],
            results=results,
        )

    def _get_results(self, run_id: str) -> list[EvaluationResult]:
        rows = self.conn.execute(
            "SELECT * FROM results WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
        results: list[EvaluationResult] = []
        for r in rows:
            from app.schemas import CheckResult  # avoid circular at module level

            checks_raw = json.loads(r["checks_json"])
            checks = [CheckResult(**c) for c in checks_raw]
            token_usage = json.loads(r["token_usage"]) if r["token_usage"] else None
            results.append(
                EvaluationResult(
                    run_id=r["run_id"],
                    test_case_id=r["test_case_id"],
                    prompt_version=r["prompt_version"],
                    model=r["model"],
                    status=EvalStatus(r["status"]),
                    checks=checks,
                    failure_reasons=json.loads(r["failure_reasons"]),
                    duration_ms=r["duration_ms"],
                    token_usage=token_usage,
                    timestamp=r["timestamp"],
                )
            )
        return results

    # -- regression comparison ------------------------------------------------

    def compare_runs(self, baseline_id: str, current_id: str) -> RegressionReport:
        """Compare two runs and produce a regression report.

        A *regression* is a test that changed PASS → FAIL.
        A *resolved* issue is a test that changed FAIL → PASS.
        """
        baseline = self.get_run(baseline_id)
        current = self.get_run(current_id)
        if baseline is None:
            raise ValueError(f"Baseline run not found: {baseline_id}")
        if current is None:
            raise ValueError(f"Current run not found: {current_id}")

        baseline_map: dict[str, EvaluationResult] = {
            r.test_case_id: r for r in baseline.results
        }
        current_map: dict[str, EvaluationResult] = {
            r.test_case_id: r for r in current.results
        }

        regressions: list[RegressionItem] = []
        resolved: list[RegressionItem] = []
        unchanged_pass = 0
        unchanged_fail = 0

        all_ids = set(baseline_map.keys()) | set(current_map.keys())
        for tc_id in sorted(all_ids):
            b = baseline_map.get(tc_id)
            c = current_map.get(tc_id)
            if b is None or c is None:
                continue  # only in one run — skip comparison

            b_pass = b.status == EvalStatus.PASS
            c_pass = c.status == EvalStatus.PASS

            if b_pass and not c_pass:
                regressions.append(
                    RegressionItem(
                        test_case_id=tc_id,
                        direction="regression",
                        baseline_status=b.status,
                        current_status=c.status,
                        failure_reasons=c.failure_reasons,
                    )
                )
            elif not b_pass and c_pass:
                resolved.append(
                    RegressionItem(
                        test_case_id=tc_id,
                        direction="resolved",
                        baseline_status=b.status,
                        current_status=c.status,
                    )
                )
            elif b_pass and c_pass:
                unchanged_pass += 1
            else:
                unchanged_fail += 1

        summary_parts = [
            f"Regressions: {len(regressions)}",
            f"Resolved: {len(resolved)}",
            f"Unchanged pass: {unchanged_pass}",
            f"Unchanged fail: {unchanged_fail}",
        ]

        return RegressionReport(
            baseline_run_id=baseline_id,
            current_run_id=current_id,
            regressions=regressions,
            resolved=resolved,
            unchanged_pass=unchanged_pass,
            unchanged_fail=unchanged_fail,
            summary="; ".join(summary_parts),
        )
