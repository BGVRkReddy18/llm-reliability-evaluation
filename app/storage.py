"""
SQLite storage for evaluation runs, results, traces and live monitoring.

A single synchronous connection is shared by the CLI and the API.  A lock
serialises access so the API (which runs handlers in a thread pool) and the
concurrent run engine can use it safely.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path

from app.schemas import (
    CaseStat,
    CheckResult,
    EvalStatus,
    EvaluationResult,
    JudgeScore,
    MonitorRecord,
    RegressionItem,
    RegressionReport,
    RunSummary,
)
from app.stats import fisher_exact, two_proportion_z_test, wilson_interval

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

CREATE TABLE IF NOT EXISTS monitor_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    app             TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    status          TEXT NOT NULL,
    failure_reasons TEXT NOT NULL DEFAULT '[]',
    latency_ms      REAL,
    model           TEXT,
    input           TEXT NOT NULL,
    response        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
CREATE INDEX IF NOT EXISTS idx_monitor_app ON monitor_events(app, id);
"""

# Columns added after the first release; created on connect if missing so
# databases from older versions keep working.
_MIGRATIONS: dict[str, dict[str, str]] = {
    "runs": {"meta_json": "TEXT NOT NULL DEFAULT '{}'"},
    "results": {
        "attempt": "INTEGER NOT NULL DEFAULT 0",
        "response": "TEXT",
        "extra_json": "TEXT NOT NULL DEFAULT '{}'",
    },
}

# RunSummary fields stored in runs.meta_json
_RUN_META_FIELDS = {
    "repeats", "pass_rate_ci_low", "pass_rate_ci_high", "flaky_cases", "case_stats",
    "category_stats", "provider", "dataset", "prompt_template", "avg_generation_ms", "p95_generation_ms",
    "total_tokens", "total_cost_usd",
}


class Storage:
    """Synchronous SQLite storage for evaluation data."""

    def __init__(self, db_path: str | Path = "data/llm_checkpoint.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    # -- connection management ------------------------------------------------

    def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate()
        logger.info("Connected to SQLite database at %s", self.db_path)

    def _migrate(self) -> None:
        assert self._conn is not None
        for table, columns in _MIGRATIONS.items():
            existing = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for col, ddl in columns.items():
                if col not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
        self._conn.commit()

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
        meta = summary.model_dump(mode="json", include=_RUN_META_FIELDS)
        with self._lock:
            self.conn.execute("DELETE FROM results WHERE run_id = ?", (summary.run_id,))
            self.conn.execute(
                """INSERT OR REPLACE INTO runs
                   (run_id, prompt_version, model, total, passed, failed, errors,
                    pass_rate, avg_duration_ms, timestamp, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
                    json.dumps(meta),
                ),
            )
            for result in summary.results:
                self.save_result(result)
            self.conn.commit()
        logger.info("Saved run %s with %d results", summary.run_id, len(summary.results))

    def save_result(self, result: EvaluationResult) -> None:
        """Persist a single evaluation result (trace)."""
        extra = {
            "generation_ms": result.generation_ms,
            "cost_usd": result.cost_usd,
            "served_model": result.served_model,
            "judge": result.judge.model_dump() if result.judge else None,
            "category": result.category,
        }
        with self._lock:
            self.conn.execute(
                """INSERT INTO results
                   (run_id, test_case_id, prompt_version, model, status,
                    checks_json, failure_reasons, duration_ms, token_usage, timestamp,
                    attempt, response, extra_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    result.run_id,
                    result.test_case_id,
                    result.prompt_version,
                    result.model,
                    result.status.value,
                    json.dumps([c.model_dump(mode="json") for c in result.checks]),
                    json.dumps(result.failure_reasons),
                    result.duration_ms,
                    json.dumps(result.token_usage) if result.token_usage else None,
                    result.timestamp,
                    result.attempt,
                    result.response,
                    json.dumps(extra),
                ),
            )

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            self.conn.execute("DELETE FROM results WHERE run_id = ?", (run_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # -- read -----------------------------------------------------------------

    @staticmethod
    def _summary_from_row(row: sqlite3.Row, results: list[EvaluationResult] | None = None) -> RunSummary:
        meta = json.loads(row["meta_json"] or "{}")
        if meta.get("pass_rate_ci_low") is None and row["total"]:
            # Runs saved before v0.2 have no stored statistics: derive them.
            meta["pass_rate_ci_low"], meta["pass_rate_ci_high"] = wilson_interval(
                row["passed"], row["total"]
            )
        if results and not meta.get("case_stats"):
            grouped: dict[str, list[EvaluationResult]] = defaultdict(list)
            for r in results:
                grouped[r.test_case_id].append(r)
            stats = []
            for cid, rs in grouped.items():
                n_pass = sum(1 for r in rs if r.status == EvalStatus.PASS)
                stats.append(CaseStat(
                    test_case_id=cid, attempts=len(rs), passes=n_pass,
                    pass_rate=round(n_pass / len(rs), 4), flaky=0 < n_pass < len(rs),
                ))
            meta["case_stats"] = stats
            meta["flaky_cases"] = [c.test_case_id for c in stats if c.flaky]
        if results and not meta.get("category_stats"):
            from app.runner import category_breakdown  # local: runner imports storage

            meta["category_stats"] = category_breakdown(results)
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
            results=results or [],
            **meta,
        )

    def list_runs(self) -> list[RunSummary]:
        """Return all run summaries (without individual results), newest first."""
        with self._lock:
            rows = self.conn.execute("SELECT * FROM runs ORDER BY timestamp DESC").fetchall()
        return [self._summary_from_row(r) for r in rows]

    def get_run(self, run_id: str) -> RunSummary | None:
        """Retrieve a single run with its results."""
        with self._lock:
            row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return self._summary_from_row(row, self._get_results(run_id))

    def _get_results(self, run_id: str) -> list[EvaluationResult]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        results: list[EvaluationResult] = []
        for r in rows:
            extra = json.loads(r["extra_json"] or "{}")
            judge = extra.get("judge")
            results.append(
                EvaluationResult(
                    run_id=r["run_id"],
                    test_case_id=r["test_case_id"],
                    prompt_version=r["prompt_version"],
                    model=r["model"],
                    status=EvalStatus(r["status"]),
                    checks=[CheckResult(**c) for c in json.loads(r["checks_json"])],
                    failure_reasons=json.loads(r["failure_reasons"]),
                    duration_ms=r["duration_ms"],
                    token_usage=json.loads(r["token_usage"]) if r["token_usage"] else None,
                    timestamp=r["timestamp"],
                    attempt=r["attempt"],
                    response=r["response"],
                    generation_ms=extra.get("generation_ms"),
                    cost_usd=extra.get("cost_usd"),
                    served_model=extra.get("served_model"),
                    judge=JudgeScore(**judge) if judge else None,
                    category=extra.get("category"),
                )
            )
        return results

    # -- regression comparison ------------------------------------------------

    @staticmethod
    def _case_outcomes(run: RunSummary) -> dict[str, tuple[int, int, list[EvaluationResult]]]:
        """Map case id -> (passes, attempts, results)."""
        grouped: dict[str, list[EvaluationResult]] = defaultdict(list)
        for r in run.results:
            grouped[r.test_case_id].append(r)
        return {
            cid: (sum(1 for r in rs if r.status == EvalStatus.PASS), len(rs), rs)
            for cid, rs in grouped.items()
        }

    @staticmethod
    def _case_status(passes: int, attempts: int, rs: list[EvaluationResult]) -> EvalStatus:
        if attempts == 1:
            return rs[0].status
        if passes == attempts:
            return EvalStatus.PASS
        if all(r.status == EvalStatus.ERROR for r in rs):
            return EvalStatus.ERROR
        return EvalStatus.FAIL

    def compare_runs(
        self, baseline_id: str, current_id: str, *, alpha: float = 0.05
    ) -> RegressionReport:
        """Compare two runs and produce a regression report.

        With one attempt per case, a *regression* is PASS -> FAIL and a
        *resolved* case is FAIL -> PASS, exactly as before.

        With repeated attempts, cases are compared by pass rate.  Any drop is
        listed, and a Fisher exact test marks whether it is statistically
        ``significant`` at ``alpha`` or plausibly just noise.
        """
        baseline = self.get_run(baseline_id)
        current = self.get_run(current_id)
        if baseline is None:
            raise ValueError(f"Baseline run not found: {baseline_id}")
        if current is None:
            raise ValueError(f"Current run not found: {current_id}")

        b_cases = self._case_outcomes(baseline)
        c_cases = self._case_outcomes(current)

        regressions: list[RegressionItem] = []
        resolved: list[RegressionItem] = []
        unchanged_pass = 0
        unchanged_fail = 0

        for tc_id in sorted(set(b_cases) & set(c_cases)):
            b_pass, b_n, b_rs = b_cases[tc_id]
            c_pass, c_n, c_rs = c_cases[tc_id]
            b_rate, c_rate = b_pass / b_n, c_pass / c_n
            sampled = b_n > 1 or c_n > 1
            p_value = round(fisher_exact(b_pass, b_n, c_pass, c_n), 4) if sampled else None
            significant = (p_value < alpha) if p_value is not None else None

            item_kwargs = dict(
                test_case_id=tc_id,
                baseline_status=self._case_status(b_pass, b_n, b_rs),
                current_status=self._case_status(c_pass, c_n, c_rs),
                baseline_pass_rate=round(b_rate, 4),
                current_pass_rate=round(c_rate, 4),
                p_value=p_value,
                significant=significant,
            )
            if c_rate < b_rate:
                reasons = sorted({
                    reason
                    for r in c_rs if r.status != EvalStatus.PASS
                    for reason in r.failure_reasons
                })
                regressions.append(
                    RegressionItem(direction="regression", failure_reasons=reasons, **item_kwargs)
                )
            elif c_rate > b_rate:
                resolved.append(RegressionItem(direction="resolved", **item_kwargs))
            elif c_rate >= 0.5:
                unchanged_pass += 1
            else:
                unchanged_fail += 1

        b_rate_all = baseline.passed / baseline.total if baseline.total else 0.0
        c_rate_all = current.passed / current.total if current.total else 0.0
        overall_p = two_proportion_z_test(
            baseline.passed, baseline.total, current.passed, current.total
        )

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
            baseline_pass_rate=round(b_rate_all, 4),
            current_pass_rate=round(c_rate_all, 4),
            pass_rate_delta=round(c_rate_all - b_rate_all, 4),
            overall_p_value=round(overall_p, 4),
            alpha=alpha,
            new_flaky=sorted(set(current.flaky_cases) - set(baseline.flaky_cases)),
        )

    # -- live monitoring ------------------------------------------------------

    def save_monitor_event(self, record: MonitorRecord) -> int:
        with self._lock:
            cur = self.conn.execute(
                """INSERT INTO monitor_events
                   (app, timestamp, status, failure_reasons, latency_ms, model, input, response)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record.app,
                    record.timestamp,
                    record.status.value,
                    json.dumps(record.failure_reasons),
                    record.latency_ms,
                    record.model,
                    record.input,
                    record.response,
                ),
            )
            self.conn.commit()
        return int(cur.lastrowid)

    def recent_monitor_events(self, app: str | None = None, limit: int = 100) -> list[MonitorRecord]:
        """Most recent events, oldest first."""
        sql = "SELECT * FROM monitor_events"
        params: tuple = ()
        if app:
            sql += " WHERE app = ?"
            params = (app,)
        sql += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self.conn.execute(sql, (*params, limit)).fetchall()
        return [
            MonitorRecord(
                id=r["id"],
                app=r["app"],
                timestamp=r["timestamp"],
                status=EvalStatus(r["status"]),
                failure_reasons=json.loads(r["failure_reasons"]),
                latency_ms=r["latency_ms"],
                model=r["model"],
                input=r["input"],
                response=r["response"],
            )
            for r in reversed(rows)
        ]

    def monitor_apps(self) -> list[str]:
        with self._lock:
            rows = self.conn.execute("SELECT DISTINCT app FROM monitor_events ORDER BY app").fetchall()
        return [r["app"] for r in rows]
