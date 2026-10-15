"""Tests for SQLite storage layer."""

from __future__ import annotations

import pytest

from app.schemas import CheckResult, CheckType, EvalStatus, EvaluationResult, RunSummary
from app.storage import Storage


class TestStoragePersistence:
    def test_save_and_retrieve_run(self, tmp_db: Storage):
        result = EvaluationResult(
            run_id="run-1",
            test_case_id="tc-1",
            prompt_version="v1",
            model="mock",
            status=EvalStatus.PASS,
            checks=[CheckResult(check=CheckType.NON_EMPTY, passed=True)],
            duration_ms=1.5,
        )
        summary = RunSummary(
            run_id="run-1",
            prompt_version="v1",
            model="mock",
            total=1,
            passed=1,
            failed=0,
            errors=0,
            pass_rate=1.0,
            avg_duration_ms=1.5,
            timestamp="2026-01-01T00:00:00Z",
            results=[result],
        )
        tmp_db.save_run(summary)

        retrieved = tmp_db.get_run("run-1")
        assert retrieved is not None
        assert retrieved.run_id == "run-1"
        assert retrieved.total == 1
        assert len(retrieved.results) == 1
        assert retrieved.results[0].test_case_id == "tc-1"

    def test_list_runs(self, tmp_db: Storage):
        for i in range(3):
            summary = RunSummary(
                run_id=f"run-{i}",
                prompt_version="v1",
                model="mock",
                total=1, passed=1, failed=0, errors=0,
                pass_rate=1.0, avg_duration_ms=0.5,
                timestamp=f"2026-01-0{i+1}T00:00:00Z",
            )
            tmp_db.save_run(summary)

        runs = tmp_db.list_runs()
        assert len(runs) == 3

    def test_get_nonexistent_run(self, tmp_db: Storage):
        assert tmp_db.get_run("nope") is None

    def test_result_with_token_usage(self, tmp_db: Storage):
        result = EvaluationResult(
            run_id="run-tok",
            test_case_id="tc-tok",
            prompt_version="v1",
            model="mock",
            status=EvalStatus.PASS,
            token_usage={"prompt_tokens": 10, "completion_tokens": 20},
            duration_ms=2.0,
        )
        summary = RunSummary(
            run_id="run-tok",
            prompt_version="v1", model="mock",
            total=1, passed=1, failed=0, errors=0,
            pass_rate=1.0, avg_duration_ms=2.0,
            timestamp="2026-01-01T00:00:00Z",
            results=[result],
        )
        tmp_db.save_run(summary)
        retrieved = tmp_db.get_run("run-tok")
        assert retrieved is not None
        assert retrieved.results[0].token_usage == {"prompt_tokens": 10, "completion_tokens": 20}


class TestRegressionComparison:
    def _make_run(self, db: Storage, run_id: str, cases: list[tuple[str, EvalStatus]]) -> None:
        results = []
        for tc_id, status in cases:
            results.append(
                EvaluationResult(
                    run_id=run_id,
                    test_case_id=tc_id,
                    prompt_version="v1",
                    model="mock",
                    status=status,
                    failure_reasons=["some failure"] if status == EvalStatus.FAIL else [],
                    duration_ms=1.0,
                )
            )
        passed = sum(1 for _, s in cases if s == EvalStatus.PASS)
        failed = sum(1 for _, s in cases if s == EvalStatus.FAIL)
        summary = RunSummary(
            run_id=run_id,
            prompt_version="v1", model="mock",
            total=len(cases), passed=passed, failed=failed, errors=0,
            pass_rate=passed / len(cases) if cases else 0,
            avg_duration_ms=1.0,
            timestamp="2026-01-01T00:00:00Z",
            results=results,
        )
        db.save_run(summary)

    def test_detects_regression(self, tmp_db: Storage):
        """A case that was PASS in baseline but FAIL in current = regression."""
        self._make_run(tmp_db, "baseline", [("tc-1", EvalStatus.PASS), ("tc-2", EvalStatus.PASS)])
        self._make_run(tmp_db, "current", [("tc-1", EvalStatus.PASS), ("tc-2", EvalStatus.FAIL)])

        report = tmp_db.compare_runs("baseline", "current")
        assert len(report.regressions) == 1
        assert report.regressions[0].test_case_id == "tc-2"
        assert report.regressions[0].direction == "regression"

    def test_detects_resolved(self, tmp_db: Storage):
        """A case that was FAIL in baseline but PASS in current = resolved."""
        self._make_run(tmp_db, "baseline", [("tc-1", EvalStatus.FAIL)])
        self._make_run(tmp_db, "current", [("tc-1", EvalStatus.PASS)])

        report = tmp_db.compare_runs("baseline", "current")
        assert len(report.resolved) == 1
        assert report.resolved[0].test_case_id == "tc-1"

    def test_unchanged_counts(self, tmp_db: Storage):
        self._make_run(tmp_db, "baseline", [("tc-1", EvalStatus.PASS), ("tc-2", EvalStatus.FAIL)])
        self._make_run(tmp_db, "current", [("tc-1", EvalStatus.PASS), ("tc-2", EvalStatus.FAIL)])

        report = tmp_db.compare_runs("baseline", "current")
        assert report.unchanged_pass == 1
        assert report.unchanged_fail == 1
        assert len(report.regressions) == 0
        assert len(report.resolved) == 0

    def test_nonexistent_baseline_raises(self, tmp_db: Storage):
        self._make_run(tmp_db, "current", [("tc-1", EvalStatus.PASS)])
        with pytest.raises(ValueError, match="Baseline run not found"):
            tmp_db.compare_runs("nope", "current")

    def test_nonexistent_current_raises(self, tmp_db: Storage):
        self._make_run(tmp_db, "baseline", [("tc-1", EvalStatus.PASS)])
        with pytest.raises(ValueError, match="Current run not found"):
            tmp_db.compare_runs("baseline", "nope")
