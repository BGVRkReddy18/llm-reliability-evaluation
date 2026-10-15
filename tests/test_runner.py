"""Tests for the run engine."""

from __future__ import annotations

from pathlib import Path

from app.dataset import load_dataset
from app.provider import MockProvider
from app.runner import execute_run
from app.schemas import EvalStatus
from app.storage import Storage


class TestRunEngine:
    def test_execute_run_with_dataset(self, tmp_db: Storage, sample_dataset_path: Path):
        cases = load_dataset(sample_dataset_path)
        summary = execute_run(cases, tmp_db, run_id="test-run-1")

        assert summary.run_id == "test-run-1"
        assert summary.total == 2
        assert summary.passed + summary.failed + summary.errors == summary.total

        # Verify persistence
        retrieved = tmp_db.get_run("test-run-1")
        assert retrieved is not None
        assert len(retrieved.results) == 2

    def test_execute_run_with_provider(self, tmp_db: Storage):
        """When actual_response is missing, the provider generates one."""
        from app.schemas import CheckType, TestCase

        cases = [
            TestCase(
                id="prov-1",
                input="What is the capital of France?",
                expected_behavior="Answer Paris",
                checks=[CheckType.NON_EMPTY, CheckType.REQUIRED_KEYWORDS],
                required_keywords=["Paris"],
            ),
        ]
        provider = MockProvider()
        summary = execute_run(cases, tmp_db, provider=provider, run_id="prov-run")

        assert summary.total == 1
        # MockProvider responds to "capital" + "france" with "Paris"
        assert summary.passed == 1

    def test_regression_scenario(self, tmp_db: Storage):
        """Demonstrate: a prompt change causes a previously passing case to fail."""
        from app.schemas import CheckType, TestCase

        # v1 — correct answer → PASS
        cases_v1 = [
            TestCase(
                id="reg-1",
                input="What is the capital of France?",
                expected_behavior="Answer Paris",
                actual_response="The capital of France is Paris.",
                prompt_version="v1",
                checks=[CheckType.NON_EMPTY, CheckType.REQUIRED_KEYWORDS],
                required_keywords=["Paris"],
            ),
        ]
        run_v1 = execute_run(cases_v1, tmp_db, run_id="v1-run")
        assert run_v1.results[0].status == EvalStatus.PASS

        # v2 — prompt changed, model now gives a vague answer → FAIL
        cases_v2 = [
            TestCase(
                id="reg-1",
                input="What is the capital of France?",
                expected_behavior="Answer Paris",
                actual_response="I'm not sure about that.",
                prompt_version="v2",
                checks=[CheckType.NON_EMPTY, CheckType.REQUIRED_KEYWORDS],
                required_keywords=["Paris"],
            ),
        ]
        run_v2 = execute_run(cases_v2, tmp_db, run_id="v2-run")
        assert run_v2.results[0].status == EvalStatus.FAIL

        # Regression comparison
        report = tmp_db.compare_runs("v1-run", "v2-run")
        assert len(report.regressions) == 1
        assert report.regressions[0].test_case_id == "reg-1"
        assert report.regressions[0].direction == "regression"
