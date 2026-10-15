"""Tests for FastAPI endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app, storage


@pytest.fixture(autouse=True)
def _use_temp_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect storage to a temporary database for each test."""
    tmpdir = tempfile.mkdtemp()
    db_path = Path(tmpdir) / "test_api.db"
    storage.db_path = db_path
    storage._conn = None  # force reconnect
    storage.connect()
    yield
    storage.close()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


class TestHealthEndpoint:
    def test_health(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestEvaluateEndpoint:
    def test_evaluate_pass(self, client: TestClient):
        resp = client.post("/evaluate", json={
            "test_case_id": "tc-api-1",
            "input": "What is Python?",
            "expected_behavior": "Describe Python",
            "actual_response": "Python is a programming language.",
            "checks": ["non_empty"],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "pass"
        assert data["test_case_id"] == "tc-api-1"

    def test_evaluate_fail(self, client: TestClient):
        resp = client.post("/evaluate", json={
            "test_case_id": "tc-api-2",
            "input": "Give JSON",
            "expected_behavior": "Return JSON",
            "actual_response": "not json",
            "checks": ["valid_json"],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "fail"

    def test_evaluate_validation_error(self, client: TestClient):
        """Missing required fields should return 422."""
        resp = client.post("/evaluate", json={"test_case_id": "t1"})
        assert resp.status_code == 422


class TestRunsEndpoints:
    def test_list_runs_empty(self, client: TestClient):
        resp = client.get("/runs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_run_not_found(self, client: TestClient):
        resp = client.get("/runs/nonexistent")
        assert resp.status_code == 404

    def test_regressions_not_found(self, client: TestClient):
        resp = client.get("/runs/a/regressions/b")
        assert resp.status_code == 404
