"""Tests for the read-only demo mode."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import demo, main
from app.monitor import Monitor
from app.runner import execute_run
from app.schemas import TestCase
from app.storage import Storage


@pytest.fixture()
def demo_client(monkeypatch):
    """The API in demo mode, on a fresh database, loading the bundled seed."""
    monkeypatch.setattr(main, "DEMO_MODE", True)
    monkeypatch.setattr(main, "REPO_URL", "https://example.test/repo")
    main.storage.db_path = Path(tempfile.mkdtemp()) / "demo.db"
    main.storage._conn = None
    with TestClient(main.app) as client:  # runs the lifespan, which seeds
        yield client


class TestDemoMode:
    def test_config_reports_demo(self, demo_client):
        cfg = demo_client.get("/config").json()
        assert cfg["demo_mode"] is True and cfg["repo_url"] == "https://example.test/repo"

    def test_seed_loaded_on_startup(self, demo_client):
        runs = {r["run_id"] for r in demo_client.get("/runs").json()}
        assert {"bench-v3-ollama-llama3.2", "bench-v3-ollama-phi3-mini"} <= runs
        bench = demo_client.get("/benchmarks", params={"dataset": "datasets/bench/cases.jsonl"}).json()
        assert [r["model"] for r in bench["rows"]] == ["ollama/llama3.2", "ollama/phi3:mini"]

    def test_simulated_traffic_fires_alert(self, demo_client):
        assert demo.SIMULATED_APP in demo_client.get("/monitor/apps").json()
        st = demo_client.get("/monitor/stats", params={"app": demo.SIMULATED_APP}).json()
        assert st["count"] == 100 and st["alert"] is True

    @pytest.mark.parametrize("method, path, body", [
        ("post", "/runs", {"dataset": "v1/cases.jsonl"}),
        ("delete", "/runs/bench-v3-ollama-llama3.2", None),
        ("post", "/monitor/events", {"input": "q", "response": "a"}),
        ("post", "/evaluate", {"test_case_id": "x", "input": "q", "expected_behavior": "b"}),
    ])
    def test_writes_are_refused(self, demo_client, method, path, body):
        resp = getattr(demo_client, method)(path, **({"json": body} if body else {}))
        assert resp.status_code == 403 and "read-only demo" in resp.json()["detail"]
        assert demo_client.get("/runs/bench-v3-ollama-llama3.2").status_code == 200

    def test_reads_and_reports_still_work(self, demo_client):
        assert demo_client.get("/").status_code == 200
        assert demo_client.get("/health").json() == {"status": "ok"}
        assert demo_client.get("/runs/phi3-v1/report.html").status_code == 200

    def test_normal_mode_unaffected(self, monkeypatch):
        monkeypatch.setattr(main, "DEMO_MODE", False)
        main.storage.db_path = Path(tempfile.mkdtemp()) / "normal.db"
        main.storage._conn = None
        with TestClient(main.app) as client:
            assert client.get("/config").json()["demo_mode"] is False
            assert client.get("/runs").json() == []  # nothing seeded
            r = client.post("/monitor/events", json={"input": "q", "response": "a"})
            assert r.status_code == 200


class TestSeedFiles:
    def test_bundled_seed_is_valid(self):
        data = json.loads(demo.SEED_PATH.read_text())
        assert len(data["runs"]) >= 2
        assert all(r["results"] for r in data["runs"])

    def test_export_and_load_round_trip(self, tmp_db: Storage, tmp_path: Path):
        execute_run([TestCase(id="t", input="q", expected_behavior="b", actual_response="a")],
                    tmp_db, run_id="r1")
        seed = tmp_path / "seed.json"
        assert demo.export_seed(tmp_db, ["r1"], seed) == 1

        fresh = Storage(tmp_path / "fresh.db")
        fresh.connect()
        assert demo.load_seed(fresh, seed) == 1
        assert fresh.get_run("r1").results[0].response == "a"
        assert demo.load_seed(fresh, seed) == 0  # never overwrites a non-empty database
        fresh.close()

    def test_export_unknown_run(self, tmp_db: Storage, tmp_path: Path):
        with pytest.raises(ValueError):
            demo.export_seed(tmp_db, ["missing"], tmp_path / "s.json")

    def test_simulated_traffic_is_idempotent(self, tmp_db: Storage):
        mon = Monitor(tmp_db, webhook_url="")
        assert demo.seed_simulated_traffic(mon, events=30, degrade_after=10) == 30
        assert demo.seed_simulated_traffic(mon) == 0
