"""
Read-only demo mode, for hosting the dashboard publicly.

With ``DEMO_MODE=true`` the API refuses every request that would change data
(runs, deletions, monitoring events, evaluations), and on startup it loads a
bundled snapshot of real benchmark runs from ``demo/seed.json`` plus a block
of clearly labelled *simulated* monitoring traffic, so visitors see a full
dashboard straight away.

Refresh the snapshot from your local database with::

    python -m app.demo export bench-v3-ollama-llama3.2 bench-v3-ollama-phi3-mini phi3-v1 phi3-v2
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path

from app.monitor import Monitor
from app.schemas import CheckType, MonitorEvent, RunSummary
from app.storage import Storage

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = PROJECT_ROOT / "demo" / "seed.json"
SIMULATED_APP = "demo-app (simulated)"


def demo_mode_enabled() -> bool:
    return os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def export_seed(storage: Storage, run_ids: list[str], path: Path = SEED_PATH) -> int:
    """Write the given runs, with every result, to a JSON snapshot."""
    runs = []
    for rid in run_ids:
        run = storage.get_run(rid)
        if run is None:
            raise ValueError(f"Run not found: {rid}")
        runs.append(run.model_dump(mode="json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
    return len(runs)


def load_seed(storage: Storage, path: Path = SEED_PATH) -> int:
    """Load the snapshot into an empty database. Returns the number of runs loaded."""
    if storage.list_runs():
        return 0
    if not path.exists():
        logger.warning("Demo seed file not found: %s", path)
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    for raw in data.get("runs", []):
        storage.save_run(RunSummary(**raw))
    return len(data.get("runs", []))


def seed_simulated_traffic(monitor: Monitor, events: int = 200, degrade_after: int = 120, seed: int = 7) -> int:
    """Fill the live monitor with deterministic simulated traffic that degrades
    part-way through, so the dashboard shows an alert firing."""
    if monitor.storage.recent_monitor_events(app=SIMULATED_APP, limit=1):
        return 0
    rng = random.Random(seed)
    qa = [
        ("What is the capital of France?", "The capital of France is Paris.", ["Paris"]),
        ("What language is Django written in?", "Django is written in Python.", ["Python"]),
        ("How many days are in a week?", "There are 7 days in a week.", ["7"]),
    ]
    for i in range(events):
        degraded = i >= degrade_after
        question, answer, keywords = rng.choice(qa)
        if rng.random() < (0.4 if degraded else 0.03):
            answer = rng.choice(["", "I'm not sure about that.", "It depends on many factors."])
        monitor.record(MonitorEvent(
            app=SIMULATED_APP,
            input=question,
            response=answer,
            latency_ms=max(50.0, rng.gauss(900 if degraded else 450, 120)),
            model="demo-model",
            checks=[CheckType.NON_EMPTY, CheckType.ABSTENTION, CheckType.REQUIRED_KEYWORDS],
            required_keywords=keywords,
        ))
    return events


def prepare_demo(storage: Storage, monitor: Monitor) -> None:
    runs = load_seed(storage)
    webhook, monitor.webhook_url = monitor.webhook_url, ""  # never notify for simulated data
    try:
        events = seed_simulated_traffic(monitor)
    finally:
        monitor.webhook_url = webhook
    logger.info("Demo mode: loaded %d runs and %d simulated monitoring events", runs, events)


def _main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] != "export":
        print("Usage: python -m app.demo export <run_id> [<run_id> ...]", file=sys.stderr)
        sys.exit(2)
    storage = Storage(os.getenv("DATABASE_PATH", "data/llm_checkpoint.db"))
    storage.connect()
    try:
        n = export_seed(storage, argv[1:])
    finally:
        storage.close()
    print(f"Exported {n} runs to {SEED_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    _main(sys.argv[1:])
