"""
FastAPI application for LLM Checkpoint.

Endpoints
---------
* ``GET  /``                                   web dashboard
* ``POST /evaluate``                           grade one response
* ``POST /runs``                               run a dataset (replay or live model)
* ``GET  /runs`` / ``GET /runs/{id}``          list / inspect runs
* ``GET  /runs/{id}/regressions/{baseline}``   regression report
* ``GET  /runs/{id}/gate/{baseline}``          CI quality gate decision
* ``GET  /runs/{id}/report.html``              shareable HTML run report
* ``GET  /runs/{id}/compare/{baseline}.html``  shareable HTML regression report
* ``POST /monitor/events``                     ingest live production traffic
* ``GET  /monitor/stats`` / ``/monitor/apps``  rolling quality and alerts
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.benchmark import BenchmarkReport, build_report, latest_runs_per_model
from app.dataset import load_dataset
from app.demo import demo_mode_enabled, prepare_demo
from app.evaluator import evaluate_from_request
from app.gate import evaluate_gate
from app.monitor import Monitor
from app.prompts import PromptTemplate
from app.provider import PROVIDER_NAMES, ProviderError, get_provider
from app.reports import render_benchmark_html, render_compare_html, render_run_html
from app.runner import Pricing, execute_run
from app.schemas import (
    EvaluateRequest,
    EvaluationResult,
    GateResult,
    MonitorEvent,
    MonitorRecord,
    MonitorStats,
    RegressionReport,
    RunSummary,
)
from app.storage import Storage

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = Path(os.getenv("DATASETS_DIR", PROJECT_ROOT / "datasets")).resolve()
PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", PROJECT_ROOT / "prompts")).resolve()
DASHBOARD = Path(__file__).resolve().parent / "static" / "dashboard.html"

# ---------------------------------------------------------------------------
# Application-level storage instance
# ---------------------------------------------------------------------------

_db_path = os.getenv("DATABASE_PATH", "data/llm_checkpoint.db")
storage = Storage(db_path=_db_path)
monitor = Monitor(storage)

# Read-only public demo: every request that would change data is refused.
DEMO_MODE = demo_mode_enabled()
REPO_URL = os.getenv("REPO_URL", "")
_READ_ONLY_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    storage.connect()
    if DEMO_MODE:
        prepare_demo(storage, monitor)
    logger.info("LLM Checkpoint API started%s", " in read-only demo mode" if DEMO_MODE else "")
    yield
    storage.close()
    logger.info("LLM Checkpoint API stopped")


app = FastAPI(
    title="LLM Checkpoint",
    description="AI Response Testing, Regression & Monitoring Framework",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def read_only_in_demo(request: Request, call_next):
    if DEMO_MODE and request.method not in _READ_ONLY_METHODS:
        return JSONResponse(
            status_code=403,
            content={"detail": "This is a read-only demo. Run LLM Checkpoint locally to start runs "
                               "or send data."},
        )
    return await call_next(request)


def _resolve_inside(base: Path, relative: str, suffix: str) -> Path:
    """Resolve a user-supplied path and refuse anything outside *base*."""
    candidate = (base / relative).resolve()
    if base not in candidate.parents and candidate != base:
        raise HTTPException(status_code=400, detail=f"Path must be inside {base.name}/")
    if candidate.suffix != suffix:
        raise HTTPException(status_code=400, detail=f"Expected a {suffix} file")
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Not found: {relative}")
    return candidate


# ---------------------------------------------------------------------------
# Dashboard & health
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(DASHBOARD, media_type="text/html")


@app.get("/config")
def config() -> dict[str, object]:
    """What the dashboard needs to know about this deployment."""
    return {"demo_mode": DEMO_MODE, "version": app.version, "repo_url": REPO_URL or None}


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health check."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@app.post("/evaluate", response_model=EvaluationResult)
def evaluate_endpoint(req: EvaluateRequest) -> EvaluationResult:
    """Evaluate a single test case using deterministic checks.

    The response is also persisted as a standalone result in the database.
    """
    try:
        result = evaluate_from_request(req)
        storage.save_result(result)
        storage.conn.commit()
        return result
    except Exception as exc:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class RunRequest(BaseModel):
    """POST /runs request body. Paths are relative to datasets/ and prompts/."""

    dataset: str = Field(..., examples=["v1/cases.jsonl"])
    run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.\-]{1,64}$")
    provider: Literal["mock", "ollama", "openai", "anthropic"] | None = None
    model: str | None = None
    prompt: str | None = Field(default=None, examples=["v1.txt"])
    repeats: int = Field(default=1, ge=1, le=50)
    concurrency: int = Field(default=1, ge=1, le=32)
    flakiness: float = Field(default=0.0, ge=0.0, le=1.0, description="Mock provider only.")
    seed: int = 0
    price_in: float | None = Field(default=None, ge=0, description="USD per 1M input tokens.")
    price_out: float | None = Field(default=None, ge=0, description="USD per 1M output tokens.")


@app.post("/runs", response_model=RunSummary)
def create_run(req: RunRequest) -> RunSummary:
    """Run a dataset. Without a provider the stored responses are replayed;
    with one, every case is sent to the model live."""
    dataset_path = _resolve_inside(DATASETS_DIR, req.dataset, ".jsonl")
    prompt = (
        PromptTemplate.load(_resolve_inside(PROMPTS_DIR, req.prompt, ".txt"))
        if req.prompt else None
    )
    try:
        cases = load_dataset(dataset_path)
        provider = (
            get_provider(req.provider, model=req.model, flakiness=req.flakiness, seed=req.seed)
            if req.provider else None
        )
    except (ValueError, ProviderError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pricing = (
        Pricing(req.price_in, req.price_out)
        if req.price_in is not None and req.price_out is not None else None
    )
    return execute_run(
        cases,
        storage,
        provider=provider,
        run_id=req.run_id,
        repeats=req.repeats,
        prompt=prompt,
        regenerate=provider is not None,
        concurrency=req.concurrency,
        pricing=pricing,
        dataset=str(dataset_path.relative_to(DATASETS_DIR.parent)),
    )


@app.get("/datasets")
def list_datasets() -> dict[str, list[str]]:
    """Datasets, prompts and providers the dashboard can offer."""
    datasets = sorted(str(p.relative_to(DATASETS_DIR)) for p in DATASETS_DIR.rglob("*.jsonl"))
    prompts = sorted(p.name for p in PROMPTS_DIR.glob("*.txt")) if PROMPTS_DIR.exists() else []
    return {"datasets": datasets, "prompts": prompts, "providers": list(PROVIDER_NAMES)}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

@app.get("/runs", response_model=list[RunSummary])
def list_runs() -> list[RunSummary]:
    """List all saved evaluation runs (without individual results)."""
    return storage.list_runs()


@app.get("/runs/{run_id}", response_model=RunSummary)
def get_run(run_id: str) -> RunSummary:
    """Retrieve a specific run with all its evaluation results."""
    run = storage.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run


@app.delete("/runs/{run_id}")
def delete_run(run_id: str) -> dict[str, str]:
    if not storage.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return {"deleted": run_id}


@app.get("/runs/{run_id}/regressions/{baseline_run_id}", response_model=RegressionReport)
def get_regressions(
    run_id: str, baseline_run_id: str, alpha: float = Query(0.05, gt=0, lt=1)
) -> RegressionReport:
    """Compare *run_id* (current) against *baseline_run_id* and return regressions.

    A regression is a test that passed in the baseline but fails in the
    current run.  Resolved items passed in current but failed in baseline.
    """
    return _compare(baseline_run_id, run_id, alpha)


def _compare(baseline_run_id: str, run_id: str, alpha: float = 0.05) -> RegressionReport:
    try:
        return storage.compare_runs(baseline_run_id, run_id, alpha=alpha)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/runs/{run_id}/gate/{baseline_run_id}", response_model=GateResult)
def get_gate(
    run_id: str,
    baseline_run_id: str,
    max_regressions: int = Query(0, ge=0),
    fail_on: Literal["any", "significant"] = "any",
    min_pass_rate: float | None = Query(None, ge=0, le=1),
    max_pass_rate_drop: float | None = Query(None, ge=0, le=1),
) -> GateResult:
    report = _compare(baseline_run_id, run_id)
    current = storage.get_run(run_id)
    assert current is not None
    return evaluate_gate(
        report,
        current,
        max_regressions=max_regressions,
        fail_on=fail_on,
        min_pass_rate=min_pass_rate,
        max_pass_rate_drop=max_pass_rate_drop,
    )


@app.get("/runs/{run_id}/report.html", response_class=HTMLResponse)
def run_report_html(run_id: str) -> HTMLResponse:
    return HTMLResponse(render_run_html(get_run(run_id)))


@app.get("/runs/{run_id}/compare/{baseline_run_id}.html", response_class=HTMLResponse)
def compare_report_html(run_id: str, baseline_run_id: str) -> HTMLResponse:
    return HTMLResponse(render_compare_html(_compare(baseline_run_id, run_id)))


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

@app.get("/benchmarks/datasets")
def benchmark_datasets() -> list[dict[str, object]]:
    """Datasets with live runs, and how many models were run on each."""
    models: dict[str, set[str]] = {}
    for r in storage.list_runs():
        if r.dataset and r.provider:
            models.setdefault(r.dataset, set()).add(r.model)
    return [{"dataset": d, "models": len(m)} for d, m in sorted(models.items())]


@app.get("/benchmarks", response_model=BenchmarkReport)
def benchmark(
    dataset: str,
    prompt_version: str | None = None,
    alpha: float = Query(0.05, gt=0, lt=1),
) -> BenchmarkReport:
    """Leaderboard of the latest run of each model on *dataset*."""
    runs = latest_runs_per_model(storage, dataset=dataset, prompt_version=prompt_version)
    if not runs:
        raise HTTPException(status_code=404, detail=f"No live runs for dataset {dataset}")
    return build_report(runs, alpha=alpha)


@app.get("/benchmarks.html", response_class=HTMLResponse)
def benchmark_html(dataset: str, prompt_version: str | None = None) -> HTMLResponse:
    runs = latest_runs_per_model(storage, dataset=dataset, prompt_version=prompt_version)
    if not runs:
        raise HTTPException(status_code=404, detail=f"No live runs for dataset {dataset}")
    return HTMLResponse(render_benchmark_html(build_report(runs)))


# ---------------------------------------------------------------------------
# Live monitoring
# ---------------------------------------------------------------------------

@app.post("/monitor/events", response_model=MonitorRecord)
def ingest_event(event: MonitorEvent) -> MonitorRecord:
    """Grade one live interaction and fold it into the rolling window."""
    return monitor.record(event)


@app.get("/monitor/stats", response_model=MonitorStats)
def monitor_stats(
    app_name: str | None = Query(None, alias="app"),
    window: int | None = Query(None, ge=1, le=10_000),
) -> MonitorStats:
    return monitor.stats(app=app_name, window=window)


@app.get("/monitor/apps")
def monitor_apps() -> list[str]:
    return storage.monitor_apps()
