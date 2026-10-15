"""
FastAPI application for LLM Checkpoint.

Provides REST endpoints for evaluating test cases, listing runs,
retrieving run details, and comparing runs for regressions.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.evaluator import evaluate_from_request
from app.schemas import (
    EvaluateRequest,
    EvaluationResult,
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

# ---------------------------------------------------------------------------
# Application-level storage instance
# ---------------------------------------------------------------------------

_db_path = os.getenv("DATABASE_PATH", "data/llm_checkpoint.db")
storage = Storage(db_path=_db_path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    storage.connect()
    logger.info("LLM Checkpoint API started")
    yield
    storage.close()
    logger.info("LLM Checkpoint API stopped")


app = FastAPI(
    title="LLM Checkpoint",
    description="AI Response Testing & Regression Framework",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, str]:
    """Simple health check."""
    return {"status": "ok"}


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


@app.get("/runs/{run_id}/regressions/{baseline_run_id}", response_model=RegressionReport)
def get_regressions(run_id: str, baseline_run_id: str) -> RegressionReport:
    """Compare *run_id* (current) against *baseline_run_id* and return regressions.

    A regression is a test that passed in the baseline but fails in the
    current run.  Resolved items passed in current but failed in baseline.
    """
    try:
        return storage.compare_runs(baseline_run_id, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
