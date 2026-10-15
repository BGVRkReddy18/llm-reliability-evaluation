"""
Run engine — orchestrates evaluation of a full dataset.

Takes a list of TestCases, evaluates each, collects results into a RunSummary,
and persists everything to storage.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from app.evaluator import evaluate
from app.provider import LLMProvider
from app.schemas import EvalStatus, EvaluationResult, RunSummary, TestCase
from app.storage import Storage

logger = logging.getLogger(__name__)


def execute_run(
    cases: list[TestCase],
    storage: Storage,
    *,
    provider: LLMProvider | None = None,
    run_id: str | None = None,
) -> RunSummary:
    """Evaluate all test cases in a dataset and persist the results.

    If *provider* is given and a test case has no ``actual_response``,
    the provider will be called to generate one.  Otherwise the
    ``actual_response`` already present on the TestCase is used.

    Parameters
    ----------
    cases : list[TestCase]
        Validated test cases to evaluate.
    storage : Storage
        Storage backend for persisting results.
    provider : LLMProvider, optional
        If supplied, generates responses for cases missing ``actual_response``.
    run_id : str, optional
        Custom run identifier.  Auto-generated if omitted.

    Returns
    -------
    RunSummary
    """
    rid = run_id or uuid.uuid4().hex[:12]
    results: list[EvaluationResult] = []
    prompt_version = cases[0].prompt_version if cases else "unknown"
    model = cases[0].model if cases else "unknown"

    for tc in cases:
        # Generate response if provider is available and response is missing
        if provider and not tc.actual_response:
            try:
                tc = tc.model_copy(
                    update={"actual_response": provider.generate(tc.input)}
                )
                model = provider.name()
            except Exception as exc:
                logger.error("Provider error for %s: %s", tc.id, exc)
                # Create an error result
                results.append(
                    EvaluationResult(
                        run_id=rid,
                        test_case_id=tc.id,
                        prompt_version=tc.prompt_version,
                        model=tc.model,
                        status=EvalStatus.ERROR,
                        failure_reasons=[f"Provider error: {exc}"],
                    )
                )
                continue

        result = evaluate(tc)
        result.run_id = rid
        results.append(result)

    passed = sum(1 for r in results if r.status == EvalStatus.PASS)
    failed = sum(1 for r in results if r.status == EvalStatus.FAIL)
    errors = sum(1 for r in results if r.status == EvalStatus.ERROR)
    total = len(results)
    avg_dur = sum(r.duration_ms for r in results) / total if total else 0.0

    summary = RunSummary(
        run_id=rid,
        prompt_version=prompt_version,
        model=model,
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        pass_rate=round(passed / total, 4) if total else 0.0,
        avg_duration_ms=round(avg_dur, 3),
        timestamp=datetime.now(timezone.utc).isoformat(),
        results=results,
    )

    storage.save_run(summary)
    logger.info(
        "Run %s complete: %d/%d passed (%.1f%%)",
        rid, passed, total, summary.pass_rate * 100,
    )
    return summary
