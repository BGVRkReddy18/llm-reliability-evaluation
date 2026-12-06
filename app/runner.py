"""
Run engine — orchestrates evaluation of a full dataset.

Two modes:

* **Replay** (no provider): evaluates the ``actual_response`` already stored
  in each test case.  Fast and fully deterministic.
* **Live** (with a provider): renders the prompt template for each case,
  calls the model, then evaluates what it returned.  Each case can be run
  ``repeats`` times to measure run-to-run variance and find flaky cases.

Results are collected into a RunSummary and persisted to storage.
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

from app.evaluator import evaluate
from app.prompts import PromptTemplate
from app.provider import LLMProvider, judge_response
from app.schemas import (
    CaseStat,
    CategoryStat,
    EvalStatus,
    EvaluationResult,
    RunSummary,
    TestCase,
)
from app.stats import wilson_interval
from app.storage import Storage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pricing:
    """Model prices in USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, usage: dict[str, int] | None) -> float | None:
        if not usage:
            return None
        return round(
            usage.get("input_tokens", 0) * self.input_per_mtok / 1_000_000
            + usage.get("output_tokens", 0) * self.output_per_mtok / 1_000_000,
            6,
        )


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[idx], 3)


def _run_one(
    tc: TestCase,
    attempt: int,
    rid: str,
    *,
    provider: LLMProvider | None,
    prompt: PromptTemplate | None,
    regenerate: bool,
    pricing: Pricing | None,
    judge: LLMProvider | None,
    judge_min_score: float | None,
) -> EvaluationResult:
    gen = None
    if provider and (regenerate or not tc.actual_response):
        rendered = prompt.render(tc) if prompt else tc.input
        try:
            gen = provider.complete(rendered)
        except Exception as exc:
            logger.error("Provider error for %s (attempt %d): %s", tc.id, attempt, exc)
            return EvaluationResult(
                run_id=rid,
                test_case_id=tc.id,
                prompt_version=prompt.version if prompt else tc.prompt_version,
                model=provider.name(),
                status=EvalStatus.ERROR,
                failure_reasons=[f"Provider error: {exc}"],
                attempt=attempt,
            )
        tc = tc.model_copy(
            update={
                "actual_response": gen.text,
                "model": provider.name(),
                **({"prompt_version": prompt.version} if prompt else {}),
            }
        )

    result = evaluate(tc)
    result.run_id = rid
    result.attempt = attempt
    if gen is not None:
        result.generation_ms = gen.latency_ms
        result.token_usage = gen.token_usage
        result.served_model = gen.served_model
        if pricing:
            result.cost_usd = pricing.cost(gen.token_usage)

    if judge is not None:
        jr = judge_response(tc, judge)
        result.judge = jr.scores
        if judge_min_score is not None:
            if jr.scores is None:
                reason = f"Judge unavailable: {jr.provider_error or jr.parse_error}"
                result.failure_reasons.append(reason)
                result.status = EvalStatus.FAIL
            elif jr.scores.average < judge_min_score:
                result.failure_reasons.append(
                    f"Judge score {jr.scores.average:.2f} below minimum {judge_min_score:.2f}"
                )
                result.status = EvalStatus.FAIL
    return result


def category_breakdown(results: list[EvaluationResult]) -> list[CategoryStat]:
    """Pass rate with a 95% interval for each category of cases."""
    by_cat: dict[str, list[EvaluationResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category or "general"].append(r)
    stats = []
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        n_pass = sum(1 for r in rs if r.status == EvalStatus.PASS)
        lo, hi = wilson_interval(n_pass, len(rs))
        stats.append(CategoryStat(
            category=cat, attempts=len(rs), passes=n_pass,
            pass_rate=round(n_pass / len(rs), 4), ci_low=lo, ci_high=hi,
        ))
    return stats


def summarize(
    rid: str,
    results: list[EvaluationResult],
    *,
    prompt_version: str,
    model: str,
    repeats: int = 1,
    provider_name: str | None = None,
    dataset: str | None = None,
    prompt_template: str | None = None,
) -> RunSummary:
    """Aggregate attempt-level results into a RunSummary."""
    passed = sum(1 for r in results if r.status == EvalStatus.PASS)
    failed = sum(1 for r in results if r.status == EvalStatus.FAIL)
    errors = sum(1 for r in results if r.status == EvalStatus.ERROR)
    total = len(results)
    avg_dur = sum(r.duration_ms for r in results) / total if total else 0.0
    ci_low, ci_high = wilson_interval(passed, total)

    by_case: dict[str, list[EvaluationResult]] = defaultdict(list)
    for r in results:
        by_case[r.test_case_id].append(r)
    case_stats: list[CaseStat] = []
    for case_id, rs in by_case.items():
        n_pass = sum(1 for r in rs if r.status == EvalStatus.PASS)
        case_stats.append(
            CaseStat(
                test_case_id=case_id,
                attempts=len(rs),
                passes=n_pass,
                pass_rate=round(n_pass / len(rs), 4),
                flaky=0 < n_pass < len(rs),
            )
        )

    category_stats = category_breakdown(results)

    gen_times = [r.generation_ms for r in results if r.generation_ms is not None]
    usages = [r.token_usage for r in results if r.token_usage]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]

    return RunSummary(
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
        repeats=repeats,
        pass_rate_ci_low=ci_low,
        pass_rate_ci_high=ci_high,
        flaky_cases=[c.test_case_id for c in case_stats if c.flaky],
        case_stats=case_stats,
        category_stats=category_stats,
        provider=provider_name,
        dataset=dataset,
        prompt_template=prompt_template,
        avg_generation_ms=round(sum(gen_times) / len(gen_times), 3) if gen_times else None,
        p95_generation_ms=_percentile(gen_times, 95),
        total_tokens=sum(u.get("total_tokens", 0) for u in usages) if usages else None,
        total_cost_usd=round(sum(costs), 6) if costs else None,
    )


def execute_run(
    cases: list[TestCase],
    storage: Storage,
    *,
    provider: LLMProvider | None = None,
    run_id: str | None = None,
    repeats: int = 1,
    prompt: PromptTemplate | None = None,
    regenerate: bool = False,
    concurrency: int = 1,
    pricing: Pricing | None = None,
    judge: LLMProvider | None = None,
    judge_min_score: float | None = None,
    dataset: str | None = None,
) -> RunSummary:
    """Evaluate all test cases in a dataset and persist the results.

    Parameters
    ----------
    cases : list[TestCase]
        Validated test cases to evaluate.
    storage : Storage
        Storage backend for persisting results.
    provider : LLMProvider, optional
        Generates responses.  Without ``regenerate`` it only fills cases
        that have no ``actual_response``; with it, every case is regenerated.
    run_id : str, optional
        Custom run identifier.  Auto-generated if omitted.
    repeats : int
        Attempts per case (live mode only).  >1 enables flaky detection
        and statistical regression tests.
    prompt : PromptTemplate, optional
        Template used to build the prompt sent to the provider.
    concurrency : int
        Number of attempts evaluated in parallel (useful for slow APIs).
    pricing : Pricing, optional
        Prices used to compute cost from reported token usage.
    judge : LLMProvider, optional
        Scores each response with an LLM judge (informational unless
        ``judge_min_score`` is set).
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if provider is None and repeats > 1:
        logger.warning("repeats=%d ignored: replay mode has nothing to resample.", repeats)
        repeats = 1

    rid = run_id or uuid.uuid4().hex[:12]
    jobs = [(tc, attempt) for tc in cases for attempt in range(repeats)]

    def work(job: tuple[TestCase, int]) -> EvaluationResult:
        tc, attempt = job
        return _run_one(
            tc,
            attempt,
            rid,
            provider=provider,
            prompt=prompt,
            regenerate=regenerate,
            pricing=pricing,
            judge=judge,
            judge_min_score=judge_min_score,
        )

    if concurrency > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(work, jobs))  # map() preserves order
    else:
        results = [work(j) for j in jobs]

    live = provider is not None and (regenerate or any(not tc.actual_response for tc in cases))
    if prompt is not None and live:
        prompt_version = prompt.version
    else:
        prompt_version = cases[0].prompt_version if cases else "unknown"
    model = provider.name() if live else (cases[0].model if cases else "unknown")

    summary = summarize(
        rid,
        results,
        prompt_version=prompt_version,
        model=model,
        repeats=repeats,
        provider_name=provider.name() if provider else None,
        dataset=dataset,
        prompt_template=f"{prompt.path}#{prompt.fingerprint}" if prompt else None,
    )
    storage.save_run(summary)
    logger.info(
        "Run %s complete: %d/%d passed (%.1f%%)",
        rid, summary.passed, summary.total, summary.pass_rate * 100,
    )
    return summary
