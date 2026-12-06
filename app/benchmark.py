"""
Model benchmarking: run several models on the same dataset and prompt, then
rank them with confidence intervals, per-category scores and pairwise
significance tests.

A model is named ``provider:model``, for example ``ollama:llama3.2`` or
``ollama:phi3:mini`` (everything after the first colon is the model name).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, Field

from app.prompts import PromptTemplate
from app.provider import PROVIDER_NAMES, ProviderError, get_provider
from app.runner import Pricing, execute_run
from app.schemas import EvalStatus, RunSummary, TestCase
from app.stats import fisher_exact, two_proportion_z_test
from app.storage import Storage

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str | None = None

    @classmethod
    def parse(cls, spec: str) -> "ModelSpec":
        provider, _, model = spec.partition(":")
        if provider not in PROVIDER_NAMES:
            raise ProviderError(
                f"Unknown provider in {spec!r}. Use provider:model with one of: {', '.join(PROVIDER_NAMES)}"
            )
        return cls(provider, model or None)

    @property
    def slug(self) -> str:
        text = f"{self.provider}-{self.model}" if self.model else self.provider
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")


def dataset_label(path: str | Path) -> str:
    """Stable dataset name for grouping runs: relative to the project when possible."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Report models
# ---------------------------------------------------------------------------

class LeaderboardRow(BaseModel):
    rank: int
    run_id: str
    model: str
    pass_rate: float
    ci_low: float | None
    ci_high: float | None
    passed: int
    total: int
    repeats: int
    flaky_cases: int
    avg_generation_ms: float | None = None
    p95_generation_ms: float | None = None
    total_tokens: int | None = None
    total_cost_usd: float | None = None
    category_rates: dict[str, float] = Field(default_factory=dict)
    timestamp: str


class CaseDifference(BaseModel):
    test_case_id: str
    category: str | None
    a_pass_rate: float
    b_pass_rate: float
    p_value: float


class PairwiseTest(BaseModel):
    """Is model A's pass rate different from model B's?"""

    a: str
    b: str
    a_pass_rate: float
    b_pass_rate: float
    p_value: float
    significant: bool
    better: str | None = Field(description="The model that is significantly better, if any.")
    a_better_cases: list[CaseDifference] = Field(default_factory=list)
    b_better_cases: list[CaseDifference] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    dataset: str | None
    prompt_version: str | None
    alpha: float
    categories: list[str]
    rows: list[LeaderboardRow]
    pairwise: list[PairwiseTest]
    generated_at: str


# ---------------------------------------------------------------------------
# Building the report
# ---------------------------------------------------------------------------

def _case_rates(run: RunSummary) -> dict[str, tuple[int, int, str | None]]:
    out: dict[str, list] = {}
    for r in run.results:
        passes, n, cat = out.get(r.test_case_id, [0, 0, r.category])
        out[r.test_case_id] = [passes + (r.status == EvalStatus.PASS), n + 1, cat]
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def build_report(runs: list[RunSummary], *, alpha: float = 0.05) -> BenchmarkReport:
    """Rank runs (one per model) and test every pair of models.

    Pairwise tests use the two-proportion z-test over all attempts; per-case
    differences use the Fisher exact test and are listed only when
    significant at ``alpha``.
    """
    ordered = sorted(runs, key=lambda r: (-r.pass_rate, r.avg_generation_ms or 0))
    categories = sorted({c.category for r in runs for c in r.category_stats})
    rows = [
        LeaderboardRow(
            rank=i + 1,
            run_id=r.run_id,
            model=r.model,
            pass_rate=r.pass_rate,
            ci_low=r.pass_rate_ci_low,
            ci_high=r.pass_rate_ci_high,
            passed=r.passed,
            total=r.total,
            repeats=r.repeats,
            flaky_cases=len(r.flaky_cases),
            avg_generation_ms=r.avg_generation_ms,
            p95_generation_ms=r.p95_generation_ms,
            total_tokens=r.total_tokens,
            total_cost_usd=r.total_cost_usd,
            category_rates={c.category: c.pass_rate for c in r.category_stats},
            timestamp=r.timestamp,
        )
        for i, r in enumerate(ordered)
    ]

    pairwise: list[PairwiseTest] = []
    for a, b in combinations(ordered, 2):
        p = two_proportion_z_test(a.passed, a.total, b.passed, b.total)
        significant = p < alpha
        better = None
        if significant:
            better = a.model if a.pass_rate > b.pass_rate else b.model
        ra, rb = _case_rates(a), _case_rates(b)
        a_cases, b_cases = [], []
        for cid in sorted(set(ra) & set(rb)):
            ap, an, cat = ra[cid]
            bp, bn, _ = rb[cid]
            cp = fisher_exact(ap, an, bp, bn)
            if cp < alpha:
                diff = CaseDifference(
                    test_case_id=cid, category=cat, a_pass_rate=round(ap / an, 4),
                    b_pass_rate=round(bp / bn, 4), p_value=round(cp, 4),
                )
                (a_cases if ap / an > bp / bn else b_cases).append(diff)
        pairwise.append(PairwiseTest(
            a=a.model, b=b.model, a_pass_rate=a.pass_rate, b_pass_rate=b.pass_rate,
            p_value=round(p, 4), significant=significant, better=better,
            a_better_cases=a_cases, b_better_cases=b_cases,
        ))

    datasets = {r.dataset for r in runs}
    prompts = {r.prompt_version for r in runs}
    return BenchmarkReport(
        dataset=datasets.pop() if len(datasets) == 1 else None,
        prompt_version=prompts.pop() if len(prompts) == 1 else None,
        alpha=alpha,
        categories=categories,
        rows=rows,
        pairwise=pairwise,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )


def latest_runs_per_model(
    storage: Storage, *, dataset: str, prompt_version: str | None = None
) -> list[RunSummary]:
    """The most recent live run of each model on a dataset (optionally one prompt)."""
    latest: dict[str, RunSummary] = {}
    for summary in storage.list_runs():  # newest first
        if summary.dataset != dataset or summary.provider is None:
            continue
        if prompt_version and summary.prompt_version != prompt_version:
            continue
        latest.setdefault(summary.model, summary)
    runs = [storage.get_run(s.run_id) for s in latest.values()]
    return [r for r in runs if r is not None]


def run_benchmark(
    specs: list[ModelSpec],
    cases: list[TestCase],
    storage: Storage,
    *,
    dataset: str,
    prompt: PromptTemplate | None = None,
    repeats: int = 1,
    concurrency: int = 1,
    run_prefix: str = "bench",
    pricing: Pricing | None = None,
    alpha: float = 0.05,
    on_model_done=None,
) -> BenchmarkReport:
    """Run every model on the dataset (one run each) and build the report."""
    runs: list[RunSummary] = []
    for spec in specs:
        provider = get_provider(spec.provider, model=spec.model)
        summary = execute_run(
            cases,
            storage,
            provider=provider,
            run_id=f"{run_prefix}-{spec.slug}",
            repeats=repeats,
            prompt=prompt,
            regenerate=True,
            concurrency=concurrency,
            pricing=pricing,
            dataset=dataset,
        )
        runs.append(summary)
        if on_model_done:
            on_model_done(summary)
    return build_report(runs, alpha=alpha)
