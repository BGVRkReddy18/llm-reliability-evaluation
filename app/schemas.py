"""
Pydantic schemas for LLM Checkpoint.

These models define the contracts for test cases, evaluation results,
execution traces, regression reports, live monitoring, and API
requests/responses.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CheckType(str, Enum):
    """Types of deterministic checks the evaluator can perform."""
    NON_EMPTY = "non_empty"
    VALID_JSON = "valid_json"
    REQUIRED_KEYWORDS = "required_keywords"
    REQUIRED_FIELDS = "required_fields"
    ABSTENTION = "abstention"
    SCHEMA_COMPLIANCE = "schema_compliance"
    REGEX = "regex"
    SIMILARITY = "similarity"
    GROUNDEDNESS = "groundedness"
    LENGTH = "length"


class EvalStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Test-case definition (stored in JSONL datasets)
# ---------------------------------------------------------------------------

class TestCase(BaseModel):
    """A single evaluation test case loaded from a JSONL dataset."""

    __test__ = False  # Prevent pytest from trying to collect this Pydantic model

    id: str = Field(..., min_length=1, description="Stable unique identifier for this test case.")
    input: str = Field(..., min_length=1, description="The question or prompt sent to the model.")
    context: str | None = Field(default=None, description="Optional grounding context provided to the model.")
    expected_behavior: str = Field(..., min_length=1, description="Human-readable description of the expected behaviour.")
    expected_response: str | None = Field(default=None, description="Optional reference answer (used by the similarity check).")
    actual_response: str | None = Field(default=None, description="Model response to evaluate. May be supplied at eval time.")
    prompt_version: str = Field(default="v1", description="Version tag of the prompt template used.")
    model: str = Field(default="mock", description="Model or provider identifier.")
    category: str = Field(default="general", min_length=1, description="Skill the case tests, for per-category results.")

    # Evaluation settings
    checks: list[CheckType] = Field(default_factory=lambda: [CheckType.NON_EMPTY])
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list, description="Every pattern must match the response.")
    expect_abstention: bool = Field(default=False, description="True when the model should refuse to answer.")
    expected_json_schema: dict[str, Any] | None = Field(
        default=None, description="Optional JSON Schema the response must conform to."
    )
    similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    groundedness_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_words: int | None = Field(default=None, ge=0)
    max_words: int | None = Field(default=None, ge=1)
    allow_code_fences: bool = Field(
        default=False,
        description="Let JSON checks accept a response wrapped in a Markdown code fence.",
    )

    @field_validator("id")
    @classmethod
    def id_no_whitespace(cls, v: str) -> str:
        if " " in v:
            raise ValueError("Test case id must not contain spaces.")
        return v


# ---------------------------------------------------------------------------
# Individual check result
# ---------------------------------------------------------------------------

class CheckResult(BaseModel):
    """Result of a single deterministic check."""

    check: CheckType
    passed: bool
    detail: str = ""
    score: float | None = None


# ---------------------------------------------------------------------------
# LLM Judge schemas
# ---------------------------------------------------------------------------

class JudgeScore(BaseModel):
    """Structured score returned by an LLM judge.

    NOTE: Judge scores are subjective estimates produced by another LLM.
    They are NOT ground truth and should be interpreted with caution.
    """

    relevance: int = Field(..., ge=1, le=5, description="1-5 relevance score (estimate).")
    groundedness: int = Field(..., ge=1, le=5, description="1-5 groundedness score (estimate).")
    instruction_following: int = Field(..., ge=1, le=5, description="1-5 instruction-following score (estimate).")
    explanation: str = Field(default="", description="Judge's reasoning.")

    @property
    def average(self) -> float:
        return round((self.relevance + self.groundedness + self.instruction_following) / 3, 2)


class JudgeResult(BaseModel):
    """Wrapper around judge scoring including metadata."""

    test_case_id: str
    scores: JudgeScore | None = None
    raw_response: str = ""
    parse_error: str | None = None
    provider_error: str | None = None
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Evaluation result (one attempt of one test case)
# ---------------------------------------------------------------------------

class EvaluationResult(BaseModel):
    """Complete result of evaluating one attempt of one test case."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    test_case_id: str
    prompt_version: str
    model: str
    status: EvalStatus
    checks: list[CheckResult] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    duration_ms: float = Field(default=0.0, description="Time spent running the checks.")
    token_usage: dict[str, int] | None = Field(
        default=None,
        description="Actual token usage from the provider, if available. Never fabricated.",
    )
    timestamp: str = Field(default_factory=_now)

    # Live-generation trace (None in replay mode)
    attempt: int = 0
    response: str | None = Field(default=None, description="The response text that was evaluated.")
    generation_ms: float | None = Field(default=None, description="Model latency for this attempt.")
    cost_usd: float | None = Field(default=None, description="Only set when token usage and prices are known.")
    served_model: str | None = Field(default=None, description="Model that actually produced the response.")
    judge: JudgeScore | None = None
    category: str | None = None


# ---------------------------------------------------------------------------
# Run (a batch of evaluations)
# ---------------------------------------------------------------------------

class CaseStat(BaseModel):
    """Aggregated outcome of one test case across repeated attempts."""

    test_case_id: str
    attempts: int
    passes: int
    pass_rate: float
    flaky: bool = Field(description="True when the case both passed and failed across attempts.")


class CategoryStat(BaseModel):
    """Pass rate of one category of cases within a run."""

    category: str
    attempts: int
    passes: int
    pass_rate: float
    ci_low: float
    ci_high: float


class RunSummary(BaseModel):
    """Summary of a complete evaluation run.

    Counts (total / passed / failed / errors) are over *attempts*: a run of
    10 cases with ``repeats=5`` has ``total == 50``.
    """

    run_id: str
    prompt_version: str
    model: str
    total: int
    passed: int
    failed: int
    errors: int
    pass_rate: float
    avg_duration_ms: float
    timestamp: str
    results: list[EvaluationResult] = Field(default_factory=list)

    # Extended metadata
    repeats: int = 1
    pass_rate_ci_low: float | None = None
    pass_rate_ci_high: float | None = None
    flaky_cases: list[str] = Field(default_factory=list)
    case_stats: list[CaseStat] = Field(default_factory=list)
    category_stats: list[CategoryStat] = Field(default_factory=list)
    provider: str | None = None
    dataset: str | None = None
    prompt_template: str | None = None
    avg_generation_ms: float | None = None
    p95_generation_ms: float | None = None
    total_tokens: int | None = None
    total_cost_usd: float | None = None


# ---------------------------------------------------------------------------
# Regression report
# ---------------------------------------------------------------------------

class RegressionItem(BaseModel):
    test_case_id: str
    direction: str  # "regression" or "resolved"
    baseline_status: EvalStatus
    current_status: EvalStatus
    failure_reasons: list[str] = Field(default_factory=list)
    baseline_pass_rate: float | None = None
    current_pass_rate: float | None = None
    p_value: float | None = Field(default=None, description="Fisher exact test; None with a single attempt per side.")
    significant: bool | None = Field(
        default=None,
        description="True/False when repeated attempts allow a test; None when there is only one sample.",
    )


class RegressionReport(BaseModel):
    baseline_run_id: str
    current_run_id: str
    regressions: list[RegressionItem] = Field(default_factory=list)
    resolved: list[RegressionItem] = Field(default_factory=list)
    unchanged_pass: int = 0
    unchanged_fail: int = 0
    summary: str = ""

    baseline_pass_rate: float | None = None
    current_pass_rate: float | None = None
    pass_rate_delta: float | None = None
    overall_p_value: float | None = None
    alpha: float = 0.05
    new_flaky: list[str] = Field(default_factory=list)


class GateResult(BaseModel):
    """Outcome of a CI quality gate."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    report: RegressionReport | None = None


# ---------------------------------------------------------------------------
# Real-time monitoring
# ---------------------------------------------------------------------------

class MonitorEvent(BaseModel):
    """A live production interaction sent to POST /monitor/events."""

    app: str = Field(default="default", min_length=1, max_length=100)
    input: str = Field(..., min_length=1)
    response: str = ""
    context: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    model: str | None = None
    checks: list[CheckType] = Field(
        default_factory=lambda: [CheckType.NON_EMPTY, CheckType.ABSTENTION]
    )
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    expect_abstention: bool = False
    expected_json_schema: dict[str, Any] | None = None
    groundedness_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class MonitorRecord(BaseModel):
    id: int | None = None
    app: str
    timestamp: str = Field(default_factory=_now)
    status: EvalStatus
    failure_reasons: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    model: str | None = None
    input: str
    response: str


class MonitorStats(BaseModel):
    app: str | None
    window: int
    count: int
    passed: int
    pass_rate: float
    ci_low: float
    ci_high: float
    threshold: float
    min_events: int
    alert: bool
    alert_reason: str = ""
    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    recent_failures: list[MonitorRecord] = Field(default_factory=list)
    timeline: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# API request / response schemas
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    """POST /evaluate request body."""

    test_case_id: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    context: str | None = None
    expected_behavior: str = Field(..., min_length=1)
    expected_response: str | None = None
    actual_response: str = ""
    prompt_version: str = "v1"
    model: str = "mock"
    checks: list[CheckType] = Field(default_factory=lambda: [CheckType.NON_EMPTY])
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    expect_abstention: bool = False
    expected_json_schema: dict[str, Any] | None = None
    similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    groundedness_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_words: int | None = Field(default=None, ge=0)
    max_words: int | None = Field(default=None, ge=1)


class ErrorResponse(BaseModel):
    detail: str
