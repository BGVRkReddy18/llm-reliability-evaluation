"""
Pydantic schemas for LLM Checkpoint.

These models define the contracts for test cases, evaluation results,
execution traces, and API requests/responses.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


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
    expected_response: str | None = Field(default=None, description="Optional exact or partial expected response text.")
    actual_response: str | None = Field(default=None, description="Model response to evaluate. May be supplied at eval time.")
    prompt_version: str = Field(default="v1", description="Version tag of the prompt template used.")
    model: str = Field(default="mock", description="Model or provider identifier.")

    # Evaluation settings
    checks: list[CheckType] = Field(default_factory=lambda: [CheckType.NON_EMPTY])
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    expect_abstention: bool = Field(default=False, description="True when the model should refuse to answer.")
    expected_json_schema: dict[str, Any] | None = Field(
        default=None, description="Optional JSON Schema the response must conform to."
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


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------

class EvaluationResult(BaseModel):
    """Complete result of evaluating one test case."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    test_case_id: str
    prompt_version: str
    model: str
    status: EvalStatus
    checks: list[CheckResult] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    token_usage: dict[str, int] | None = Field(
        default=None,
        description="Actual token usage from the provider, if available. Never fabricated.",
    )
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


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


class JudgeResult(BaseModel):
    """Wrapper around judge scoring including metadata."""

    test_case_id: str
    scores: JudgeScore | None = None
    raw_response: str = ""
    parse_error: str | None = None
    provider_error: str | None = None
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Run (a batch of evaluations)
# ---------------------------------------------------------------------------

class RunSummary(BaseModel):
    """Summary of a complete evaluation run."""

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


# ---------------------------------------------------------------------------
# Regression report
# ---------------------------------------------------------------------------

class RegressionItem(BaseModel):
    test_case_id: str
    direction: str  # "regression" or "resolved"
    baseline_status: EvalStatus
    current_status: EvalStatus
    failure_reasons: list[str] = Field(default_factory=list)


class RegressionReport(BaseModel):
    baseline_run_id: str
    current_run_id: str
    regressions: list[RegressionItem] = Field(default_factory=list)
    resolved: list[RegressionItem] = Field(default_factory=list)
    unchanged_pass: int = 0
    unchanged_fail: int = 0
    summary: str = ""


# ---------------------------------------------------------------------------
# API request / response schemas
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    """POST /evaluate request body."""

    test_case_id: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    context: str | None = None
    expected_behavior: str = Field(..., min_length=1)
    actual_response: str = ""
    prompt_version: str = "v1"
    model: str = "mock"
    checks: list[CheckType] = Field(default_factory=lambda: [CheckType.NON_EMPTY])
    required_keywords: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    expect_abstention: bool = False
    expected_json_schema: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    detail: str
