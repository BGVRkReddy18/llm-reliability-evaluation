"""
Deterministic evaluation engine for LLM Checkpoint.

This module performs rule-based checks on model responses.  These checks
verify structural properties (non-empty, valid JSON, required fields) and
keyword presence.  They do NOT verify factual correctness — keyword matching
can confirm that expected terms appear in a response but cannot prove the
response is accurate or truthful.

Limitations
-----------
* Keyword checks only confirm substring presence.  A response containing
  the right keywords in a misleading sentence would still pass.
* Schema compliance checks validate JSON structure, not semantic meaning.
* Abstention detection relies on simple heuristics (empty response or known
  refusal phrases).  A subtly evasive answer may not be caught.

These checks are useful as fast, deterministic smoke tests.  For deeper
quality assessment, combine them with human review or the optional
LLM-as-judge evaluator.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any

from app.schemas import (
    CheckResult,
    CheckType,
    EvalStatus,
    EvaluateRequest,
    EvaluationResult,
    TestCase,
)

logger = logging.getLogger(__name__)

# Phrases that indicate the model is abstaining / refusing to answer.
_ABSTENTION_PHRASES: list[str] = [
    "i cannot",
    "i can't",
    "i don't know",
    "not enough information",
    "insufficient context",
    "unable to determine",
    "i'm not sure",
    "cannot be determined",
    "cannot determine",
    "can't determine",
    "could not determine",
    "couldn't determine",
    "could not find",
    "couldn't find",
    "unable to answer",
    "not possible to determine",
    "does not contain the answer",
    "doesn't contain the answer",
    "no information",
    "does not mention",
    "doesn't mention",
    "not mentioned",
    "does not provide",
    "doesn't provide",
    "does not specify",
    "doesn't specify",
    "not specified",
    "no mention",
]


_FENCE_RE = re.compile(r"\A\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*\Z", re.DOTALL)


def strip_code_fences(response: str) -> str:
    """Remove one surrounding Markdown code fence (```json ... ```), if present."""
    m = _FENCE_RE.match(response or "")
    return m.group(1) if m else response


def _check_non_empty(response: str) -> CheckResult:
    """Verify the response is not empty or whitespace-only."""
    passed = bool(response and response.strip())
    return CheckResult(
        check=CheckType.NON_EMPTY,
        passed=passed,
        detail="" if passed else "Response is empty or whitespace-only.",
    )


def _check_valid_json(response: str) -> CheckResult:
    """Verify the response is parseable JSON."""
    try:
        json.loads(response)
        return CheckResult(check=CheckType.VALID_JSON, passed=True)
    except (json.JSONDecodeError, TypeError) as exc:
        return CheckResult(
            check=CheckType.VALID_JSON, passed=False, detail=f"Invalid JSON: {exc}"
        )


def _check_required_keywords(response: str, keywords: list[str]) -> CheckResult:
    """Check that all required keywords appear in the response (case-insensitive).

    NOTE: This only confirms substring presence.  It does NOT prove the
    response is factually correct or that the keywords are used correctly.
    """
    lower_resp = response.lower()
    missing = [kw for kw in keywords if kw.lower() not in lower_resp]
    passed = len(missing) == 0
    detail = "" if passed else f"Missing keywords: {missing}"
    return CheckResult(check=CheckType.REQUIRED_KEYWORDS, passed=passed, detail=detail)


def _check_required_fields(response: str, fields: list[str]) -> CheckResult:
    """Check that the JSON response contains all required top-level keys."""
    try:
        data: dict[str, Any] = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return CheckResult(
            check=CheckType.REQUIRED_FIELDS,
            passed=False,
            detail="Cannot check fields — response is not valid JSON.",
        )
    if not isinstance(data, dict):
        return CheckResult(
            check=CheckType.REQUIRED_FIELDS,
            passed=False,
            detail="Response JSON is not a dict.",
        )
    missing = [f for f in fields if f not in data]
    passed = len(missing) == 0
    detail = "" if passed else f"Missing fields: {missing}"
    return CheckResult(check=CheckType.REQUIRED_FIELDS, passed=passed, detail=detail)


def _check_abstention(response: str, expect_abstention: bool) -> CheckResult:
    """Check whether the model correctly abstained (or did not).

    Heuristic: the response is considered an abstention if it is empty or
    contains one of the known refusal phrases.
    """
    is_empty = not response or not response.strip()
    lower = response.lower() if response else ""
    has_refusal = any(phrase in lower for phrase in _ABSTENTION_PHRASES)
    did_abstain = is_empty or has_refusal

    if expect_abstention:
        passed = did_abstain
        detail = "" if passed else "Expected abstention but model provided an answer."
    else:
        passed = not did_abstain
        detail = "" if passed else "Model abstained but an answer was expected."
    return CheckResult(check=CheckType.ABSTENTION, passed=passed, detail=detail)


def _check_schema_compliance(response: str, schema: dict[str, Any] | None) -> CheckResult:
    """Basic check: verify JSON structure matches expected types from a simple schema.

    This is intentionally simple — it checks top-level key presence and type
    names only.  For full JSON Schema validation, a library like jsonschema
    would be needed (not included to keep dependencies minimal).
    """
    if schema is None:
        return CheckResult(
            check=CheckType.SCHEMA_COMPLIANCE,
            passed=True,
            detail="No schema provided — skipped.",
        )
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return CheckResult(
            check=CheckType.SCHEMA_COMPLIANCE,
            passed=False,
            detail="Response is not valid JSON.",
        )

    # Simple property-level type check if schema has "properties"
    properties = schema.get("properties", {})
    errors: list[str] = []
    if isinstance(data, dict):
        for key, prop_schema in properties.items():
            if key not in data:
                if key in schema.get("required", []):
                    errors.append(f"Missing required key: {key}")
                continue
            expected_type = prop_schema.get("type")
            actual = data[key]
            type_map = {
                "string": str, "integer": int, "number": (int, float),
                "boolean": bool, "array": list, "object": dict,
            }
            if expected_type and expected_type in type_map:
                if not isinstance(actual, type_map[expected_type]):
                    errors.append(
                        f"Key '{key}': expected type '{expected_type}', "
                        f"got '{type(actual).__name__}'."
                    )
    passed = len(errors) == 0
    return CheckResult(
        check=CheckType.SCHEMA_COMPLIANCE,
        passed=passed,
        detail="; ".join(errors) if errors else "",
    )


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been "
    "being it its this that these those i you he she we they them his her our your their "
    "do does did not no yes can could would should will shall may might must have has had "
    "about into over under than then there here what which who whom whose when where why how "
    "so such very just also only any all some more most other".split()
)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOPWORDS and len(t) > 2]


def _check_regex(response: str, patterns: list[str]) -> CheckResult:
    """Every regex pattern must match somewhere in the response."""
    missing: list[str] = []
    for pat in patterns:
        try:
            if not re.search(pat, response or "", flags=re.IGNORECASE | re.MULTILINE):
                missing.append(pat)
        except re.error as exc:
            return CheckResult(
                check=CheckType.REGEX, passed=False, detail=f"Invalid regex {pat!r}: {exc}"
            )
    passed = not missing
    return CheckResult(
        check=CheckType.REGEX,
        passed=passed,
        detail="" if passed else f"Patterns not matched: {missing}",
    )


def _check_similarity(response: str, reference: str | None, threshold: float) -> CheckResult:
    """Token-level F1 overlap between the response and a reference answer.

    Same normalisation as the SQuAD metric.  Rewordings that keep the key
    terms score high; answers that share only filler words score low.  It is
    lexical, not semantic: synonyms are not recognised.
    """
    if not reference:
        return CheckResult(
            check=CheckType.SIMILARITY,
            passed=False,
            detail="No expected_response to compare against.",
        )
    resp_toks = _content_tokens(response or "") or _tokens(response or "")
    ref_toks = _content_tokens(reference) or _tokens(reference)
    common = sum((Counter(resp_toks) & Counter(ref_toks)).values())
    if not resp_toks or not ref_toks or common == 0:
        f1 = 0.0
    else:
        precision = common / len(resp_toks)
        recall = common / len(ref_toks)
        f1 = 2 * precision * recall / (precision + recall)
    f1 = round(f1, 3)
    passed = f1 >= threshold
    return CheckResult(
        check=CheckType.SIMILARITY,
        passed=passed,
        score=f1,
        detail="" if passed else f"Similarity {f1:.2f} below threshold {threshold:.2f}.",
    )


def _check_groundedness(response: str, context: str | None, threshold: float) -> CheckResult:
    """Heuristic hallucination check: share of the response's content words
    that also appear in the supplied context.

    A low score means the answer introduces many terms the context never
    mentions.  It cannot detect a wrong claim built from context words.
    """
    if not context:
        return CheckResult(
            check=CheckType.GROUNDEDNESS,
            passed=False,
            detail="No context supplied to ground the response against.",
        )
    resp_toks = _content_tokens(response or "")
    if not resp_toks:
        return CheckResult(check=CheckType.GROUNDEDNESS, passed=True, score=1.0)
    ctx_toks = set(_content_tokens(context))
    supported = sum(1 for t in resp_toks if t in ctx_toks)
    score = round(supported / len(resp_toks), 3)
    passed = score >= threshold
    unsupported = sorted({t for t in resp_toks if t not in ctx_toks})[:8]
    return CheckResult(
        check=CheckType.GROUNDEDNESS,
        passed=passed,
        score=score,
        detail="" if passed else (
            f"Groundedness {score:.2f} below threshold {threshold:.2f}; "
            f"unsupported terms: {unsupported}"
        ),
    )


def _check_length(response: str, min_words: int | None, max_words: int | None) -> CheckResult:
    """Word-count limits, for instructions such as "in no more than 10 words"."""
    n = len((response or "").split())
    problems = []
    if min_words is not None and n < min_words:
        problems.append(f"{n} words, fewer than the minimum {min_words}")
    if max_words is not None and n > max_words:
        problems.append(f"{n} words, more than the maximum {max_words}")
    return CheckResult(
        check=CheckType.LENGTH,
        passed=not problems,
        score=float(n),
        detail="; ".join(f"Length: {p}" for p in problems),
    )


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate(test_case: TestCase) -> EvaluationResult:
    """Run all configured deterministic checks on a test case.

    Returns a structured EvaluationResult with individual check results,
    overall pass/fail status, and timing metadata.
    """
    start = time.perf_counter()
    response = test_case.actual_response or ""
    # JSON checks see the fenced body when the case allows Markdown code fences.
    json_text = strip_code_fences(response) if test_case.allow_code_fences else response
    check_results: list[CheckResult] = []

    for check in test_case.checks:
        match check:
            case CheckType.NON_EMPTY:
                check_results.append(_check_non_empty(response))
            case CheckType.VALID_JSON:
                check_results.append(_check_valid_json(json_text))
            case CheckType.REQUIRED_KEYWORDS:
                check_results.append(
                    _check_required_keywords(response, test_case.required_keywords)
                )
            case CheckType.REQUIRED_FIELDS:
                check_results.append(
                    _check_required_fields(json_text, test_case.required_fields)
                )
            case CheckType.ABSTENTION:
                check_results.append(
                    _check_abstention(response, test_case.expect_abstention)
                )
            case CheckType.SCHEMA_COMPLIANCE:
                check_results.append(
                    _check_schema_compliance(json_text, test_case.expected_json_schema)
                )
            case CheckType.REGEX:
                check_results.append(_check_regex(response, test_case.regex_patterns))
            case CheckType.SIMILARITY:
                check_results.append(
                    _check_similarity(
                        response, test_case.expected_response, test_case.similarity_threshold
                    )
                )
            case CheckType.GROUNDEDNESS:
                check_results.append(
                    _check_groundedness(
                        response, test_case.context, test_case.groundedness_threshold
                    )
                )
            case CheckType.LENGTH:
                check_results.append(
                    _check_length(response, test_case.min_words, test_case.max_words)
                )

    failures = [cr for cr in check_results if not cr.passed]
    status = EvalStatus.PASS if not failures else EvalStatus.FAIL
    failure_reasons = [cr.detail for cr in failures if cr.detail]

    duration_ms = (time.perf_counter() - start) * 1000

    result = EvaluationResult(
        test_case_id=test_case.id,
        prompt_version=test_case.prompt_version,
        model=test_case.model,
        status=status,
        checks=check_results,
        failure_reasons=failure_reasons,
        duration_ms=round(duration_ms, 3),
        response=response,
        category=test_case.category,
    )

    logger.debug(
        "Evaluated %s: %s (%.1f ms)", test_case.id, status.value, duration_ms
    )
    return result


def evaluate_from_request(req: EvaluateRequest) -> EvaluationResult:
    """Convenience wrapper: convert an API request to a TestCase and evaluate."""
    tc = TestCase(
        id=req.test_case_id,
        input=req.input,
        context=req.context,
        expected_behavior=req.expected_behavior,
        expected_response=req.expected_response,
        actual_response=req.actual_response,
        prompt_version=req.prompt_version,
        model=req.model,
        checks=req.checks,
        required_keywords=req.required_keywords,
        required_fields=req.required_fields,
        regex_patterns=req.regex_patterns,
        expect_abstention=req.expect_abstention,
        expected_json_schema=req.expected_json_schema,
        similarity_threshold=req.similarity_threshold,
        groundedness_threshold=req.groundedness_threshold,
        min_words=req.min_words,
        max_words=req.max_words,
    )
    return evaluate(tc)
