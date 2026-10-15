"""Tests for the deterministic evaluation engine."""

from __future__ import annotations

from app.evaluator import evaluate
from app.schemas import CheckType, EvalStatus, TestCase


class TestNonEmptyCheck:
    def test_non_empty_passes(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="answer",
            actual_response="Hello", checks=[CheckType.NON_EMPTY],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_empty_response_fails(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="answer",
            actual_response="", checks=[CheckType.NON_EMPTY],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL
        assert any("empty" in r.lower() for r in result.failure_reasons)

    def test_whitespace_only_fails(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="answer",
            actual_response="   \n  ", checks=[CheckType.NON_EMPTY],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_none_response_fails(self):
        tc = TestCase(
            id="t4", input="Q", expected_behavior="answer",
            actual_response=None, checks=[CheckType.NON_EMPTY],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL


class TestValidJsonCheck:
    def test_valid_json_passes(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="JSON",
            actual_response='{"a": 1}', checks=[CheckType.VALID_JSON],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_invalid_json_fails(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="JSON",
            actual_response="{ broken", checks=[CheckType.VALID_JSON],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_plain_text_fails(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="JSON",
            actual_response="just text", checks=[CheckType.VALID_JSON],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL


class TestRequiredKeywordsCheck:
    def test_keywords_present(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="answer",
            actual_response="The capital is Paris, France.",
            checks=[CheckType.REQUIRED_KEYWORDS],
            required_keywords=["Paris", "France"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_keywords_missing(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="answer",
            actual_response="The capital is London.",
            checks=[CheckType.REQUIRED_KEYWORDS],
            required_keywords=["Paris"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL
        assert any("Missing keywords" in r for r in result.failure_reasons)

    def test_case_insensitive(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="answer",
            actual_response="paris is the capital",
            checks=[CheckType.REQUIRED_KEYWORDS],
            required_keywords=["Paris"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS


class TestRequiredFieldsCheck:
    def test_all_fields_present(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="JSON",
            actual_response='{"name": "Alice", "age": 30}',
            checks=[CheckType.REQUIRED_FIELDS],
            required_fields=["name", "age"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_missing_field(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="JSON",
            actual_response='{"name": "Alice"}',
            checks=[CheckType.REQUIRED_FIELDS],
            required_fields=["name", "age"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_non_json_response(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="JSON",
            actual_response="not json",
            checks=[CheckType.REQUIRED_FIELDS],
            required_fields=["name"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL


class TestAbstentionCheck:
    def test_expected_abstention_with_refusal(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="abstain",
            actual_response="I cannot answer this question.",
            checks=[CheckType.ABSTENTION], expect_abstention=True,
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_expected_abstention_with_empty(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="abstain",
            actual_response="",
            checks=[CheckType.ABSTENTION], expect_abstention=True,
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_expected_abstention_but_answered(self):
        """Model should abstain but provided a confident answer instead."""
        tc = TestCase(
            id="t3", input="Q", expected_behavior="abstain",
            actual_response="The answer is definitely 42.",
            checks=[CheckType.ABSTENTION], expect_abstention=True,
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_unexpected_abstention(self):
        tc = TestCase(
            id="t4", input="Q", expected_behavior="answer",
            actual_response="I don't know the answer.",
            checks=[CheckType.ABSTENTION], expect_abstention=False,
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL


class TestSchemaComplianceCheck:
    def test_valid_schema(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="JSON",
            actual_response='{"name": "Alice", "age": 30}',
            checks=[CheckType.SCHEMA_COMPLIANCE],
            expected_json_schema={
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
            },
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS

    def test_wrong_type(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="JSON",
            actual_response='{"name": 123}',
            checks=[CheckType.SCHEMA_COMPLIANCE],
            expected_json_schema={
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_no_schema_skips(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="JSON",
            actual_response='{"anything": true}',
            checks=[CheckType.SCHEMA_COMPLIANCE],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS  # skipped = pass


class TestMultipleChecks:
    def test_all_pass(self):
        tc = TestCase(
            id="t1", input="Q", expected_behavior="answer",
            actual_response='{"answer": "Paris"}',
            checks=[CheckType.NON_EMPTY, CheckType.VALID_JSON, CheckType.REQUIRED_FIELDS],
            required_fields=["answer"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.PASS
        assert len(result.checks) == 3

    def test_one_fails(self):
        tc = TestCase(
            id="t2", input="Q", expected_behavior="answer",
            actual_response='{"answer": "Paris"}',
            checks=[CheckType.NON_EMPTY, CheckType.REQUIRED_FIELDS],
            required_fields=["answer", "source"],
        )
        result = evaluate(tc)
        assert result.status == EvalStatus.FAIL

    def test_duration_is_recorded(self):
        tc = TestCase(
            id="t3", input="Q", expected_behavior="answer",
            actual_response="Hello", checks=[CheckType.NON_EMPTY],
        )
        result = evaluate(tc)
        assert result.duration_ms >= 0
