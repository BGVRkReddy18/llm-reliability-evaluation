"""Tests for Pydantic schemas — valid and invalid inputs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import (
    CheckType,
    EvaluateRequest,
    EvaluationResult,
    JudgeScore,
    TestCase,
)


class TestTestCaseSchema:
    def test_valid_minimal(self):
        tc = TestCase(id="t1", input="Hello", expected_behavior="Greet")
        assert tc.id == "t1"
        assert tc.checks == [CheckType.NON_EMPTY]

    def test_valid_full(self):
        tc = TestCase(
            id="t-full",
            input="Q",
            context="ctx",
            expected_behavior="answer",
            actual_response="A",
            prompt_version="v2",
            model="gpt-4",
            checks=[CheckType.NON_EMPTY, CheckType.VALID_JSON],
            required_keywords=["hello"],
        )
        assert tc.prompt_version == "v2"

    def test_missing_required_field(self):
        with pytest.raises(ValidationError):
            TestCase(id="t1", input="Q")  # missing expected_behavior

    def test_empty_id_rejected(self):
        with pytest.raises(ValidationError):
            TestCase(id="", input="Q", expected_behavior="answer")

    def test_id_with_space_rejected(self):
        with pytest.raises(ValidationError):
            TestCase(id="bad id", input="Q", expected_behavior="answer")

    def test_empty_input_rejected(self):
        with pytest.raises(ValidationError):
            TestCase(id="t1", input="", expected_behavior="answer")


class TestJudgeScoreSchema:
    def test_valid(self):
        s = JudgeScore(relevance=5, groundedness=3, instruction_following=4, explanation="Good")
        assert s.relevance == 5

    def test_out_of_range(self):
        with pytest.raises(ValidationError):
            JudgeScore(relevance=6, groundedness=3, instruction_following=4)

    def test_zero_rejected(self):
        with pytest.raises(ValidationError):
            JudgeScore(relevance=0, groundedness=3, instruction_following=4)


class TestEvaluateRequestSchema:
    def test_valid(self):
        r = EvaluateRequest(
            test_case_id="t1", input="Hi", expected_behavior="greet"
        )
        assert r.model == "mock"

    def test_missing_input(self):
        with pytest.raises(ValidationError):
            EvaluateRequest(test_case_id="t1", expected_behavior="greet")


class TestEvaluationResultSchema:
    def test_auto_generated_fields(self):
        r = EvaluationResult(
            test_case_id="t1", prompt_version="v1", model="mock", status="pass"
        )
        assert r.run_id  # auto-generated
        assert r.timestamp  # auto-generated
        assert r.token_usage is None
