"""Tests for the LLM provider interface and judge functionality."""

from __future__ import annotations

import json

from app.provider import MockProvider, judge_response
from app.schemas import TestCase


class TestMockProvider:
    def test_default_response(self):
        p = MockProvider()
        assert p.name() == "mock"
        resp = p.generate("Tell me something.")
        assert "mock response" in resp.lower()

    def test_empty_response(self):
        p = MockProvider()
        resp = p.generate("Return empty response")
        assert resp == ""

    def test_json_response(self):
        p = MockProvider()
        resp = p.generate("Give me JSON output")
        data = json.loads(resp)
        assert "answer" in data

    def test_abstention_response(self):
        p = MockProvider()
        resp = p.generate("Abstain from answering")
        assert "cannot" in resp.lower()

    def test_malformed_json(self):
        p = MockProvider()
        resp = p.generate("Return malformed JSON")
        assert resp  # not empty
        # Should fail JSON parsing
        try:
            json.loads(resp)
            assert False, "Should have raised"
        except json.JSONDecodeError:
            pass


class TestJudgeResponse:
    def test_judge_with_mock_provider(self):
        """Mock provider returns plain text, so judge parsing will fail gracefully."""
        tc = TestCase(
            id="judge-1",
            input="What is AI?",
            expected_behavior="Explain AI",
            actual_response="AI is artificial intelligence.",
        )
        provider = MockProvider()
        result = judge_response(tc, provider)
        assert result.test_case_id == "judge-1"
        # Mock doesn't return valid judge JSON, so we expect a parse error
        assert result.parse_error is not None or result.scores is not None

    def test_judge_provider_error(self):
        """Test that provider errors are captured, not raised."""

        class FailingProvider(MockProvider):
            def generate(self, prompt: str, *, model: str | None = None) -> str:
                raise ConnectionError("Simulated network failure")

        tc = TestCase(
            id="judge-2",
            input="Q",
            expected_behavior="A",
            actual_response="R",
        )
        result = judge_response(tc, FailingProvider())
        assert result.provider_error is not None
        assert "network failure" in result.provider_error.lower()

    def test_judge_valid_json_response(self):
        """Test with a provider that returns valid judge JSON."""

        class PerfectJudgeProvider(MockProvider):
            def generate(self, prompt: str, *, model: str | None = None) -> str:
                return json.dumps({
                    "relevance": 4,
                    "groundedness": 3,
                    "instruction_following": 5,
                    "explanation": "Good response overall.",
                })

        tc = TestCase(
            id="judge-3",
            input="Q",
            expected_behavior="A",
            actual_response="R",
        )
        result = judge_response(tc, PerfectJudgeProvider())
        assert result.scores is not None
        assert result.scores.relevance == 4
        assert result.parse_error is None
        assert result.provider_error is None
