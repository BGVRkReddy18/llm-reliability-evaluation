"""
LLM provider interface and optional Ollama integration.

The provider abstraction lets the framework call real LLM APIs when
available, while defaulting to a deterministic mock for offline testing.
"""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod

import httpx

from app.schemas import JudgeResult, JudgeScore, TestCase

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, *, model: str | None = None) -> str:
        """Generate a completion for the given prompt."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...


class MockProvider(LLMProvider):
    """Deterministic mock provider for offline testing.

    Returns predictable responses based on keywords in the prompt so that
    evaluation tests are repeatable without network access.
    """

    def name(self) -> str:
        return "mock"

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        lower = prompt.lower()
        # Simulate different response types based on prompt content
        if "empty" in lower:
            return ""
        if "malformed" in lower or "invalid json" in lower:
            return "{ broken json"
        if "json" in lower:
            return json.dumps({
                "answer": "This is a mock answer.",
                "confidence": 0.85,
                "source": "mock-provider",
            })
        if "abstain" in lower or "insufficient" in lower:
            return "I cannot answer this question due to insufficient context."
        if "capital" in lower and "france" in lower:
            return "The capital of France is Paris."
        if "python" in lower:
            return "Python is a high-level programming language known for its readability."
        return "This is a mock response from the deterministic test provider."


class OllamaProvider(LLMProvider):
    """Optional provider for locally running Ollama models.

    Requires Ollama to be running at OLLAMA_BASE_URL.  This provider is
    only used when explicitly requested — all tests default to MockProvider.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self._base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._model = model or os.getenv("OLLAMA_MODEL", "llama3")
        self._timeout = timeout or float(os.getenv("LLM_REQUEST_TIMEOUT", "30"))

    def name(self) -> str:
        return f"ollama/{self._model}"

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        chosen_model = model or self._model
        url = f"{self._base_url}/api/generate"
        payload = {
            "model": chosen_model,
            "prompt": prompt,
            "stream": False,
        }
        try:
            resp = httpx.post(url, json=payload, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except httpx.TimeoutException:
            logger.error("Ollama request timed out after %.0fs", self._timeout)
            raise
        except httpx.HTTPError as exc:
            logger.error("Ollama HTTP error: %s", exc)
            raise


# ---------------------------------------------------------------------------
# Judge helper
# ---------------------------------------------------------------------------

_JUDGE_PROMPT_TEMPLATE = """You are an evaluation judge for an AI assistant.  Score the
following response on three dimensions using integers from 1 (worst) to 5 (best).

Respond ONLY with valid JSON matching this schema:
{{
  "relevance": <int 1-5>,
  "groundedness": <int 1-5>,
  "instruction_following": <int 1-5>,
  "explanation": "<brief reasoning>"
}}

### Question
{question}

### Context (if any)
{context}

### Expected Behavior
{expected}

### Model Response
{response}
"""


def judge_response(
    test_case: TestCase,
    provider: LLMProvider,
    *,
    model: str | None = None,
) -> JudgeResult:
    """Use an LLM provider as a judge to score a model response.

    Returns a JudgeResult.  On provider or parsing errors the result will
    contain the error information rather than raising an exception.

    IMPORTANT: Judge scores are subjective *estimates* produced by another
    LLM.  They should not be treated as ground truth.
    """
    prompt = _JUDGE_PROMPT_TEMPLATE.format(
        question=test_case.input,
        context=test_case.context or "None",
        expected=test_case.expected_behavior,
        response=test_case.actual_response or "",
    )

    start = time.perf_counter()
    try:
        raw = provider.generate(prompt, model=model)
    except Exception as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        return JudgeResult(
            test_case_id=test_case.id,
            provider_error=str(exc),
            duration_ms=round(duration_ms, 3),
        )

    duration_ms = (time.perf_counter() - start) * 1000
    try:
        scores = JudgeScore(**json.loads(raw))
        return JudgeResult(
            test_case_id=test_case.id,
            scores=scores,
            raw_response=raw,
            duration_ms=round(duration_ms, 3),
        )
    except (json.JSONDecodeError, Exception) as exc:
        return JudgeResult(
            test_case_id=test_case.id,
            raw_response=raw,
            parse_error=str(exc),
            duration_ms=round(duration_ms, 3),
        )
