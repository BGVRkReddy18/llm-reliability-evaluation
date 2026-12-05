"""
LLM provider interface and optional Ollama integration.

The provider abstraction lets the framework call real LLM APIs when
available, while defaulting to a deterministic mock for offline testing.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx

from app.schemas import JudgeResult, JudgeScore, TestCase

logger = logging.getLogger(__name__)


@dataclass
class Generation:
    """One model completion plus the metadata the framework records.

    Token counts are ``None`` unless the provider reported them: they are
    never estimated or invented.
    """

    text: str
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    served_model: str | None = None
    stop_reason: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def token_usage(self) -> dict[str, int] | None:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        usage = {
            "input_tokens": self.input_tokens or 0,
            "output_tokens": self.output_tokens or 0,
        }
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        return usage


class ProviderError(RuntimeError):
    """Raised when a provider is misconfigured or a call fails."""


class LLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, *, model: str | None = None) -> str:
        """Generate a completion for the given prompt."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...

    def complete(self, prompt: str, *, model: str | None = None) -> Generation:
        """Generate a completion and return it with timing metadata.

        Providers that can report token usage override this.
        """
        start = time.perf_counter()
        text = self.generate(prompt, model=model)
        return Generation(
            text=text,
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            served_model=model or self.name(),
        )


class MockProvider(LLMProvider):
    """Deterministic mock provider for offline testing.

    Returns predictable responses based on keywords in the prompt so that
    evaluation tests are repeatable without network access.

    ``flakiness`` (0-1) makes a share of calls return a vague non-answer,
    simulating the run-to-run variance of a real model.  The sequence is
    reproducible for a given ``seed``.
    """

    VAGUE_ANSWER = "I'm not sure about that."

    def __init__(self, flakiness: float = 0.0, seed: int = 0) -> None:
        if not 0.0 <= flakiness <= 1.0:
            raise ValueError("flakiness must be between 0 and 1")
        self.flakiness = flakiness
        self.seed = seed
        self._calls: dict[str, int] = {}
        self._lock = threading.Lock()

    def name(self) -> str:
        return "mock"

    def _is_flaky_call(self, prompt: str) -> bool:
        if self.flakiness <= 0:
            return False
        with self._lock:
            n = self._calls.get(prompt, 0)
            self._calls[prompt] = n + 1
        return random.Random(f"{self.seed}:{prompt}:{n}").random() < self.flakiness

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        if self._is_flaky_call(prompt):
            return self.VAGUE_ANSWER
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
        if "red planet" in lower:
            return "Mars is known as the Red Planet."
        if "population" in lower and "mars" in lower:
            return "Mars has no permanent human population."
        if "hamlet" in lower:
            return "Hamlet was written by William Shakespeare."
        if "days" in lower and "week" in lower:
            return "There are 7 days in a week."
        return "This is a mock response from the deterministic test provider."


class OllamaProvider(LLMProvider):
    """Provider for locally running Ollama models.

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

    def complete(self, prompt: str, *, model: str | None = None) -> Generation:
        chosen_model = model or self._model
        url = f"{self._base_url}/api/generate"
        payload = {"model": chosen_model, "prompt": prompt, "stream": False}
        start = time.perf_counter()
        try:
            resp = httpx.post(url, json=payload, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException:
            logger.error("Ollama request timed out after %.0fs", self._timeout)
            raise
        except httpx.HTTPError as exc:
            logger.error("Ollama HTTP error: %s", exc)
            raise
        return Generation(
            text=data.get("response", ""),
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            served_model=data.get("model", chosen_model),
            stop_reason=data.get("done_reason"),
        )

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        return self.complete(prompt, model=model).text


class OpenAICompatibleProvider(LLMProvider):
    """Provider for any OpenAI-compatible Chat Completions endpoint.

    Works with OpenAI itself and with local servers that expose the same
    API (vLLM, LM Studio, llama.cpp server, ...).  Configure with
    OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self._base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._model = model or os.getenv("OPENAI_MODEL", "")
        self._timeout = timeout or float(os.getenv("LLM_REQUEST_TIMEOUT", "30"))
        if not self._model:
            raise ProviderError("Set OPENAI_MODEL or pass --model for the openai provider.")

    def name(self) -> str:
        return f"openai/{self._model}"

    def complete(self, prompt: str, *, model: str | None = None) -> Generation:
        chosen_model = model or self._model
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": chosen_model, "messages": [{"role": "user", "content": prompt}]}
        start = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            logger.error("OpenAI-compatible HTTP error: %s", exc)
            raise
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Generation(
            text=(choice.get("message") or {}).get("content") or "",
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            served_model=data.get("model", chosen_model),
            stop_reason=choice.get("finish_reason"),
        )

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        return self.complete(prompt, model=model).text


PROVIDER_NAMES = ("mock", "ollama", "openai", "anthropic")


def get_provider(
    name: str,
    *,
    model: str | None = None,
    flakiness: float = 0.0,
    seed: int = 0,
) -> LLMProvider:
    """Build a provider by name (mock, ollama, openai, anthropic)."""
    match name:
        case "mock":
            return MockProvider(flakiness=flakiness, seed=seed)
        case "ollama":
            return OllamaProvider(model=model)
        case "openai":
            return OpenAICompatibleProvider(model=model)
        case "anthropic":
            from app.anthropic_provider import AnthropicProvider

            return AnthropicProvider(model=model)
        case _:
            raise ProviderError(f"Unknown provider {name!r}. Choose from: {', '.join(PROVIDER_NAMES)}")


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
