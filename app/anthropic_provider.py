"""
Claude provider, built on the official Anthropic Python SDK.

Optional: install with ``pip install anthropic``.  Credentials come from the
environment (``ANTHROPIC_API_KEY``, or a profile from ``ant auth login``).

Refusal fallbacks
-----------------
For models that support it, requests opt in to server-side refusal
fallbacks: if the model declines for safety reasons, the API re-runs the
request on a fallback model inside the same call.  The model that actually
answered is recorded as ``served_model`` on every result, so an evaluation
never silently mixes models without it being visible.  Set
``ANTHROPIC_FALLBACKS=off`` to evaluate the chosen model strictly.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from app.provider import Generation, LLMProvider, ProviderError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = frozenset({
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
})


class AnthropicProvider(LLMProvider):
    """Calls Claude through the Messages API."""

    def __init__(
        self,
        model: str | None = None,
        *,
        client: Any | None = None,
        max_tokens: int = 16000,
        effort: str | None = None,
        fallbacks: bool | None = None,
    ) -> None:
        self._model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self._max_tokens = max_tokens
        self._effort = effort or os.getenv("ANTHROPIC_EFFORT") or None
        if fallbacks is None:
            fallbacks = os.getenv("ANTHROPIC_FALLBACKS", "on").lower() not in ("off", "0", "false")
        self._fallbacks = fallbacks and self._model in _FALLBACK_MODELS

        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ProviderError(
                    "The anthropic provider needs the SDK: pip install anthropic"
                ) from exc
            timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "120"))
            client = anthropic.Anthropic(timeout=timeout)
        self._client = client

    def name(self) -> str:
        return f"anthropic/{self._model}"

    def complete(self, prompt: str, *, model: str | None = None) -> Generation:
        chosen = model or self._model
        params: dict[str, Any] = {
            "model": chosen,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._effort:
            params["output_config"] = {"effort": self._effort}

        start = time.perf_counter()
        if self._fallbacks and chosen in _FALLBACK_MODELS:
            response = self._client.beta.messages.create(
                betas=[_FALLBACK_BETA], fallbacks="default", **params
            )
        else:
            response = self._client.messages.create(**params)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        if response.stop_reason == "refusal":
            # Recorded as an empty answer: checks see a refusal, nothing is invented.
            category = getattr(getattr(response, "stop_details", None), "category", None)
            logger.warning("Claude declined the request (category=%s)", category)
            text = ""
        else:
            text = "".join(b.text for b in response.content if b.type == "text")

        usage = response.usage
        return Generation(
            text=text,
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            served_model=getattr(response, "model", chosen),
            stop_reason=response.stop_reason,
        )

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        return self.complete(prompt, model=model).text
