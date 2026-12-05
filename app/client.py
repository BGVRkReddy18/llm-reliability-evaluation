"""
Tiny client for sending live traffic to the monitoring API.

Drop it into your own LLM application::

    from app.client import CheckpointClient

    checkpoint = CheckpointClient("http://127.0.0.1:8000", app="support-bot")
    answer = my_llm(question)
    checkpoint.record(question, answer, latency_ms=elapsed, required_keywords=["refund"])

``record`` never raises: monitoring must not break the application it
watches.  With ``background=True`` events are sent from a worker thread so
the user-facing request is not slowed down.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class CheckpointClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        app: str = "default",
        timeout: float = 5.0,
        background: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.app = app
        self._http = httpx.Client(timeout=timeout)
        self._queue: queue.Queue[dict[str, Any] | None] | None = None
        if background:
            self._queue = queue.Queue(maxsize=10_000)
            threading.Thread(target=self._drain, daemon=True).start()

    def record(self, input: str, response: str, **fields: Any) -> dict[str, Any] | None:
        payload = {"app": self.app, "input": input, "response": response, **fields}
        if self._queue is not None:
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                logger.warning("Checkpoint queue full; dropping event")
            return None
        return self._send(payload)

    def _send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        try:
            resp = self._http.post(f"{self.base_url}/monitor/events", json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Could not send monitoring event: %s", exc)
            return None

    def _drain(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                break
            self._send(item)

    def stats(self) -> dict[str, Any]:
        resp = self._http.get(f"{self.base_url}/monitor/stats", params={"app": self.app})
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        if self._queue is not None:
            self._queue.put(None)
        self._http.close()
