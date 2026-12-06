"""
Real-time monitoring of live production traffic.

Your application sends each question/answer pair it serves to
``POST /monitor/events`` (or uses ``app.client.CheckpointClient``).  Every
event is graded with the same deterministic checks used offline, stored,
and folded into a rolling window.  When the window's pass rate falls below
the alert threshold an alert is raised: it is logged, exposed on
``GET /monitor/stats`` and the dashboard, and optionally POSTed to a webhook
(``MONITOR_WEBHOOK_URL``).
"""

from __future__ import annotations

import logging
import os
import threading
from collections import Counter

import httpx

from app.evaluator import evaluate
from app.schemas import (
    EvalStatus,
    MonitorEvent,
    MonitorRecord,
    MonitorStats,
    TestCase,
)
from app.stats import wilson_interval
from app.storage import Storage

logger = logging.getLogger(__name__)


class Monitor:
    """Grades live events and tracks rolling quality per app."""

    def __init__(
        self,
        storage: Storage,
        *,
        window: int | None = None,
        threshold: float | None = None,
        min_events: int | None = None,
        webhook_url: str | None = None,
    ) -> None:
        self.storage = storage
        self.window = window or int(os.getenv("MONITOR_WINDOW", "100"))
        self.threshold = threshold if threshold is not None else float(
            os.getenv("MONITOR_ALERT_THRESHOLD", "0.8")
        )
        self.min_events = min_events or int(os.getenv("MONITOR_MIN_EVENTS", "10"))
        self.webhook_url = webhook_url if webhook_url is not None else os.getenv("MONITOR_WEBHOOK_URL")
        self._alerting: dict[str, bool] = {}
        self._lock = threading.Lock()

    # -- ingest ---------------------------------------------------------------

    def record(self, event: MonitorEvent) -> MonitorRecord:
        case = TestCase(
            id="live",
            input=event.input,
            context=event.context,
            expected_behavior="Live production traffic",
            actual_response=event.response,
            model=event.model or "unknown",
            checks=event.checks,
            required_keywords=event.required_keywords,
            required_fields=event.required_fields,
            regex_patterns=event.regex_patterns,
            expect_abstention=event.expect_abstention,
            expected_json_schema=event.expected_json_schema,
            groundedness_threshold=event.groundedness_threshold,
        )
        result = evaluate(case)
        record = MonitorRecord(
            app=event.app,
            status=result.status,
            failure_reasons=result.failure_reasons,
            latency_ms=event.latency_ms,
            model=event.model,
            input=event.input,
            response=event.response,
        )
        record.id = self.storage.save_monitor_event(record)
        self._update_alert(event.app)
        return record

    # -- stats ----------------------------------------------------------------

    def stats(self, app: str | None = None, window: int | None = None) -> MonitorStats:
        window = window or self.window
        events = self.storage.recent_monitor_events(app=app, limit=window)
        count = len(events)
        passed = sum(1 for e in events if e.status == EvalStatus.PASS)
        rate = passed / count if count else 1.0
        ci_low, ci_high = wilson_interval(passed, count)

        latencies = sorted(e.latency_ms for e in events if e.latency_ms is not None)
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else None
        p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1) + 0.5))] if latencies else None

        breakdown: Counter[str] = Counter()
        for e in events:
            for reason in e.failure_reasons:
                breakdown[reason.split(":")[0].split(" below")[0]] += 1

        alert = count >= self.min_events and rate < self.threshold
        reason = (
            f"Pass rate {rate:.1%} over the last {count} events is below {self.threshold:.0%}"
            if alert else ""
        )

        failures = [e for e in events if e.status != EvalStatus.PASS][-10:]
        timeline = [
            {"id": e.id, "timestamp": e.timestamp, "status": e.status.value, "latency_ms": e.latency_ms}
            for e in events
        ]
        return MonitorStats(
            app=app,
            window=window,
            count=count,
            passed=passed,
            pass_rate=round(rate, 4),
            ci_low=ci_low,
            ci_high=ci_high,
            threshold=self.threshold,
            min_events=self.min_events,
            alert=alert,
            alert_reason=reason,
            avg_latency_ms=avg_latency,
            p95_latency_ms=p95,
            failure_breakdown=dict(breakdown.most_common()),
            recent_failures=list(reversed(failures)),
            timeline=timeline,
        )

    # -- alerting -------------------------------------------------------------

    def _update_alert(self, app: str) -> None:
        stats = self.stats(app=app)
        with self._lock:
            was = self._alerting.get(app, False)
            self._alerting[app] = stats.alert
        if stats.alert and not was:
            logger.warning("ALERT [%s]: %s", app, stats.alert_reason)
            self._notify(app, stats, firing=True)
        elif was and not stats.alert:
            logger.info("RESOLVED [%s]: pass rate back to %.1f%%", app, stats.pass_rate * 100)
            self._notify(app, stats, firing=False)

    def _notify(self, app: str, stats: MonitorStats, *, firing: bool) -> None:
        if not self.webhook_url:
            return
        state = "FIRING" if firing else "RESOLVED"
        text = (
            f"[LLM Checkpoint] {state} for '{app}': "
            + (stats.alert_reason or f"pass rate recovered to {stats.pass_rate:.1%}")
        )
        try:
            httpx.post(
                self.webhook_url,
                json={"text": text, "app": app, "state": state, "pass_rate": stats.pass_rate},
                timeout=5,
            )
        except httpx.HTTPError as exc:
            logger.error("Alert webhook failed: %s", exc)
