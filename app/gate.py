"""
Quality gate — turns a regression report into a pass/fail decision for CI.

Typical use in a pipeline: run the baseline and the candidate, then
``llm-checkpoint gate --baseline <id> --current <id>``; the command exits
with status 1 when the gate fails, which fails the CI job.
"""

from __future__ import annotations

from typing import Literal

from app.schemas import GateResult, RegressionReport, RunSummary


def evaluate_gate(
    report: RegressionReport,
    current: RunSummary,
    *,
    max_regressions: int = 0,
    fail_on: Literal["any", "significant"] = "any",
    min_pass_rate: float | None = None,
    max_pass_rate_drop: float | None = None,
    max_new_flaky: int | None = None,
) -> GateResult:
    """Decide whether the current run is good enough to ship.

    fail_on="significant" ignores per-case drops that a Fisher exact test
    attributes to noise, but fails when the run-level pass rate drops
    significantly (many small per-case drops add up).  Regressions from
    single-attempt runs cannot be tested statistically, so they always count.
    """
    reasons: list[str] = []

    if fail_on == "significant":
        counted = [r for r in report.regressions if r.significant is not False]
    else:
        counted = list(report.regressions)
    if len(counted) > max_regressions:
        ids = ", ".join(r.test_case_id for r in counted)
        reasons.append(
            f"{len(counted)} regression(s) exceed the allowed {max_regressions}: {ids}"
        )

    if (
        fail_on == "significant"
        and report.overall_p_value is not None
        and (report.pass_rate_delta or 0) < 0
        and report.overall_p_value < report.alpha
    ):
        reasons.append(
            f"Overall pass rate dropped {-(report.pass_rate_delta or 0):.1%} "
            f"(statistically significant, p={report.overall_p_value:.3f})"
        )

    if min_pass_rate is not None and current.pass_rate < min_pass_rate:
        reasons.append(
            f"Pass rate {current.pass_rate:.1%} is below the minimum {min_pass_rate:.1%}"
        )

    if (
        max_pass_rate_drop is not None
        and report.pass_rate_delta is not None
        and -report.pass_rate_delta > max_pass_rate_drop
    ):
        reasons.append(
            f"Pass rate dropped {-report.pass_rate_delta:.1%} "
            f"(allowed {max_pass_rate_drop:.1%})"
        )

    if max_new_flaky is not None and len(report.new_flaky) > max_new_flaky:
        reasons.append(
            f"{len(report.new_flaky)} newly flaky case(s) exceed the allowed "
            f"{max_new_flaky}: {', '.join(report.new_flaky)}"
        )

    return GateResult(passed=not reasons, reasons=reasons, report=report)
