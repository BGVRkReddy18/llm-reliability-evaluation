"""
Small, dependency-free statistics helpers.

LLM outputs are non-deterministic, so a single PASS/FAIL is a noisy sample.
These helpers let the framework report pass rates with confidence intervals
and decide whether a drop between two runs is real or just noise.

Only the standard library is used (no scipy), so everything stays offline.
"""

from __future__ import annotations

import math


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%).

    Behaves well for small samples and for proportions near 0 or 1, unlike
    the naive normal approximation.
    """
    if trials <= 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = (z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))) / denom
    return (max(0.0, round(centre - half, 4)), min(1.0, round(centre + half, 4)))


def _hypergeom_pmf(k: int, n1: int, n2: int, m: int) -> float:
    """P(X = k) where X ~ Hypergeometric(population n1+n2, successes m, draws n1)."""
    return math.comb(m, k) * math.comb(n1 + n2 - m, n1 - k) / math.comb(n1 + n2, n1)


def fisher_exact(a_pass: int, a_total: int, b_pass: int, b_total: int) -> float:
    """Two-sided Fisher exact test p-value for a 2x2 table.

    Compares pass counts of group A (a_pass / a_total) against group B.
    Exact, so it is valid for the small per-case sample sizes typical of
    repeated LLM evaluations (e.g. 5 attempts per case).
    """
    if a_total <= 0 or b_total <= 0:
        return 1.0
    m = a_pass + b_pass  # total passes
    lo = max(0, m - b_total)
    hi = min(a_total, m)
    observed = _hypergeom_pmf(a_pass, a_total, b_total, m)
    p = 0.0
    for k in range(lo, hi + 1):
        pk = _hypergeom_pmf(k, a_total, b_total, m)
        if pk <= observed * (1 + 1e-9):
            p += pk
    return min(1.0, p)


def two_proportion_z_test(a_pass: int, a_total: int, b_pass: int, b_total: int) -> float:
    """Two-sided p-value for H0: both groups share the same pass rate.

    Used for run-level comparisons where sample sizes are larger.
    """
    if a_total <= 0 or b_total <= 0:
        return 1.0
    p_pool = (a_pass + b_pass) / (a_total + b_total)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / a_total + 1 / b_total))
    if se == 0:
        return 1.0
    z = (a_pass / a_total - b_pass / b_total) / se
    return math.erfc(abs(z) / math.sqrt(2))
