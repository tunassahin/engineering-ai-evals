"""Uncertainty for a benchmark whose tasks come in related groups.

The three variants of a base task share a beam, so 300 answers are not 300
independent observations. Per variant there is one answer per base task and
the usual interval applies; gaps are paired; anything pooled over variants is
counted per base task. No interval here collapses to zero width when a model
gets everything right, which is where bootstrap intervals do.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Z = 1.959963984540054        # 95 %


def wilson(p: float, n: float, z: float = Z) -> tuple[float, float]:
    """Wilson score interval for a share p seen in n independent trials."""
    if n <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, min(p, mid - half)), min(1.0, max(p, mid + half))      # round-off at 0 and 1


def paired_difference(a: Sequence[bool], b: Sequence[bool], z: float = Z) -> tuple[float, float, float]:
    """Share right in a minus share right in b, for the same tasks, with Newcombe's
    interval for paired proportions (1998, method 10)."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two non-empty lists of the same length")
    both = sum(x and y for x, y in zip(a, b))
    only_a, only_b = sum(a) - both, sum(b) - both
    none = n - both - only_a - only_b
    p1, p2 = sum(a) / n, sum(b) / n
    l1, u1 = wilson(p1, n, z)
    l2, u2 = wilson(p2, n, z)
    prod = (both + only_a) * (only_b + none) * (both + only_b) * (only_a + none)
    phi = 0.0
    if prod:
        num = both * none - only_a * only_b
        if num > 0:                                          # Newcombe's continuity correction
            num = max(num - n / 2, 0)
        phi = num / math.sqrt(prod)
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return d, max(-1.0, min(d, lo)), min(1.0, max(d, hi))


def grouped_share(groups: Sequence[Sequence[bool]], z: float = Z) -> tuple[float, float, float]:
    """Share right over all answers, counting related answers for what they are worth:
    a Wilson interval with the effective number of trials, between groups and answers."""
    k, m = len(groups), sum(map(len, groups))
    p = sum(map(sum, groups)) / m
    n = float(k)
    if k > 1 and 0 < p < 1:
        var = k / (k - 1) * sum((sum(g) - p * len(g)) ** 2 for g in groups) / m ** 2
        if var > 0:
            n = min(float(m), max(float(k), p * (1 - p) / var))
        else:
            n = float(m)
    return (p, *wilson(p, n, z))


def sign_test(diffs: Sequence[float]) -> float:
    """Exact two-sided p-value that positive and negative differences are equally likely."""
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = up + down
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
