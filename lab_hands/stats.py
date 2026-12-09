"""Small binomial-proportion helpers shared by the benchmark harnesses."""

from __future__ import annotations

import math
from typing import Tuple


def wilson_interval(successes: int, n: int, *, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score interval `(lo, hi)` for a binomial proportion `successes / n` (fractions in `[0, 1]`).

    Returns `(0.0, 1.0)` when `n == 0`.
    """
    k = int(successes)
    n_i = int(n)
    if n_i < 0 or k < 0 or k > n_i:
        raise ValueError(f"Expected 0 <= successes <= n, got successes={k}, n={n_i}")
    if n_i == 0:
        return 0.0, 1.0
    p_hat = k / n_i
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n_i
    center = (p_hat + z2 / (2.0 * n_i)) / denom
    half = (float(z) / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n_i + z2 / (4.0 * n_i * n_i))
    return max(0.0, center - half), min(1.0, center + half)


def wilson_interval_pct(successes: int, n: int, *, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score interval expressed in percent, rounded to 2 decimals."""
    lo, hi = wilson_interval(successes, n, z=z)
    return round(100.0 * lo, 2), round(100.0 * hi, 2)


def intervals_overlap(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """True when closed intervals `a` and `b` share at least one point."""
    return not (a[1] < b[0] or b[1] < a[0])


__all__ = ["intervals_overlap", "wilson_interval", "wilson_interval_pct"]
