"""Conformal quantile utilities."""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(residuals: np.ndarray, coverage: float, *, correction: bool = True) -> float:
    """Return the finite-sample conformal quantile for absolute residuals.

    For ``n`` exchangeable calibration residuals, coverage probability
    ``1 - alpha`` uses order statistic ``k = ceil((n + 1) * (1 - alpha))``
    (clamped to ``n``), not linear interpolation between sample quantiles.

    ``residuals`` are absolute errors.  With ``correction=False`` this falls back
    to an ordinary sample quantile.
    """
    values = np.sort(np.asarray(residuals, dtype=float).ravel())
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no finite residuals")
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    if not correction:
        return float(np.quantile(values, coverage))
    n = int(values.size)
    k = int(math.ceil((n + 1) * coverage))
    k = min(max(k, 1), n)
    return float(values[k - 1])
