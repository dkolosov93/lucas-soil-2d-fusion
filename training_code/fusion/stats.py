"""Corrected repeated k-fold t-test and Holm correction."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def corrected_ttest(d: np.ndarray, test_train_ratio: float) -> float:
    """Two-sided p-value for the paired fold differences d (Nadeau and Bengio 2003; Bouckaert and Frank 2004)."""
    d = np.asarray(d, dtype=float)
    se = math.sqrt((1.0 / len(d) + test_train_ratio) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(d.mean() / se), df=len(d) - 1))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    out, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out
