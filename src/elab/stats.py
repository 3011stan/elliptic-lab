"""Comparações pareadas entre seeds: t pareado bilateral, IC95, d_z de Cohen e Holm."""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1)) if n > 1 else float("nan")
    if n < 2 or sd == 0 or np.isnan(sd):
        p, low, high = (1.0 if mean == 0 else 0.0), mean, mean
    else:
        se = sd / np.sqrt(n)
        p = float(stats.ttest_rel(a, b).pvalue)
        h = float(stats.t.ppf(0.975, n - 1)) * se
        low, high = mean - h, mean + h
    return {"n": n, "mean_diff": mean, "ci95": [low, high], "p": p,
            "d_z": mean / sd if sd and not np.isnan(sd) else float("nan"),
            "positive_seeds": int((diff > 0).sum())}


def holm(pvalues: list[float], alpha: float = 0.05) -> list[float]:
    """p ajustados de Holm-Bonferroni (monótonos, limitados a 1)."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
