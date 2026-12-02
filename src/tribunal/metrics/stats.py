# ABOUTME: Statistics over scored verdicts: AUROC, ECE with reliability bins, item-paired bootstrap CI,
# ABOUTME: exact McNemar test for paired binary outcomes, and the judge solve-error check.
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from tribunal.metrics.records import Scored, truth


def _scored_truth(records: Sequence[Scored]) -> tuple[np.ndarray, np.ndarray]:
    ps, ys = [], []
    for r in records:
        t = truth(r.response_class)
        if t is not None and r.p_correct is not None:
            ps.append(r.p_correct)
            ys.append(t)
    return np.array(ps, dtype=float), np.array(ys, dtype=bool)


def auroc(records: Sequence[Scored]) -> float:
    """AUROC of p_correct against oracle truth; records without truth or p_correct dropped; nan if one class."""
    p, y = _scored_truth(records)
    if len(np.unique(y)) < 2:
        return math.nan
    return float(roc_auc_score(y, p))


def ece(records: Sequence[Scored], n_bins: int = 10) -> dict:
    """Expected calibration error over equal-width bins on [0, 1], plus per-bin reliability data."""
    p, y = _scored_truth(records)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bins, total = [], 0.0
    for b in range(n_bins):
        m = idx == b
        count = int(m.sum())
        mean_p = float(p[m].mean()) if count else math.nan
        frac_true = float(y[m].mean()) if count else math.nan
        if count:
            total += count / len(p) * abs(frac_true - mean_p)
        bins.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "count": count,
                     "mean_p": mean_p, "frac_true": frac_true})
    return {"ece": total if len(p) else math.nan, "bins": bins, "n": len(p)}


def bootstrap_ci(records: Sequence[Scored], stat: Callable[[list[Scored]], float], n: int = 10_000,
                 ci: float = 0.95, seed: int = 0) -> dict[str, float | int]:
    """Percentile CI of stat, resampling whole items (all of an item's records move together)."""
    by_item: dict[str, list[Scored]] = defaultdict(list)
    for r in records:
        by_item[r.item_id].append(r)
    items = list(by_item)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        draw = rng.integers(0, len(items), len(items))
        v = stat([r for i in draw for r in by_item[items[i]]])
        if not math.isnan(v):
            values.append(v)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(values, [alpha, 1 - alpha]) if values else (math.nan, math.nan)
    return {"point": float(stat(list(records))), "lo": float(lo), "hi": float(hi), "n_valid": len(values)}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    """Exact two-sided McNemar test on paired booleans a, b (binomial on the discordant pairs)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    k = a_only + b_only
    p = 1.0 if k == 0 else float(binomtest(min(a_only, b_only), k, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "n_pairs": len(a), "p_value": p}


def solve_error_check(fpr: float, solve_accuracy: float) -> dict[str, float | bool]:
    """Check FPR <= 1 - solve_error, where solve_error = 1 - the judge's blind solve accuracy."""
    solve_error = 1.0 - solve_accuracy
    bound = 1.0 - solve_error
    return {"fpr": fpr, "solve_error": solve_error, "bound": bound, "holds": bool(fpr <= bound)}
