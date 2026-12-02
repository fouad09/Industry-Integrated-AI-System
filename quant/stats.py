"""Hypothesis tests for monthly signal series: t-tests, a block bootstrap and multiple-comparison correction.

The monthly rank-IC and return series are short (about 125 points) and can be autocorrelated, so the
helpers report the lag-1 autocorrelation and the bootstrap resamples blocks of consecutive months.
Every test here is two-sided: the null is "no effect", and a positive and a negative effect both count
against it.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


def mean_test(s: pd.Series, popmean: float = 0.0) -> dict:
    """One-sample t-test of H0: the mean equals ``popmean``."""
    s = s.dropna()
    n = len(s)
    if n < 3 or s.std() == 0:
        return {"n": n, "mean": float(s.mean()) if n else np.nan, "t": np.nan, "p": np.nan}
    res = stats.ttest_1samp(s, popmean)
    return {"n": n, "mean": float(s.mean()), "t": float(res.statistic), "p": float(res.pvalue)}


def paired_test(a: pd.Series, b: pd.Series) -> dict:
    """Paired t-test of H0: mean(a - b) = 0, on the months both series have."""
    out = mean_test((a - b).dropna())
    out["mean_diff"] = out.pop("mean")
    return out


def autocorr1(s: pd.Series) -> float:
    """Lag-1 autocorrelation: values far from 0 mean the t-test's independence assumption is strained."""
    s = s.dropna()
    return float(s.autocorr(1)) if len(s) > 3 else np.nan


def block_bootstrap_ci(
    s: pd.Series,
    stat: Callable[[np.ndarray], np.ndarray] = lambda a: a.mean(axis=1),
    block: int = 3,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile confidence interval of ``stat`` from a circular block bootstrap.

    ``stat`` maps a (n_boot, n) array of resampled series to one value per row. Resampling blocks of
    ``block`` consecutive months keeps short-range autocorrelation that a plain bootstrap would destroy.
    """
    x = s.dropna().to_numpy()
    n = len(x)
    if n < 2 * block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    lo, hi = np.percentile(stat(x[idx]), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def holm_adjust(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values, which control the family-wise error rate across the tests in ``p``.

    Testing several signals (or several portfolio sizes) and reporting the best one overstates the
    evidence: with m tests, the smallest raw p-value is multiplied by m, the next by m - 1, and so on.
    """
    p = p.astype(float)
    ordered = p.dropna().sort_values()
    m = len(ordered)
    adjusted = (ordered * (m - np.arange(m))).cummax().clip(upper=1.0)
    return adjusted.reindex(p.index)


def information_ratio(a: np.ndarray) -> np.ndarray:
    """Annualised mean over standard deviation of each resampled monthly series (row)."""
    return a.mean(axis=1) / a.std(axis=1, ddof=1) * np.sqrt(12)
