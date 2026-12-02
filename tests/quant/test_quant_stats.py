import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quant.stats import autocorr1, block_bootstrap_ci, holm_adjust, information_ratio, mean_test, paired_test


def _series(mean=0.0, n=120, seed=0, scale=1.0):
    return pd.Series(np.random.default_rng(seed).normal(mean, scale, n))


def test_mean_test_matches_scipy_and_flags_a_real_effect():
    s = _series(mean=0.5)
    ref = stats.ttest_1samp(s, 0.0)
    out = mean_test(s)
    assert out["t"] == pytest.approx(ref.statistic) and out["p"] == pytest.approx(ref.pvalue) and out["n"] == 120
    assert out["p"] < 0.001
    assert mean_test(_series(mean=0.0, seed=3))["p"] > 0.05  # no effect: not rejected


def test_mean_test_handles_short_and_constant_series():
    assert np.isnan(mean_test(pd.Series([1.0, 2.0]))["p"])
    assert np.isnan(mean_test(pd.Series([0.2] * 10))["p"])


def test_paired_test_uses_the_difference_month_by_month():
    a = _series(mean=0.0, seed=1)
    b = a - 0.3 + _series(mean=0.0, seed=2, scale=0.05)  # b is a shifted copy of a with small noise
    out = paired_test(a, b)
    assert out["mean_diff"] == pytest.approx(0.3, abs=0.02) and out["p"] < 1e-6
    assert np.isnan(paired_test(a, a)["p"])  # identical series: no variance, the test is undefined


def test_holm_adjustment_matches_the_textbook_example():
    adj = holm_adjust(pd.Series({"a": 0.01, "b": 0.04, "c": 0.03}))
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert (holm_adjust(pd.Series([0.9, 0.8])) <= 1.0).all()
    assert holm_adjust(pd.Series([0.01, np.nan])).iloc[0] == pytest.approx(0.01)  # NaNs are ignored, not counted


def test_block_bootstrap_ci_covers_the_mean_and_is_deterministic():
    s = _series(mean=0.4, n=150)
    lo, hi = block_bootstrap_ci(s)
    assert lo < s.mean() < hi and lo > 0  # a clear positive effect: the interval excludes 0
    assert (lo, hi) == block_bootstrap_ci(s)  # same seed, same interval
    lo_s, hi_s = block_bootstrap_ci(s.iloc[:40])
    assert (hi_s - lo_s) > (hi - lo)  # less data, wider interval
    assert np.isnan(block_bootstrap_ci(pd.Series([1.0, 2.0, 3.0]))[0])


def test_bootstrap_of_the_information_ratio():
    s = _series(mean=0.3, n=150)
    lo, hi = block_bootstrap_ci(s, stat=information_ratio)
    point = s.mean() / s.std() * np.sqrt(12)
    assert lo < point < hi


def test_autocorr1_detects_persistence():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=200))  # a random walk is strongly persistent
    assert autocorr1(pd.Series(x)) > 0.8
    assert abs(autocorr1(_series(n=500))) < 0.15
