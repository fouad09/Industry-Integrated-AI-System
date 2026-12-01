import numpy as np
import pandas as pd
import pytest

from quant.regimes import REGIME_ORDER, load_regimes, regime_counts, regime_feature_ic, regime_performance


def _results(months: int = 48, n: int = 12, seed: int = 0):
    """Oracle predictions in the first half of the months, noise in the second half."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-31", periods=months, freq="ME")
    rows = []
    for i, d in enumerate(dates):
        y = rng.normal(scale=0.05, size=n)
        pred = y + rng.normal(scale=0.001, size=n) if i < months // 2 else rng.normal(size=n)
        rows += [{"date": d, "ticker": f"T{j}", "fwd_ret_1m": y[j], "pred": pred[j], "x": y[j]} for j in range(n)]
    df = pd.DataFrame(rows)
    regimes = pd.DataFrame({"date": dates, "regime": ["rate_cut_easing"] * (months // 2) + ["rate_hike_pressure"] * (months // 2)})
    return df, regimes


def test_load_regimes_keys_on_month_end(tmp_path):
    csv = tmp_path / "regimes.csv"
    pd.DataFrame(
        {"cutoff": ["2022-09-30 21:00:00+00:00", "2022-10-31 21:00:00+00:00"],
         "regime": ["rate_hike_pressure", "neutral_mixed"], "regime_reasoning": "x", "cited_item_ids": ""}
    ).to_csv(csv, index=False)
    r = load_regimes(csv)
    assert list(r["date"]) == [pd.Timestamp("2022-09-30"), pd.Timestamp("2022-10-31")]
    assert list(r["regime"]) == ["rate_hike_pressure", "neutral_mixed"]


def test_regime_performance_separates_regimes_and_months_add_up():
    df, regimes = _results()
    perf = regime_performance({"m": (df, pd.DataFrame())}, regimes, k=3, cost_bps=0)
    by = perf.set_index("regime")
    assert by.loc["rate_cut_easing", "mean_ic"] > 0.9            # oracle half
    assert abs(by.loc["rate_hike_pressure", "mean_ic"]) < 0.4    # noise half
    assert by.loc["rate_cut_easing", "excess_%/mo"] > 0
    assert by.loc["rate_cut_easing", "months"] + by.loc["rate_hike_pressure", "months"] == by.loc["all", "months"]
    assert not by.loc["all", "few_months"] and set(perf["regime"]) <= {"all", *REGIME_ORDER}


def test_small_regimes_are_flagged():
    df, regimes = _results(months=24)
    regimes.loc[0, "regime"] = "stagflation_risk"  # a single month
    perf = regime_performance({"m": (df, pd.DataFrame())}, regimes, k=3).set_index("regime")
    assert perf.loc["stagflation_risk", "few_months"]


def test_feature_ic_and_counts_follow_the_regime():
    df, regimes = _results()
    fic = regime_feature_ic(df, regimes, ["x"]).set_index("regime")
    assert fic.loc["rate_cut_easing", "mean_ic"] == pytest.approx(1.0) and fic.loc["rate_cut_easing", "months"] == 24
    counts = regime_counts(pd.DatetimeIndex(regimes["date"]), regimes)
    assert counts["rate_cut_easing"] == 24 and counts["neutral_mixed"] == 0 and list(counts.index) == REGIME_ORDER
