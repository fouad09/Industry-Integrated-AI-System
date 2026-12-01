import numpy as np
import pandas as pd
import pytest

from quant.evaluate import bucket_returns, ic_summary, monthly_ic, topk_backtest
from quant.model import demean_target, walk_forward_fit, xgboost_fit
from quant.signals import load_agent_scores, merge_scores, zscore_cross_section

FIT = xgboost_fit({"nthread": 1}, rounds=60)  # small and fast for tests


def _panel(months: int = 60, n: int = 12, beta: float = 0.5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-31", periods=months, freq="ME")
    rows = []
    for d in dates:
        x = rng.normal(size=n)
        y = beta * x + rng.normal(scale=0.5, size=n)
        rows += [{"date": d, "ticker": f"T{i}", "x": x[i], "fwd_ret_1m": y[i]} for i in range(n)]
    return pd.DataFrame(rows)


def test_load_agent_scores_keys_on_month_end(tmp_path):
    csv = tmp_path / "ratings.csv"
    pd.DataFrame(
        {
            "cutoff": ["2022-09-30 21:00:00+00:00"] * 2 + ["2022-10-31 21:00:00+00:00"] * 2,
            "ticker": ["SPY", "TLT"] * 2,
            "score": [2, 1, 3, 4],
            "label": "x",
            "reasoning": "y",
        }
    ).to_csv(csv, index=False)
    s = load_agent_scores(csv)
    assert list(s["date"].unique()) == [pd.Timestamp("2022-09-30"), pd.Timestamp("2022-10-31")]
    assert s.loc[(s["ticker"] == "TLT") & (s["date"] == "2022-09-30"), "macro_score"].item() == 1


def test_merge_flags_unscored_rows():
    ds = pd.DataFrame({"date": pd.to_datetime(["2022-09-30"] * 2), "ticker": ["SPY", "IBIT"], "price": [1.0, 2.0]})
    sc = pd.DataFrame({"date": pd.to_datetime(["2022-09-30"]), "ticker": ["SPY"], "macro_score": [4.0]})
    m = merge_scores(ds, sc)
    assert m["has_score"].tolist() == [True, False] and len(m) == 2


def test_zscore_is_per_month_and_flat_months_are_zero():
    df = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-31"] * 3 + ["2020-02-29"] * 3), "ticker": list("ABC") * 2,
         "macro_score": [1.0, 3.0, 5.0, 3.0, 3.0, 3.0]}
    )
    z = zscore_cross_section(df, ["macro_score"])
    assert z.loc[:2, "macro_score_z"].tolist() == pytest.approx([-1, 0, 1])
    assert (z.loc[3:, "macro_score_z"] == 0).all()


def test_zscore_keeps_missing_values_missing():
    df = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-31"] * 3), "ticker": list("ABC"), "ret_6m": [0.1, None, 0.3]}
    )
    z = zscore_cross_section(df, ["ret_6m"])
    assert np.isnan(z.loc[1, "ret_6m_z"])  # never imputed to "average"
    assert z.loc[[0, 2], "ret_6m_z"].tolist() == pytest.approx([-0.7071, 0.7071], abs=1e-3)


def test_panel_excludes_rows_without_trailing_returns(tmp_path):
    from quant.pipeline import build_panel

    idx = pd.date_range("2018-01-31", periods=30, freq="ME")
    rng = np.random.default_rng(1)
    prices = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(0.005, 0.04, 30)) for t in ["AAA", "BBB"]}, index=idx)
    prices.loc[idx[:8], "BBB"] = np.nan  # BBB launches 8 months in: no 12m history until month 20
    csv = tmp_path / "ratings.csv"
    pd.DataFrame(
        [{"cutoff": f"{d:%Y-%m-%d} 21:00:00+00:00", "ticker": t, "score": 3, "label": "hold", "reasoning": "x"}
         for d in idx for t in ["AAA", "BBB"]]
    ).to_csv(csv, index=False)
    panel = build_panel(prices, csv)
    bbb = panel[panel["ticker"] == "BBB"]
    assert bbb["date"].min() == idx[20]  # first month with a full 12-month history
    assert panel[["ret_6m", "ret_12m", "ret_6m_z", "ret_12m_z"]].notna().all().all()


def test_walk_forward_learns_signal_and_importance_follows_it():
    df = _panel()
    df["noise"] = np.random.default_rng(5).normal(size=len(df))
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    preds, imp = walk_forward_fit(df, ["x", "noise"], "y_cs", FIT, min_train_months=24)
    ic = monthly_ic(df.merge(preds, on=["date", "ticker"]), "pred", "fwd_ret_1m")
    assert ic.mean() > 0.4
    assert imp["x"].iloc[-1] > 0.8 and imp.iloc[-1].sum() == pytest.approx(1.0)


def test_walk_forward_never_uses_the_prediction_month_or_later():
    df = _panel()
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    d = sorted(df["date"].unique())[40]
    base, _ = walk_forward_fit(df, ["x"], "y_cs", FIT, min_train_months=24)

    shocked = df.copy()
    late = shocked["date"] >= d
    shocked.loc[late, "y_cs"] += 100.0  # corrupt the target from d onward
    new, _ = walk_forward_fit(shocked, ["x"], "y_cs", FIT, min_train_months=24)

    a = base[base["date"] == d].set_index("ticker")["pred"]
    b = new[new["date"] == d].set_index("ticker")["pred"]
    assert a.to_numpy() == pytest.approx(b.loc[a.index].to_numpy())


def test_walk_forward_needs_minimum_history():
    df = _panel(months=20)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    with pytest.raises(ValueError):
        walk_forward_fit(df, ["x"], "y_cs", FIT, min_train_months=36)


def test_topk_backtest_perfect_signal_beats_benchmark():
    df = _panel(months=24, n=10)
    df["signal"] = df["fwd_ret_1m"]  # oracle
    bt = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0)
    assert (bt["excess"] > 0).all()
    assert bt["turnover"].iloc[0] == 1.0


def test_bucket_returns_and_ic_summary():
    df = _panel(months=30, n=10)
    df["score"] = (df["x"].rank() // 2 + 1).clip(1, 5)
    b = bucket_returns(df, "score", "fwd_ret_1m")
    assert b["mean_excess"].is_monotonic_increasing
    s = ic_summary(monthly_ic(df, "x", "fwd_ret_1m"))
    assert s["months"] == 30 and s["mean_ic"] > 0.3


def test_refit_every_reuses_a_model_trained_only_on_the_past():
    df = _panel(months=50)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    preds, imp = walk_forward_fit(df, ["x"], "y_cs", FIT, min_train_months=24, refit_every=3)
    assert preds["date"].nunique() == 26 and len(imp) == 9  # refit on every third prediction month


def test_assign_buckets_are_equal_sized_and_per_month():
    from quant.evaluate import assign_buckets

    df = _panel(months=6, n=10)
    b = assign_buckets(df, "x", n=5)
    assert set(b.unique()) == {1.0, 2.0, 3.0, 4.0, 5.0}
    assert (b.groupby(df["date"]).value_counts() == 2).all()  # 10 ETFs -> 2 per bucket each month
    top = df[b == 5].groupby("date")["x"].min()
    rest = df[b < 5].groupby("date")["x"].max()
    assert (top > rest).all()  # bucket 5 always holds that month's highest values


def test_assign_buckets_keeps_missing_missing():
    from quant.evaluate import assign_buckets

    df = _panel(months=2, n=10)
    df.loc[0, "x"] = np.nan
    assert np.isnan(assign_buckets(df, "x").iloc[0])


def test_bucket_stats_order_returns_for_a_real_signal_and_spread_is_positive():
    from quant.evaluate import assign_buckets, bucket_spread, bucket_stats

    df = _panel(months=60, n=20, beta=0.5)
    df["bucket"] = assign_buckets(df, "x", n=5)
    s = bucket_stats(df, "bucket", "fwd_ret_1m")
    assert s["mean_excess"].is_monotonic_increasing and (s["months"] == 60).all()
    spread = bucket_spread(df, "bucket", "fwd_ret_1m", low=1, high=5)
    assert spread["mean_spread"] > 0 and spread["t_stat"] > 5 and spread["positive_rate"] > 0.9


def test_bucket_spread_handles_missing_buckets():
    from quant.evaluate import bucket_spread

    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-31"] * 2), "bucket": [2.0, 3.0], "fwd_ret_1m": [0.1, 0.2]})
    assert bucket_spread(df, "bucket", "fwd_ret_1m", low=1, high=5)["months"] == 0
