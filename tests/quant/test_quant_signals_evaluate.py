import numpy as np
import pandas as pd
import pytest

from quant.evaluate import assign_buckets, bucket_spread, bucket_stats, ic_summary, monthly_ic, topk_backtest, topk_weights
from quant.pipeline import SIGNALS, build_panel, live_ranking, metrics_table, run_signals
from quant.signals import conviction, load_agent_scores, merge_scores, zscore_cross_section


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
            "score": [2, 1, 3, 3],
            "confidence": [60, 80, 40, 90],
            "label": "x",
            "reasoning": "y",
        }
    ).to_csv(csv, index=False)
    s = load_agent_scores(csv)
    assert list(s["date"].unique()) == [pd.Timestamp("2022-09-30"), pd.Timestamp("2022-10-31")]
    assert s.loc[(s["ticker"] == "TLT") & (s["date"] == "2022-09-30"), "macro_score"].item() == 1
    assert s.loc[(s["ticker"] == "TLT") & (s["date"] == "2022-09-30"), "macro_confidence"].item() == 80


def test_load_agent_scores_requires_the_confidence_column(tmp_path):
    csv = tmp_path / "ratings.csv"
    pd.DataFrame({"cutoff": ["2022-09-30 21:00:00+00:00"], "ticker": ["SPY"], "score": [2]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="confidence"):
        load_agent_scores(csv)


def test_conviction_is_direction_times_confidence():
    c = conviction(pd.Series([3, 3, 2, 1, 1]), pd.Series([90, 40, 100, 40, 90]))
    assert c.tolist() == pytest.approx([0.9, 0.4, 0.0, -0.4, -0.9])  # a hold is 0 whatever its confidence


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
        {"date": pd.to_datetime(["2020-01-31"] * 3), "ticker": list("ABC"), "ret_12m": [0.1, None, 0.3]}
    )
    z = zscore_cross_section(df, ["ret_12m"])
    assert np.isnan(z.loc[1, "ret_12m_z"])  # never imputed to "average"
    assert z.loc[[0, 2], "ret_12m_z"].tolist() == pytest.approx([-0.7071, 0.7071], abs=1e-3)


def _synthetic_inputs(tmp_path, months: int = 30):
    idx = pd.date_range("2018-01-31", periods=months, freq="ME")
    rng = np.random.default_rng(1)
    prices = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(0.005, 0.04, months)) for t in ["AAA", "BBB", "CCC"]}, index=idx)
    prices.loc[idx[:8], "BBB"] = np.nan  # BBB launches 8 months in: no 12m history until month 20
    csv = tmp_path / "ratings.csv"
    pd.DataFrame(
        [{"cutoff": f"{d:%Y-%m-%d} 21:00:00+00:00", "ticker": t, "score": s, "confidence": c, "label": "x", "reasoning": "r"}
         for d in idx for t, s, c in zip(["AAA", "BBB", "CCC"], [3, 2, 1], [80, 50, 90])]
    ).to_csv(csv, index=False)
    return prices, csv, idx


def test_panel_has_all_signals_and_excludes_rows_without_a_12m_history(tmp_path):
    prices, csv, idx = _synthetic_inputs(tmp_path)
    panel = build_panel(prices, csv)
    assert set(SIGNALS) <= set(panel.columns) and "ret_6m" not in panel.columns
    assert panel[SIGNALS].notna().all().all()
    assert panel.loc[panel["ticker"] == "BBB", "date"].min() == idx[20]  # first month with a full history
    assert (panel["combined"] == (panel["momentum_12m"] + panel["macro_signal"]) / 2).all()
    assert (panel["combined_conviction"] == (panel["momentum_12m"] + panel["macro_conviction"]) / 2).all()


def test_signals_rank_in_the_direction_of_a_buy(tmp_path):
    prices, csv, idx = _synthetic_inputs(tmp_path)
    panel = build_panel(prices, csv)
    m = panel[panel["date"] == idx[25]].set_index("ticker")
    assert m["macro_signal"]["AAA"] > m["macro_signal"]["BBB"] > m["macro_signal"]["CCC"]  # scores 3 > 2 > 1
    assert m["macro_conviction"]["AAA"] > m["macro_conviction"]["BBB"] > m["macro_conviction"]["CCC"]  # +0.8 > 0 > -0.9
    assert m["momentum_12m"].idxmax() == m["ret_12m"].idxmax()


def test_run_signals_and_metrics_table_shape(tmp_path):
    prices, csv, _ = _synthetic_inputs(tmp_path, months=50)
    results = run_signals(build_panel(prices, csv))
    assert list(results) == SIGNALS and all("pred" in m for m in results.values())
    metrics = metrics_table(results, oos_start="2021-01-01", k=1, cost_bps=0)
    assert set(metrics["signal"]) == set(SIGNALS)
    assert {"mean_ic", "ann_return", "sharpe", "max_drawdown", "avg_turnover", "info_ratio"} <= set(metrics.columns)


def test_live_ranking_orders_by_signal_and_attaches_reasoning(tmp_path):
    prices, csv, _ = _synthetic_inputs(tmp_path)
    live = live_ranking(run_signals(build_panel(prices, csv)), "macro_signal", csv)
    assert live["ticker"].tolist() == ["AAA", "BBB", "CCC"] and live["rank"].tolist() == [1, 2, 3]
    assert (live["reasoning"] == "r").all()


def test_topk_weights_split_tied_slots_equally():
    s = pd.Series({"A": 5.0, "B": 3.0, "C": 3.0, "D": 3.0, "E": 1.0})
    w = topk_weights(s, k=3)  # A takes one slot; B, C, D share the other two
    assert w["A"] == pytest.approx(1 / 3)
    assert w[["B", "C", "D"]].tolist() == pytest.approx([2 / 9] * 3)
    assert w.sum() == pytest.approx(1.0) and "E" not in w


def test_topk_weights_without_ties_pick_the_top_k():
    w = topk_weights(pd.Series({"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}), k=2)
    assert list(w.index) == ["A", "B"] and w.tolist() == [0.5, 0.5]


def test_a_signal_with_all_ties_holds_the_whole_universe():
    df = _panel(months=12, n=10)
    df["signal"] = 3.0  # no information: every ETF ties
    bt = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0)
    assert (bt["excess"].abs() < 1e-12).all()  # equal weight everywhere = the benchmark, not an arbitrary 3 names


def test_topk_backtest_perfect_signal_beats_benchmark():
    df = _panel(months=24, n=10)
    df["signal"] = df["fwd_ret_1m"]  # oracle
    bt = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0)
    assert (bt["excess"] > 0).all()
    assert bt["turnover"].iloc[0] == 1.0


def test_long_short_oracle_earns_top_minus_bottom_spread():
    df = _panel(months=24, n=10)
    df["signal"] = df["fwd_ret_1m"]  # oracle
    bt = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0, long_short=True)
    expected = df.groupby("date")["fwd_ret_1m"].apply(lambda s: s.nlargest(3).mean() - s.nsmallest(3).mean())
    assert bt["strategy"].tolist() == pytest.approx(expected.loc[bt.index].tolist())
    assert (bt["benchmark"] == 0).all() and bt["excess"].equals(bt["strategy"])
    assert bt["turnover"].iloc[0] == 1.0 and (bt["turnover"] <= 1.0).all()


def test_long_short_charges_cost_on_both_legs():
    df = _panel(months=3, n=10)
    df["signal"] = df["fwd_ret_1m"]
    free = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0, long_short=True)
    paid = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=10, long_short=True)
    # first month is a full round trip on a book with gross exposure 2
    assert (free["strategy"].iloc[0] - paid["strategy"].iloc[0]) == pytest.approx(4 * 10 / 1e4)


def test_long_short_with_all_ties_is_flat():
    df = _panel(months=12, n=10)
    df["signal"] = 3.0
    bt = topk_backtest(df, "signal", "fwd_ret_1m", k=3, cost_bps=0, long_short=True)
    assert (bt["strategy"].abs() < 1e-12).all()  # long and short books are the same names and net out


def test_long_only_is_unchanged_by_default():
    df = _panel(months=12, n=10)
    df["signal"] = df["fwd_ret_1m"]
    assert topk_backtest(df, "signal", "fwd_ret_1m", k=3).equals(
        topk_backtest(df, "signal", "fwd_ret_1m", k=3, long_short=False)
    )


def test_assign_buckets_are_equal_sized_and_per_month():
    df = _panel(months=6, n=10)
    b = assign_buckets(df, "x", n=5)
    assert set(b.unique()) == {1.0, 2.0, 3.0, 4.0, 5.0}
    assert (b.groupby(df["date"]).value_counts() == 2).all()  # 10 ETFs -> 2 per bucket each month
    top = df[b == 5].groupby("date")["x"].min()
    rest = df[b < 5].groupby("date")["x"].max()
    assert (top > rest).all()  # bucket 5 always holds that month's highest values


def test_assign_buckets_keeps_missing_missing():
    df = _panel(months=2, n=10)
    df.loc[0, "x"] = np.nan
    assert np.isnan(assign_buckets(df, "x").iloc[0])


def test_bucket_stats_order_returns_for_a_real_signal_and_spread_is_positive():
    df = _panel(months=60, n=20, beta=0.5)
    df["bucket"] = assign_buckets(df, "x", n=5)
    s = bucket_stats(df, "bucket", "fwd_ret_1m")
    assert s["mean_excess"].is_monotonic_increasing and (s["months"] == 60).all()
    spread = bucket_spread(df, "bucket", "fwd_ret_1m", low=1, high=5)
    assert spread["mean_spread"] > 0 and spread["t_stat"] > 5 and spread["positive_rate"] > 0.9


def test_bucket_spread_handles_missing_buckets():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-31"] * 2), "bucket": [2.0, 3.0], "fwd_ret_1m": [0.1, 0.2]})
    assert bucket_spread(df, "bucket", "fwd_ret_1m", low=1, high=5)["months"] == 0


def test_ic_summary():
    df = _panel(months=30, n=10)
    s = ic_summary(monthly_ic(df, "x", "fwd_ret_1m"))
    assert s["months"] == 30 and s["mean_ic"] > 0.3
