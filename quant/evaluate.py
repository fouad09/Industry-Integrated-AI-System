"""Evaluation of ETF return predictions: rank IC, score buckets and a top-k portfolio test."""

from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_ic(df: pd.DataFrame, signal: str, target: str, min_assets: int = 8) -> pd.Series:
    """Cross-sectional rank correlation of ``signal`` with ``target``, one value per month."""
    d = df.dropna(subset=[signal, target])
    d = d[d.groupby("date")["ticker"].transform("size") >= min_assets]
    ranks = d.assign(_s=d.groupby("date")[signal].rank(), _t=d.groupby("date")[target].rank())
    out = ranks.groupby("date").apply(lambda g: g["_s"].corr(g["_t"]), include_groups=False)
    return out.dropna().rename(signal)


def ic_summary(ic: pd.Series) -> dict:
    n = len(ic)
    if n == 0:
        return {"months": 0, "mean_ic": np.nan, "t_stat": np.nan, "hit_rate": np.nan}
    mean, sd = ic.mean(), ic.std()
    return {
        "months": n,
        "mean_ic": round(mean, 4),
        "t_stat": round(mean / (sd / np.sqrt(n)), 2) if n > 1 and sd > 0 else np.nan,
        "hit_rate": round((ic > 0).mean(), 3),
    }


def assign_buckets(df: pd.DataFrame, feature: str, n: int = 5, by: str = "date") -> pd.Series:
    """Per-month bucket 1..n of ``feature`` (equal-sized by rank; n = highest values).

    Ranks are taken within each month, so a bucket always compares an ETF with that month's
    other ETFs. NaN stays NaN.
    """
    pct = df.groupby(by)[feature].rank(method="first", pct=True)
    return np.ceil(pct * n).clip(1, n)


def _t_stat(s: pd.Series) -> float:
    return s.mean() / (s.std() / np.sqrt(len(s))) if len(s) > 1 and s.std() > 0 else np.nan


def bucket_stats(df: pd.DataFrame, bucket: str, target: str) -> pd.DataFrame:
    """Next-month return by bucket.

    Statistics are built from monthly bucket averages, so ``t_stat`` is across months rather than
    across ETF-months (which are cross-sectionally correlated and would overstate significance).
    ``mean_excess`` is the bucket's average return minus that month's universe average;
    ``beat_rate`` is the share of months the bucket beat the universe.
    """
    d = df.dropna(subset=[bucket, target]).copy()
    d["excess"] = d[target] - d.groupby("date")[target].transform("mean")
    monthly = d.groupby(["date", bucket]).agg(ret=(target, "mean"), excess=("excess", "mean"), n=(target, "size"))
    g = monthly.groupby(bucket)
    return pd.DataFrame(
        {
            "months": g.size(),
            "avg_etfs": g["n"].mean().round(1),
            "mean_ret": g["ret"].mean(),
            "mean_excess": g["excess"].mean(),
            "std_err": g["excess"].std() / np.sqrt(g.size()),
            "t_stat": g["excess"].agg(_t_stat).round(2),
            "beat_rate": g["excess"].agg(lambda s: (s > 0).mean()).round(3),
        }
    )


def bucket_spread(df: pd.DataFrame, bucket: str, target: str, low: float, high: float) -> dict:
    """Monthly return of the ``high`` bucket minus the ``low`` bucket (a long-short spread)."""
    d = df.dropna(subset=[bucket, target])
    m = d.groupby(["date", bucket])[target].mean().unstack(bucket)
    if low not in m.columns or high not in m.columns:
        return {"months": 0, "mean_spread": np.nan, "t_stat": np.nan, "positive_rate": np.nan}
    s = (m[high] - m[low]).dropna()
    return {"months": len(s), "mean_spread": s.mean(), "t_stat": round(_t_stat(s), 2), "positive_rate": round((s > 0).mean(), 3)}


def bucket_returns(df: pd.DataFrame, score: str, target: str) -> pd.DataFrame:
    """Mean next-month return, and its excess over that month's universe average, by score value."""
    d = df.dropna(subset=[score, target]).copy()
    d["excess"] = d[target] - d.groupby("date")[target].transform("mean")
    g = d.groupby(score)
    return pd.DataFrame({"n": g.size(), "mean_ret": g[target].mean(), "mean_excess": g["excess"].mean()})


def topk_weights(signal: pd.Series, k: int) -> pd.Series:
    """Equal weights on the top-k by ``signal`` (index = ticker).

    ETFs tied at the cut-off share the remaining slots equally, so ties never fall back on row or
    ticker order. A signal with few distinct values (such as the 1-3 macro score) often ties across
    the cut-off; without this the portfolio would pick arbitrary names among the tied ones.
    """
    s = signal.round(12).sort_values(ascending=False)
    kth = s.iloc[k - 1]
    above = s[s > kth].index
    tied = s[s == kth].index
    w = pd.Series(0.0, index=s.index)
    w[above] = 1.0 / k
    w[tied] = (k - len(above)) / len(tied) / k
    return w[w > 0]


def topk_backtest(
    df: pd.DataFrame,
    signal: str,
    target: str,
    k: int = 5,
    cost_bps: float = 10.0,
    long_short: bool = False,
) -> pd.DataFrame:
    """Hold the top-k ETFs by ``signal`` each month (equal weight) vs the equal-weight universe.

    Ties at the cut-off share the remaining slots (see ``topk_weights``). ``cost_bps`` is charged
    per unit of traded weight (buys and sells both count). Returns monthly rows with strategy /
    benchmark / excess returns and turnover.

    With ``long_short=True`` the portfolio is dollar-neutral: long the top-k at +1/k each and short
    the bottom-k at -1/k each (gross exposure 2, net 0). The benchmark is then 0 (a market-neutral
    book earns the spread, not the market), so ``excess`` equals ``strategy``. Short financing and
    borrow fees are not modelled. ``turnover`` is traded weight divided by twice the gross
    exposure, so it is a 0-1 fraction of the book in both modes.
    """
    d = df.dropna(subset=[signal, target])
    gross_exposure = 2.0 if long_short else 1.0
    rows, prev = [], pd.Series(dtype=float)
    for date, g in d.groupby("date"):
        if len(g) < 2 * k:
            continue
        sig = g.set_index("ticker")[signal]
        w = topk_weights(sig, k)
        if long_short:
            # a name tied across both cut-offs nets out; non-overlapping names keep their weight
            w = w.sub(topk_weights(-sig, k), fill_value=0)
            w = w[w != 0]
        # the first month is charged as a full round trip, as in the original long-only version
        traded = w.sub(prev, fill_value=0).abs().sum() if len(prev) else 2 * gross_exposure
        ret = (g.set_index("ticker").loc[w.index, target] * w).sum()
        cost = traded * cost_bps / 1e4
        rows.append(
            {
                "date": date,
                "strategy": ret - cost,
                "benchmark": 0.0 if long_short else g[target].mean(),
                "turnover": traded / (2 * gross_exposure),
            }
        )
        prev = w
    out = pd.DataFrame(rows).set_index("date")
    out["excess"] = out["strategy"] - out["benchmark"]
    return out


def perf_stats(bt: pd.DataFrame) -> dict:
    def ann(s):
        return s.mean() * 12, s.std() * np.sqrt(12)

    r, v = ann(bt["strategy"])
    br, bv = ann(bt["benchmark"])
    er, ev = ann(bt["excess"])
    equity = (1 + bt["strategy"]).cumprod()
    return {
        "months": len(bt),
        "ann_return": round(r, 4),
        "ann_vol": round(v, 4),
        "sharpe": round(r / v, 2) if v > 0 else np.nan,
        "bench_ann_return": round(br, 4),
        "bench_sharpe": round(br / bv, 2) if bv > 0 else np.nan,
        "ann_excess": round(er, 4),
        "info_ratio": round(er / ev, 2) if ev > 0 else np.nan,
        "max_drawdown": round((equity / equity.cummax() - 1).min(), 4),
        "avg_turnover": round(bt["turnover"].mean(), 3),
    }
