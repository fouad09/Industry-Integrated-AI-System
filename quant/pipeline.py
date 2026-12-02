"""Quant pipeline: prices + agent scores -> four rule-based signals -> performance metrics.

The signals need no fitting, so every month with a score and a 12-month return history is
evaluated, not only a walk-forward test period:

    momentum_12m         the ETF's trailing 12-month return, standardised within the month
    macro_signal         the agent's 1-3 score, standardised within the month
    combined             the equal-weight average of momentum_12m and macro_signal
    macro_conviction     the agent's score and confidence together, (score - 2) x confidence / 100,
                         standardised within the month: a confident buy outranks a weak buy
    combined_conviction  the equal-weight average of momentum_12m and macro_conviction

Standardising within each month keeps a signal relative to that month's other ETFs. A higher
value always means a stronger buy. The two combinations differ only in whether the macro leg is
the plain score or the score weighted by confidence, so they can be compared directly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.dataset import FEATURES, TARGET, build_dataset
from quant.evaluate import ic_summary, monthly_ic, perf_stats, topk_backtest
from quant.prices import get_monthly_prices
from quant.signals import SCORES_PATH, conviction, load_agent_scores, merge_scores, zscore_cross_section

SIGNALS = ["momentum_12m", "macro_signal", "combined", "macro_conviction", "combined_conviction"]


def build_panel(prices: pd.DataFrame | None = None, scores_path: str | Path = SCORES_PATH) -> pd.DataFrame:
    """Rows the agent scored and with a 12-month return, plus the signal columns.

    All signals are judged on these same rows, so comparisons are like for like. The latest month
    (target unknown) is kept: it is the live scoring row.
    """
    prices = get_monthly_prices() if prices is None else prices
    df = merge_scores(build_dataset(prices), load_agent_scores(scores_path))
    df = df[df["has_score"]].dropna(subset=FEATURES)
    df["macro_conviction_raw"] = conviction(df["macro_score"], df["macro_confidence"])
    df = zscore_cross_section(df, [*FEATURES, "macro_score", "macro_conviction_raw"])
    df = df.dropna(subset=["ret_12m_z", "macro_score_z", "macro_conviction_raw_z"])  # e.g. a month with a single ETF
    df["momentum_12m"] = df["ret_12m_z"]
    df["macro_signal"] = df["macro_score_z"]
    df["combined"] = (df["ret_12m_z"] + df["macro_score_z"]) / 2
    df["macro_conviction"] = df["macro_conviction_raw_z"]
    df["combined_conviction"] = (df["ret_12m_z"] + df["macro_conviction_raw_z"]) / 2
    return df.reset_index(drop=True)


def run_signals(panel: pd.DataFrame, signals: list[str] = SIGNALS) -> dict[str, pd.DataFrame]:
    """name -> panel rows with the signal in a ``pred`` column (what the evaluators read)."""
    return {name: panel.assign(pred=panel[name]) for name in signals}


def metrics_table(
    results: dict[str, pd.DataFrame],
    oos_start: str = "2024-01-01",
    k: int = 5,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """IC and top-k portfolio stats per signal for the full sample and either side of ``oos_start``."""
    cut = pd.Timestamp(oos_start)
    rows = []
    for name, m in results.items():
        for period, sub in [("all", m), (f"before {oos_start[:4]}", m[m["date"] < cut]), (f"{oos_start[:4]}+", m[m["date"] >= cut])]:
            ic = ic_summary(monthly_ic(sub, "pred", TARGET))
            bt = topk_backtest(sub, "pred", TARGET, k=k, cost_bps=cost_bps)
            rows.append({"signal": name, "period": period, **ic, **(perf_stats(bt) if len(bt) > 2 else {})})
    cols = ["signal", "period", "months", "mean_ic", "t_stat", "hit_rate", "ann_return", "ann_vol", "sharpe", "bench_ann_return", "bench_sharpe", "ann_excess", "info_ratio", "max_drawdown", "avg_turnover"]
    return pd.DataFrame(rows)[cols]


def live_ranking(results: dict[str, pd.DataFrame], signal: str, ratings_path: str | Path = SCORES_PATH) -> pd.DataFrame:
    """Latest month-end ranking by ``signal`` with the agent's reasoning attached."""
    m = results[signal]
    latest = m[m["date"] == m["date"].max()].copy()
    r = pd.read_csv(ratings_path, parse_dates=["cutoff"])
    r["date"] = r["cutoff"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    latest = latest.merge(r[["date", "ticker", "reasoning"]], on=["date", "ticker"], how="left")
    latest["rank"] = latest["pred"].rank(ascending=False, method="min").astype(int)
    return latest.sort_values(["rank", "ticker"])[
        ["date", "rank", "ticker", "pred", "macro_score", "macro_confidence", "ret_12m", "reasoning"]
    ].reset_index(drop=True)
