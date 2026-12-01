"""End-to-end quant pipeline: prices + agent scores -> walk-forward XGBoost -> metrics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.dataset import FEATURES, TARGET, build_dataset
from quant.evaluate import _t_stat, ic_summary, monthly_ic, perf_stats, topk_backtest
from quant.model import XGB_ROUNDS, demean_target, walk_forward_fit, xgboost_fit
from quant.prices import get_monthly_prices
from quant.signals import SCORES_PATH, load_agent_scores, merge_scores, zscore_cross_section

# One feature set only: the per-month cross-sectional z-scores. They match the month-demeaned
# target (both are relative to that month's universe); raw levels are deliberately not used.
_MOM = ["ret_6m_z", "ret_12m_z"]
MODELS: dict[str, list[str]] = {
    "xgb_momentum": _MOM,
    "xgb_momentum+macro": [*_MOM, "macro_score_z"],
}

# The same models with the agent's regime added as a categorical feature (needs ``add_regime``).
# Each is the regime-free model above plus ``regime_cat``, so the pairs isolate the regime layer.
REGIME_MODELS: dict[str, list[str]] = {
    "xgb_momentum+regime": [*_MOM, "regime_cat"],
    "xgb_momentum+macro+regime": [*_MOM, "macro_score_z", "regime_cat"],
}
REGIME_PAIRS: dict[str, str] = {  # regime model -> its regime-free counterpart
    "xgb_momentum+regime": "xgb_momentum",
    "xgb_momentum+macro+regime": "xgb_momentum+macro",
}


def build_panel(prices: pd.DataFrame | None = None, scores_path: str | Path = SCORES_PATH) -> pd.DataFrame:
    """Rows the agent scored and with known 6m/12m returns, with per-month z-scored features and
    the demeaned target ``y_cs``.

    Every model is fit and judged on these same rows, so comparisons are like for like. The
    latest month (target unknown) is kept: it is the live scoring row.
    """
    prices = get_monthly_prices() if prices is None else prices
    df = merge_scores(build_dataset(prices), load_agent_scores(scores_path))
    df = df[df["has_score"]].dropna(subset=FEATURES)
    df = zscore_cross_section(df, [*FEATURES, "macro_score"])
    df = df.dropna(subset=[f"{c}_z" for c in [*FEATURES, "macro_score"]])  # e.g. a month with one ETF
    df["y_cs"] = demean_target(df, TARGET)
    return df.reset_index(drop=True)


def run_models(
    panel: pd.DataFrame,
    models: dict[str, list[str]] = MODELS,
    min_train_months: int = 36,
    xgb_params: dict | None = None,
    xgb_rounds: int = XGB_ROUNDS,
    refit_every: int = 1,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """name -> (panel rows with out-of-sample ``pred``, share of gain per feature at each refit)."""
    fit = xgboost_fit(xgb_params, xgb_rounds)
    out = {}
    for name, features in models.items():
        preds, importance = walk_forward_fit(panel, features, "y_cs", fit, min_train_months, refit_every=refit_every)
        out[name] = (panel.merge(preds, on=["date", "ticker"]), importance)
    return out


def metrics_table(
    results: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    oos_start: str = "2024-01-01",
    k: int = 5,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """IC and top-k portfolio stats per model for the full sample and either side of ``oos_start``."""
    cut = pd.Timestamp(oos_start)
    rows = []
    for name, (m, _) in results.items():
        for period, sub in [("all", m), (f"before {oos_start[:4]}", m[m["date"] < cut]), (f"{oos_start[:4]}+", m[m["date"] >= cut])]:
            ic = ic_summary(monthly_ic(sub, "pred", TARGET))
            bt = topk_backtest(sub, "pred", TARGET, k=k, cost_bps=cost_bps)
            rows.append({"model": name, "period": period, **ic, **(perf_stats(bt) if len(bt) > 2 else {})})
    cols = ["model", "period", "months", "mean_ic", "t_stat", "hit_rate", "ann_return", "ann_vol", "sharpe", "bench_ann_return", "bench_sharpe", "ann_excess", "info_ratio", "max_drawdown", "avg_turnover"]
    return pd.DataFrame(rows)[cols]


def compare_models(
    results: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    pairs: dict[str, str],
    oos_start: str = "2024-01-01",
    k: int = 5,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Paired comparison of each model in ``pairs`` against its counterpart (key minus value).

    Both portfolios are run once over the whole period and their monthly returns are differenced
    month by month, so the t-statistics are paired (they measure the difference, not each model's
    own noise). Positive numbers mean the first model did better.
    """
    cut = pd.Timestamp(oos_start)
    rows = []
    for new, base in pairs.items():
        bt_new = topk_backtest(results[new][0], "pred", TARGET, k=k, cost_bps=cost_bps)
        bt_base = topk_backtest(results[base][0], "pred", TARGET, k=k, cost_bps=cost_bps)
        ret = (bt_new["strategy"] - bt_base["strategy"]).dropna()
        ic = (monthly_ic(results[new][0], "pred", TARGET) - monthly_ic(results[base][0], "pred", TARGET)).dropna()
        for period, rmask, imask in [
            ("all", ret.index == ret.index, ic.index == ic.index),
            (f"before {oos_start[:4]}", ret.index < cut, ic.index < cut),
            (f"{oos_start[:4]}+", ret.index >= cut, ic.index >= cut),
        ]:
            r, i = ret[rmask], ic[imask]
            rows.append(
                {
                    "model": new, "vs": base, "period": period, "months": len(r),
                    "return_diff_%/mo": r.mean() * 100, "return_diff_t": _t_stat(r),
                    "months_better": (r > 0).mean(), "ann_return_diff": r.mean() * 12,
                    "ic_diff": i.mean(), "ic_diff_t": _t_stat(i),
                }
            )
    return pd.DataFrame(rows)


def yearly_returns(
    results: dict[str, tuple[pd.DataFrame, pd.DataFrame]], k: int = 5, cost_bps: float = 10.0
) -> pd.DataFrame:
    """Calendar-year compounded return of each model's top-k portfolio and of the universe."""
    cols = {}
    for name, (m, _) in results.items():
        bt = topk_backtest(m, "pred", TARGET, k=k, cost_bps=cost_bps)
        cols[name] = (1 + bt["strategy"]).groupby(bt.index.year).prod() - 1
        cols["equal-weight universe"] = (1 + bt["benchmark"]).groupby(bt.index.year).prod() - 1
    return pd.DataFrame(cols)


def live_ranking(results: dict, model: str, ratings_path: str | Path = SCORES_PATH) -> pd.DataFrame:
    """Latest month-end ranking by ``model`` with the agent's score and reasoning attached."""
    m, _ = results[model]
    latest = m[m["date"] == m["date"].max()].copy()
    r = pd.read_csv(ratings_path, parse_dates=["cutoff"])
    r["date"] = r["cutoff"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    latest = latest.merge(r[["date", "ticker", "reasoning"]], on=["date", "ticker"], how="left")
    latest["rank"] = latest["pred"].rank(ascending=False).astype(int)
    return latest.sort_values("rank")[["date", "rank", "ticker", "pred", "macro_score", "ret_6m", "ret_12m", "reasoning"]].reset_index(drop=True)
