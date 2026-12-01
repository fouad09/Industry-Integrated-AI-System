"""The macro agent's regime signal, and model performance sliced by regime.

The agent labels each month-end with one of five regimes using only news up to that cutoff. A
month's regime is therefore known when the position is taken, and the return that follows (the
target) is attributed to it: "how does the model do in the month after the agent calls regime X".
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from quant.dataset import TARGET
from quant.evaluate import _t_stat, monthly_ic, topk_backtest
from schemas.signals import MacroRegime

REGIMES_PATH = Path("results/monthly_backtest/regimes.csv")
REGIME_ORDER: list[str] = list(get_args(MacroRegime))
MIN_MONTHS = 12  # below this a regime's statistics are flagged as unreliable


def load_regimes(path: str | Path = REGIMES_PATH) -> pd.DataFrame:
    """Long table [date, regime] with date = calendar month-end of the agent's cutoff."""
    r = pd.read_csv(path, parse_dates=["cutoff"])
    date = r["cutoff"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    if not (date == date + pd.offsets.MonthEnd(0)).all():
        raise ValueError("agent cutoffs are expected to be month-end dates")
    out = pd.DataFrame({"date": date, "regime": r["regime"]})
    if out["date"].duplicated().any():
        raise ValueError("duplicate dates in regimes")
    return out


def _regime_of(index: pd.Index, regimes: pd.DataFrame) -> pd.Series:
    return pd.Series(index.map(regimes.set_index("date")["regime"]), index=index)


def _summary(bt: pd.DataFrame, ic: pd.Series, min_months: int) -> dict:
    n = len(bt)
    return {
        "months": n,
        "mean_ic": ic.mean() if len(ic) else np.nan,
        "ic_t_stat": _t_stat(ic) if len(ic) > 1 else np.nan,
        "strategy_%/mo": bt["strategy"].mean() * 100,
        "benchmark_%/mo": bt["benchmark"].mean() * 100,
        "benchmark_t_stat": _t_stat(bt["benchmark"]) if n > 1 else np.nan,
        "excess_%/mo": bt["excess"].mean() * 100,
        "excess_t_stat": _t_stat(bt["excess"]) if n > 1 else np.nan,
        "beat_rate": (bt["excess"] > 0).mean() if n else np.nan,
        "few_months": n < min_months,
    }


def regime_performance(
    results: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    regimes: pd.DataFrame,
    k: int = 5,
    cost_bps: float = 10.0,
    min_months: int = MIN_MONTHS,
) -> pd.DataFrame:
    """Per model and regime: rank IC and top-k portfolio returns vs the equal-weight universe.

    The portfolio is run once over the whole out-of-sample period (so turnover and costs are
    continuous) and its monthly returns are then grouped by the regime of the month they were
    positioned in. Returns are in % per month; ``few_months`` marks regimes with too few months
    for the statistics to mean much.
    """
    rows = []
    for name, (m, _) in results.items():
        bt = topk_backtest(m, "pred", TARGET, k=k, cost_bps=cost_bps)
        ic = monthly_ic(m, "pred", TARGET)
        bt_reg, ic_reg = _regime_of(bt.index, regimes), _regime_of(ic.index, regimes)
        for regime in ["all", *REGIME_ORDER]:
            if regime == "all":
                b, i = bt, ic
            else:
                b, i = bt[bt_reg == regime], ic[ic_reg == regime]
            if len(b):
                rows.append({"model": name, "regime": regime, **_summary(b, i, min_months)})
    return pd.DataFrame(rows)


def regime_feature_ic(panel: pd.DataFrame, regimes: pd.DataFrame, features: list[str], min_months: int = MIN_MONTHS) -> pd.DataFrame:
    """Mean monthly rank IC of each raw feature with the next-month return, per regime."""
    rows = []
    for f in features:
        ic = monthly_ic(panel, f, TARGET)
        reg = _regime_of(ic.index, regimes)
        for regime in ["all", *REGIME_ORDER]:
            s = ic if regime == "all" else ic[reg == regime]
            if len(s):
                rows.append({"feature": f, "regime": regime, "months": len(s), "mean_ic": s.mean(), "t_stat": _t_stat(s) if len(s) > 1 else np.nan, "few_months": len(s) < min_months})
    return pd.DataFrame(rows)


def regime_counts(index: pd.Index, regimes: pd.DataFrame) -> pd.Series:
    """Months per regime among ``index`` (a DatetimeIndex of month-ends), in REGIME_ORDER."""
    return _regime_of(index, regimes).value_counts().reindex(REGIME_ORDER, fill_value=0).rename("months")


def add_regime(panel: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
    """Add the month's regime to every row: ``regime`` (text) and ``regime_cat`` (integer code).

    The code is the regime's position in ``REGIME_ORDER`` and is the same in every training
    window, so XGBoost's categorical splits mean the same thing throughout. The target is
    demeaned within each month, so the regime (constant within a month) can only change which
    ETFs rank high through interactions with the ETF-level features.
    """
    out = panel.merge(regimes, on="date", how="left")
    if out["regime"].isna().any():
        raise ValueError("some panel months have no regime")
    out["regime_cat"] = out["regime"].map({r: float(i) for i, r in enumerate(REGIME_ORDER)})
    return out
