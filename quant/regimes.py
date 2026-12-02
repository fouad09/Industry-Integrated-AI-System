"""The macro agent's regime signal, and signal performance sliced by regime.

The agent labels each month-end with one of five regimes using only news up to that cutoff. A
month's regime is therefore known when the position is taken, and the return that follows (the
target) is attributed to it: "how does the signal do in the month after the agent calls regime X".
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from macro.schemas import MacroRegime
from paths import BACKTEST_DIR
from quant.dataset import TARGET
from quant.evaluate import _t_stat, monthly_ic, topk_backtest

# Interface with the macro workflow: the agent's saved regimes and the regime labels
REGIMES_PATH = BACKTEST_DIR / "regimes.csv"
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
    results: dict[str, pd.DataFrame],
    regimes: pd.DataFrame,
    k: int = 5,
    cost_bps: float = 10.0,
    min_months: int = MIN_MONTHS,
) -> pd.DataFrame:
    """Per signal and regime: rank IC and top-k portfolio returns vs the equal-weight universe.

    The portfolio is run once over the whole period (so turnover and costs are continuous) and
    its monthly returns are then grouped by the regime of the month they were positioned in.
    Returns are in % per month; ``few_months`` marks regimes with too few months for the
    statistics to mean much.
    """
    rows = []
    for name, m in results.items():
        bt = topk_backtest(m, "pred", TARGET, k=k, cost_bps=cost_bps)
        ic = monthly_ic(m, "pred", TARGET)
        bt_reg, ic_reg = _regime_of(bt.index, regimes), _regime_of(ic.index, regimes)
        for regime in ["all", *REGIME_ORDER]:
            if regime == "all":
                b, i = bt, ic
            else:
                b, i = bt[bt_reg == regime], ic[ic_reg == regime]
            if len(b):
                rows.append({"signal": name, "regime": regime, **_summary(b, i, min_months)})
    return pd.DataFrame(rows)


def regime_counts(index: pd.Index, regimes: pd.DataFrame) -> pd.Series:
    """Months per regime among ``index`` (a DatetimeIndex of month-ends), in REGIME_ORDER."""
    return _regime_of(index, regimes).value_counts().reindex(REGIME_ORDER, fill_value=0).rename("months")
