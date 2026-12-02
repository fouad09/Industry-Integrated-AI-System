"""Join the macro agent's 1-3 scores onto the quant dataset.

The agent's cutoffs are month-end 21:00 UTC (after the US close), so a score is keyed to the
calendar month-end date, the same key as the dataset's month-end prices and features. The score
at month-end t only used news published by t, and the target is the return from t to t+1.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from paths import BACKTEST_DIR

# Interface with the macro workflow: the agent's saved ratings
SCORES_PATH = BACKTEST_DIR / "ratings.csv"
NEUTRAL = 2


def load_agent_scores(path: str | Path = SCORES_PATH) -> pd.DataFrame:
    """Long table [date, ticker, macro_score, macro_confidence], date = calendar month-end of the cutoff."""
    r = pd.read_csv(path, parse_dates=["cutoff"])
    if "confidence" not in r.columns:
        raise ValueError(f"{path} has no confidence column: rerun the macro backtest (notebook 01)")
    date = r["cutoff"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    if not (date == date + pd.offsets.MonthEnd(0)).all():
        raise ValueError("agent cutoffs are expected to be month-end dates")
    out = pd.DataFrame({
        "date": date,
        "ticker": r["ticker"],
        "macro_score": r["score"].astype(float),
        "macro_confidence": r["confidence"].astype(float),
    })
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError("duplicate (date, ticker) in agent scores")
    return out


def conviction(score: pd.Series, confidence: pd.Series) -> pd.Series:
    """Signed conviction in [-1, 1]: direction (score - neutral) times confidence / 100.

    A confident buy is above a weak buy, which is above a hold (0); a hold is 0 whatever its
    confidence, and a confident sell is the most negative.
    """
    return (score - NEUTRAL) * confidence / 100


def merge_scores(ds: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Left-join the scores onto the dataset; ``has_score`` marks rows the agent covered."""
    out = ds.merge(scores, on=["date", "ticker"], how="left")
    out["has_score"] = out["macro_score"].notna()
    return out


def zscore_cross_section(df: pd.DataFrame, cols: list[str], by: str = "date") -> pd.DataFrame:
    """Per-month z-scores of ``cols`` (new columns ``<col>_z``). A month with no dispersion gets 0.

    Missing inputs stay NaN: they are never imputed, so a model cannot treat "no history yet" as
    "average". Raw scores are mostly 3 and move together with the regime, so the cross-sectional
    view (which ETFs the agent likes more than the others this month) is what a ranking model can use.
    """
    g = df.groupby(by)[cols]
    sd = g.transform("std")
    z = (df[cols] - g.transform("mean")) / sd
    # Only a month with zero dispersion maps to 0; missing inputs stay missing (never imputed)
    z = z.mask(sd.eq(0) & df[cols].notna(), 0.0)
    out = df.copy()
    for c in cols:
        out[f"{c}_z"] = z[c].clip(-3, 3)
    return out
