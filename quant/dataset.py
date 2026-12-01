"""Supervised dataset for the quant model: one row per (month-end, ETF).

For month-end t, using only prices up to t:
    ret_6m      = P_t / P_{t-6} - 1       (feature)
    ret_12m     = P_t / P_{t-12} - 1      (feature)
and the target, which looks one month ahead:
    fwd_ret_1m  = P_{t+1} / P_t - 1

The macro agent's cutoffs are month-end 21:00 UTC, after the US close, so the price at t is
already known at the cutoff and the features line up with the agent's information set.
Returns are total-return (adjusted prices). Rows are kept as long as the price exists; features or
target are NaN where the history is too short or the next month has not happened yet (the latest
month, which is what you score live).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from quant.prices import get_monthly_prices

log = logging.getLogger(__name__)

DATASET_PATH = Path("data/quant/dataset.parquet")
LOOKBACKS = (6, 12)  # months
HORIZON = 1  # months
FEATURES = [f"ret_{n}m" for n in LOOKBACKS]
TARGET = f"fwd_ret_{HORIZON}m"


def build_dataset(prices: pd.DataFrame, lookbacks: tuple[int, ...] = LOOKBACKS, horizon: int = HORIZON) -> pd.DataFrame:
    """Long panel [date, ticker, price, ret_<n>m..., fwd_ret_<h>m] from monthly prices."""
    # A complete month-end grid makes shift(n) mean exactly n calendar months, even across gaps
    grid = pd.date_range(prices.index.min(), prices.index.max(), freq="ME")
    p = prices.reindex(grid)

    panels = {"price": p}
    for n in lookbacks:
        panels[f"ret_{n}m"] = p / p.shift(n) - 1
    panels[f"fwd_ret_{horizon}m"] = p.shift(-horizon) / p - 1

    ds = pd.concat({name: frame.stack(future_stack=True) for name, frame in panels.items()}, axis=1)
    ds.index.names = ["date", "ticker"]
    return ds.dropna(subset=["price"]).reset_index()


def training_frame(ds: pd.DataFrame) -> pd.DataFrame:
    """Rows with all features and a known target: what a model can be fit on."""
    return ds.dropna(subset=[*FEATURES, TARGET]).reset_index(drop=True)


def live_frame(ds: pd.DataFrame) -> pd.DataFrame:
    """Latest month-end rows: features known, target not yet realised. What you score today."""
    latest = ds["date"].max()
    return ds[ds["date"] == latest].dropna(subset=FEATURES).reset_index(drop=True)


def coverage(ds: pd.DataFrame) -> pd.DataFrame:
    """Per-ETF history and how many rows are usable for training."""
    usable = training_frame(ds)
    g = ds.groupby("ticker")
    out = pd.DataFrame(
        {
            "first_price": g["date"].min(),
            "last_price": g["date"].max(),
            "months": g.size(),
            "training_rows": usable.groupby("ticker").size(),
            "first_training_month": usable.groupby("ticker")["date"].min(),
        }
    )
    out["training_rows"] = out["training_rows"].fillna(0).astype(int)
    return out.sort_values("first_price")


def build_and_save(refresh: bool = False, path: Path = DATASET_PATH) -> pd.DataFrame:
    ds = build_dataset(get_monthly_prices(refresh=refresh))
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(path, index=False)
    return ds


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Download monthly ETF prices and build the quant dataset.")
    p.add_argument("--refresh", action="store_true", help="re-download prices from Yahoo Finance")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ds = build_and_save(refresh=args.refresh)
    train = training_frame(ds)
    print(f"{len(ds):,} rows, {ds['ticker'].nunique()} ETFs, {ds['date'].min():%Y-%m} -> {ds['date'].max():%Y-%m}")
    print(f"training rows (features + target known): {len(train):,}, {train['date'].min():%Y-%m} -> {train['date'].max():%Y-%m}")
    print(coverage(ds).to_string())


if __name__ == "__main__":
    main()
