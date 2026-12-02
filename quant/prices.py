"""Monthly ETF price levels from Yahoo Finance.

Prices are split- and dividend-adjusted closes (total-return basis), sampled at calendar
month-ends: each month's value is the last close on or before the month-end date. A month whose
end date is after the last available trading day is incomplete and is dropped, so a partial month
is never treated as a finished one.

Adjusted prices are re-based by Yahoo whenever an ETF pays a dividend, so absolute levels change
between downloads; returns computed from one consistent download are unaffected. Never mix levels
from different downloads.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from macro.config import NEWS_CONFIG  # the ETF universe is defined once, in the macro config
from paths import PRICES_PATH

log = logging.getLogger(__name__)

DEFAULT_START = "2015-01-01"  # leaves 12 months of history before the first 2016 feature date


def default_tickers() -> list[str]:
    return list(NEWS_CONFIG.etf_keywords)


def fetch_daily_adjusted(tickers: list[str], start: str = DEFAULT_START, end: str | None = None) -> pd.DataFrame:
    """Daily adjusted closes, one column per ticker (NaN before an ETF's inception)."""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close.sort_index()


def to_month_end(daily: pd.DataFrame) -> pd.DataFrame:
    """Last close per calendar month, labelled with the calendar month-end date.

    Months ending after the last trading day in ``daily`` are dropped (incomplete).
    """
    last_day = daily.dropna(how="all").index.max()
    monthly = daily.resample("ME").last()
    return monthly[monthly.index <= last_day]


def fetch_monthly_prices(tickers: list[str] | None = None, start: str = DEFAULT_START, end: str | None = None) -> pd.DataFrame:
    """Download and validate monthly adjusted prices (rows = month-end, columns = ticker)."""
    tickers = tickers or default_tickers()
    monthly = to_month_end(fetch_daily_adjusted(tickers, start, end))

    missing = [t for t in tickers if t not in monthly.columns or monthly[t].dropna().empty]
    if missing:
        log.warning("No Yahoo data for: %s", missing)
    monthly = monthly.drop(columns=[t for t in missing if t in monthly.columns])
    if (monthly.stack() <= 0).any():
        raise ValueError("Non-positive prices in Yahoo data")
    return monthly[[t for t in tickers if t in monthly.columns]]


def save_prices(prices: pd.DataFrame, path: Path = PRICES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(path)


def load_prices(path: Path = PRICES_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def get_monthly_prices(refresh: bool = False, path: Path = PRICES_PATH) -> pd.DataFrame:
    """Cached monthly prices; downloads (and caches) when missing or ``refresh`` is set."""
    if refresh or not path.exists():
        prices = fetch_monthly_prices()
        save_prices(prices, path)
        log.info("Saved %s: %d months x %d ETFs", path, *prices.shape)
        return prices
    return load_prices(path)
