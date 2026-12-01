import numpy as np
import pandas as pd
import pytest

from quant.dataset import FEATURES, TARGET, build_dataset, live_frame, training_frame
from quant.prices import to_month_end


def _prices(n: int = 30, tickers=("AAA", "BBB")) -> pd.DataFrame:
    idx = pd.date_range("2018-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {t: 100 * np.cumprod(1 + rng.normal(0.005, 0.04, n)) for t in tickers}, index=idx
    )


def _row(ds: pd.DataFrame, date: str, ticker: str) -> pd.Series:
    return ds[(ds["date"] == pd.Timestamp(date)) & (ds["ticker"] == ticker)].iloc[0]


def test_features_and_target_formulas():
    p = _prices()
    ds = build_dataset(p)
    t = p.index[20]
    row = _row(ds, t, "AAA")
    assert row["ret_6m"] == pytest.approx(p["AAA"].iloc[20] / p["AAA"].iloc[14] - 1)
    assert row["ret_12m"] == pytest.approx(p["AAA"].iloc[20] / p["AAA"].iloc[8] - 1)
    assert row[TARGET] == pytest.approx(p["AAA"].iloc[21] / p["AAA"].iloc[20] - 1)


def test_features_do_not_depend_on_future_prices():
    p = _prices()
    t = p.index[20]
    base = _row(build_dataset(p), t, "AAA")

    shocked = p.copy()
    shocked.loc[shocked.index > t, "AAA"] *= 3  # change everything after t
    new = _row(build_dataset(shocked), t, "AAA")

    assert new["ret_6m"] == base["ret_6m"] and new["ret_12m"] == base["ret_12m"]
    assert new[TARGET] != base[TARGET]  # only the target sees the future


def test_missing_month_does_not_shift_lookbacks():
    p = _prices()
    gap = p.index[10]
    p.loc[gap, "AAA"] = np.nan  # a missing month must stay a gap, not collapse the series
    ds = build_dataset(p)
    t = p.index[16]  # 6 months after the gap
    assert np.isnan(_row(ds, t, "AAA")["ret_6m"])
    assert not np.isnan(_row(ds, t, "BBB")["ret_6m"])
    assert gap not in set(ds[ds["ticker"] == "AAA"]["date"])


def test_short_history_is_nan_not_dropped():
    p = _prices()
    p.loc[p.index[:15], "BBB"] = np.nan  # ETF launched later
    ds = build_dataset(p)
    first = ds[ds["ticker"] == "BBB"].iloc[0]
    assert first["date"] == p.index[15]
    assert np.isnan(first["ret_6m"]) and np.isnan(first["ret_12m"])


def test_last_month_is_live_row_without_target():
    ds = build_dataset(_prices())
    live = live_frame(ds)
    assert set(live["ticker"]) == {"AAA", "BBB"}
    assert live[TARGET].isna().all()
    assert training_frame(ds)["date"].max() < ds["date"].max()
    assert training_frame(ds)[[*FEATURES, TARGET]].notna().all().all()


def test_incomplete_month_is_dropped():
    days = pd.bdate_range("2026-09-01", "2026-11-12")  # data stops mid-November
    daily = pd.DataFrame({"AAA": np.arange(len(days), dtype=float) + 100}, index=days)
    monthly = to_month_end(daily)
    assert list(monthly.index) == [pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-31")]
    # the month-end value is the last close on or before the month-end date
    assert monthly.loc["2026-09-30", "AAA"] == daily.loc["2026-09-30", "AAA"]


def test_cached_dataset_matches_cached_prices():
    """Spot check on the real data: SPY's stored target equals next month / this month."""
    from quant.prices import PRICES_PATH, load_prices

    if not PRICES_PATH.exists():
        pytest.skip("prices not downloaded")
    prices = load_prices()
    ds = build_dataset(prices)
    t = prices.index[-3]
    expected = prices["SPY"].iloc[-2] / prices["SPY"].iloc[-3] - 1
    assert _row(ds, t, "SPY")[TARGET] == pytest.approx(expected)
