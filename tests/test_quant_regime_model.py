import numpy as np
import pandas as pd
import pytest

from quant.evaluate import monthly_ic
from quant.model import demean_target, walk_forward_fit, xgboost_fit
from quant.pipeline import compare_models, yearly_returns
from quant.regimes import REGIME_ORDER, add_regime

FIT = xgboost_fit({"nthread": 1}, rounds=80)


def _regime_dependent_panel(months: int = 90, n: int = 14, seed: int = 0):
    """Momentum works in one regime and reverses in the other: only a regime-aware model can use it."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-31", periods=months, freq="ME")
    regime = np.where(np.arange(months) % 2 == 0, "growth_disinflation", "rate_hike_pressure")
    rows = []
    for d, r in zip(dates, regime):
        x = rng.normal(size=n)
        sign = 1.0 if r == "growth_disinflation" else -1.0
        y = 0.05 * sign * x + rng.normal(scale=0.01, size=n)
        rows += [{"date": d, "ticker": f"T{i}", "x": x[i], "fwd_ret_1m": y[i]} for i in range(n)]
    df = pd.DataFrame(rows)
    return df, pd.DataFrame({"date": dates, "regime": regime})


def test_add_regime_maps_each_month_to_a_stable_code():
    df, regimes = _regime_dependent_panel(months=6)
    out = add_regime(df, regimes)
    assert len(out) == len(df)
    assert set(out["regime"]) == {"growth_disinflation", "rate_hike_pressure"}
    assert (out.loc[out["regime"] == "rate_hike_pressure", "regime_cat"] == float(REGIME_ORDER.index("rate_hike_pressure"))).all()


def test_add_regime_rejects_months_without_a_regime():
    df, regimes = _regime_dependent_panel(months=6)
    with pytest.raises(ValueError):
        add_regime(df, regimes.iloc[:-1])


def test_categorical_regime_lets_the_model_learn_a_regime_dependent_effect():
    df, regimes = _regime_dependent_panel()
    df = add_regime(df, regimes)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    without, _ = walk_forward_fit(df, ["x"], "y_cs", FIT, min_train_months=24)
    with_reg, imp = walk_forward_fit(df, ["x", "regime_cat"], "y_cs", FIT, min_train_months=24)
    ic_without = monthly_ic(df.merge(without, on=["date", "ticker"]), "pred", "fwd_ret_1m").mean()
    ic_with = monthly_ic(df.merge(with_reg, on=["date", "ticker"]), "pred", "fwd_ret_1m").mean()
    assert abs(ic_without) < 0.2 and ic_with > 0.6
    assert imp["regime_cat"].iloc[-1] > 0.2  # the categorical feature actually carries gain


def test_regime_model_never_uses_the_prediction_month_or_later():
    df, regimes = _regime_dependent_panel()
    df = add_regime(df, regimes)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    d = sorted(df["date"].unique())[50]
    base, _ = walk_forward_fit(df, ["x", "regime_cat"], "y_cs", FIT, min_train_months=24)
    shocked = df.copy()
    shocked.loc[shocked["date"] >= d, "y_cs"] += 100.0
    new, _ = walk_forward_fit(shocked, ["x", "regime_cat"], "y_cs", FIT, min_train_months=24)
    a = base[base["date"] == d].set_index("ticker")["pred"]
    b = new[new["date"] == d].set_index("ticker")["pred"]
    assert a.to_numpy() == pytest.approx(b.loc[a.index].to_numpy())


def test_unseen_regime_in_the_training_window_does_not_break_prediction():
    df, regimes = _regime_dependent_panel(months=60)
    regimes.loc[regimes.index[-1], "regime"] = "stagflation_risk"  # first appears in the last month
    df = add_regime(df, regimes)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    preds, _ = walk_forward_fit(df, ["x", "regime_cat"], "y_cs", FIT, min_train_months=24)
    assert np.isfinite(preds["pred"]).all() and preds["date"].max() == df["date"].max()


def test_compare_models_and_yearly_returns():
    df, regimes = _regime_dependent_panel()
    df = add_regime(df, regimes)
    df["y_cs"] = demean_target(df, "fwd_ret_1m")
    res = {}
    for name, feats in {"base": ["x"], "regime": ["x", "regime_cat"]}.items():
        preds, imp = walk_forward_fit(df, feats, "y_cs", FIT, min_train_months=24)
        res[name] = (df.merge(preds, on=["date", "ticker"]), imp)
    cmp = compare_models(res, {"regime": "base"}, oos_start="2021-01-01", k=3, cost_bps=0).set_index("period")
    assert cmp.loc["all", "return_diff_%/mo"] > 0 and cmp.loc["all", "ic_diff"] > 0.5
    assert cmp.loc["all", "months"] == cmp.loc["before 2021", "months"] + cmp.loc["2021+", "months"]
    yr = yearly_returns(res, k=3, cost_bps=0)
    assert set(yr.columns) == {"base", "regime", "equal-weight universe"} and yr.index.is_monotonic_increasing
