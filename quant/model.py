"""Walk-forward XGBoost for cross-sectional ETF return prediction.

At each month-end d the model is fit only on rows from months strictly before d. A row dated t has
its target realised at t+1 <= d, so nothing in the fit looks past d. Features are cross-sectionally
standardised per month (see ``signals.zscore_cross_section``) and the target is demeaned per month,
so the model learns relative performance, not market direction.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import xgboost as xgb

# Small, heavily regularised trees: ~4,000 noisy monthly rows do not support a deep model, and the
# parameters are fixed up front (not tuned on the evaluation period) to avoid overfitting the test.
XGB_PARAMS: dict = {
    "objective": "reg:squarederror",
    "max_depth": 3,
    "eta": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "min_child_weight": 20,
    "lambda": 10.0,
    "seed": 0,
    "nthread": 4,
    "verbosity": 0,
}
XGB_ROUNDS = 200
CAT_SUFFIX = "_cat"  # features named *_cat hold integer category codes and use XGBoost's native categorical splits

# fit(X, y, feature_names) -> (predict(X) -> array, share of total gain per feature)
Fit = Callable[[np.ndarray, np.ndarray, list[str]], tuple[Callable[[np.ndarray], np.ndarray], pd.Series]]


def demean_target(df: pd.DataFrame, target: str, by: str = "date") -> pd.Series:
    return df[target] - df.groupby(by)[target].transform("mean")


def _matrix(X: np.ndarray, names: list[str], y: np.ndarray | None = None) -> xgb.DMatrix:
    types = ["c" if n.endswith(CAT_SUFFIX) else "q" for n in names]
    return xgb.DMatrix(X, label=y, feature_names=names, feature_types=types, enable_categorical=True)


def xgboost_fit(params: dict | None = None, rounds: int = XGB_ROUNDS) -> Fit:
    """Gradient-boosted trees. The returned info holds each feature's share of total gain.

    Features whose name ends in ``_cat`` are treated as categorical (integer codes); a category
    not seen in the training window is handled by XGBoost like a missing value.
    """
    params = {**XGB_PARAMS, **(params or {})}

    def fit(X: np.ndarray, y: np.ndarray, names: list[str]):
        booster = xgb.train(params, _matrix(X, names, y), num_boost_round=rounds)
        gain = pd.Series(booster.get_score(importance_type="total_gain")).reindex(names).fillna(0.0)
        share = gain / gain.sum() if gain.sum() > 0 else gain
        return (lambda Z: booster.predict(_matrix(Z, names))), share

    return fit


def walk_forward_fit(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    fit: Fit | None = None,
    min_train_months: int = 36,
    winsor: float = 0.01,
    refit_every: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window predictions (XGBoost unless another ``fit`` is given).

    ``target`` is the (already month-demeaned) training target, winsorised at ``winsor`` /
    ``1 - winsor`` quantiles of each training window. The model is refit every ``refit_every``
    months and reused in between; it is always trained on months before the prediction month.
    Returns ``(predictions, feature importance at each refit)``; predictions include the latest
    month even if its target is unknown, so the same call produces the live ranking.
    """
    fit = fit or xgboost_fit()
    df = df.sort_values(["date", "ticker"])
    preds, infos, predict, since_fit = [], [], None, 0
    for d in sorted(df["date"].unique()):
        test = df[df["date"] == d].dropna(subset=features)
        train = df[df["date"] < d].dropna(subset=[*features, target])
        if train["date"].nunique() < min_train_months or test.empty:
            continue
        if predict is None or since_fit >= refit_every:
            y = train[target].clip(*train[target].quantile([winsor, 1 - winsor]))
            predict, info = fit(train[features].to_numpy(), y.to_numpy(), features)
            infos.append(info.rename(d))
            since_fit = 0
        since_fit += 1
        preds.append(pd.DataFrame({"date": d, "ticker": test["ticker"].to_numpy(), "pred": predict(test[features].to_numpy())}))
    if not preds:
        raise ValueError("not enough history to fit any window")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(infos)
