"""Negative-price risk and a price range for each hour of the next day.

- p_negative: probability that the hour clears below 0 €/MWh (LightGBM classifier)
- price_p10 / price_p90: 10 % and 90 % quantiles of the price (LightGBM quantile
  regression). For hours with a high p_negative, price_p10 says how deep it could go.

Same information set as the v3 model: day-ahead forecasts for D and prices up to D-1.
Negative prices come from low residual load (lots of sun/wind, little demand), mostly
around midday on sunny spring/summer days and weekends, so absolute levels matter here
(not only the change vs. yesterday as in v3).
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from . import config
from .model import recency_weights

RISK_FEATURES = [
    "residual_load", "load", "wind_on", "wind_off", "solar", "renewable_share",
    "d_residual_load", "hour", "weekday", "price_lag_24", "price_min_prev_24h",
    "neg_hours_prev_24h",
]
QUANTILES = {"price_p10": 0.1, "price_p90": 0.9}
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15,
              min_child_samples=30, verbose=-1)
# Quantile trees overfit easily and then give ranges that are too narrow.
QUANTILE_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=7,
                       min_child_samples=200, verbose=-1)


def add_risk_features(feats: pd.DataFrame) -> pd.DataFrame:
    f = feats.copy()
    renewables = f.wind_on + f.wind_off + f.solar
    f["renewable_share"] = renewables / f.load
    lagged = f.price_lag_24
    # Over the 24 hours ending 24 h before the target hour: all known before the auction.
    f["price_min_prev_24h"] = lagged.rolling("24h", min_periods=12).min()
    f["neg_hours_prev_24h"] = (lagged < 0).astype(float).where(lagged.notna()) \
        .rolling("24h", min_periods=12).sum()
    return f


def train(feats: pd.DataFrame, until: pd.Timestamp, half_life_days=config.RISK_HALF_LIFE_DAYS,
          window_days=None):
    f = add_risk_features(feats)
    d = f[f.index < until].dropna(subset=RISK_FEATURES + ["price"])
    if window_days:
        d = d[d.index >= until - pd.Timedelta(days=window_days)]
    w = recency_weights(d.index, until, half_life_days)
    models = {}
    y = (d.price < 0).astype(int)
    if y.nunique() == 2:
        clf = LGBMClassifier(**PARAMS)
        clf.fit(d[RISK_FEATURES], y, sample_weight=w)
        models["p_negative"] = clf
    else:
        models["p_negative"] = None  # no negative hour in the training data
    # Quantiles of the change vs. yesterday (like v3), so a shift in the overall price
    # level does not throw the range off; the level is added back in predict().
    for name, alpha in QUANTILES.items():
        m = LGBMRegressor(objective="quantile", alpha=alpha, **QUANTILE_PARAMS)
        m.fit(d[RISK_FEATURES], d.price - d.price_lag_24, sample_weight=w)
        models[name] = m
    return models


def predict(models, feats: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    f = add_risk_features(feats).reindex(index)
    X = f[RISK_FEATURES]
    out = pd.DataFrame(index=index)
    clf = models["p_negative"]
    out["p_negative"] = clf.predict_proba(X)[:, 1] if clf is not None else 0.0
    for name in QUANTILES:
        out[name] = f.price_lag_24 + models[name].predict(X)
    # Quantile models are fitted separately; keep them ordered.
    lo = np.minimum(out.price_p10, out.price_p90)
    hi = np.maximum(out.price_p10, out.price_p90)
    out["price_p10"], out["price_p90"] = lo, hi
    return out


def supply_demand(feats: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Forecast demand, renewable supply and residual load in MW (= MWh per hour)."""
    f = feats.reindex(index)
    return pd.DataFrame({
        "load_mw": f.load,
        "wind_on_mw": f.wind_on,
        "wind_off_mw": f.wind_off,
        "solar_mw": f.solar,
        "renewables_mw": f.wind_on + f.wind_off + f.solar,
        "residual_load_mw": f.residual_load,
    }, index=index)
