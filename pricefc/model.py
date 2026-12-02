"""Train on everything known before the target day and predict that day."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from . import config
from .features import CORE_FEATURES, FEATURES


def day_bounds(day) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC start/end of a local (Europe/Berlin) calendar day, DST-safe."""
    start = pd.Timestamp(day).tz_localize(config.TZ)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(config.TZ)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def recency_weights(index: pd.DatetimeIndex, until: pd.Timestamp, half_life_days) -> np.ndarray:
    if not half_life_days:
        return np.ones(len(index))
    age_days = (until - index).total_seconds().to_numpy() / 86400
    return 0.5 ** (age_days / half_life_days)


ACTIVE = object()  # "use the settings in model/active.json" (see tuning.py)


def train(feats: pd.DataFrame, until: pd.Timestamp,
          half_life_days=ACTIVE,
          window_days=ACTIVE,
          params=None,
          features=None) -> LGBMRegressor:
    """Fit on rows before `until` whose features and target are all known.

    Settings not passed explicitly come from the self-tuned model/active.json,
    or from config.py when no tuning round has promoted anything yet.
    """
    if half_life_days is ACTIVE or window_days is ACTIVE or params is None:
        from .tuning import active_settings, _lgbm
        active = active_settings()
        half_life_days = active["half_life_days"] if half_life_days is ACTIVE else half_life_days
        window_days = active["window_days"] if window_days is ACTIVE else window_days
        params = params or _lgbm(active["lgbm"])
    features = list(features or FEATURES)
    train_df = feats[feats.index < until].dropna(subset=CORE_FEATURES + ["target"])
    if window_days:
        train_df = train_df[train_df.index >= until - pd.Timedelta(days=window_days)]
    w = recency_weights(train_df.index, until, half_life_days)
    members = []
    for i, objective in enumerate(config.ENSEMBLE_OBJECTIVES):
        p = dict(params, random_state=i)
        if objective != p.get("objective", "huber"):
            p["objective"] = objective
            if objective != "huber":
                p.pop("alpha", None)
        m = LGBMRegressor(**p)
        m.fit(train_df[features], train_df.target, sample_weight=w)
        members.append(m)
    return Ensemble(members, features)


class Ensemble:
    """Average of LightGBM models with different losses (Huber + squared error).

    Huber is robust to spikes, squared error chases them; the average had the lowest
    RMSE in the 10-year walk-forward test (docs/rmse_research.md).
    """

    def __init__(self, members, features=None):
        self.members = members
        self.features = features

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def predict_day(model, feats: pd.DataFrame, day) -> pd.DataFrame:
    start, end = day_bounds(day)
    rows = feats[(feats.index >= start) & (feats.index < end)]
    expected = int((end - start) / pd.Timedelta(hours=1))  # 23, 24 or 25 with DST
    if len(rows) < expected or rows[CORE_FEATURES].isna().any().any():
        missing = rows[CORE_FEATURES].columns[rows[CORE_FEATURES].isna().any()].tolist() or ["hours"]
        raise ValueError(f"inputs for {day} are not complete yet "
                         f"({len(rows)}/{expected} hours, missing: {missing})")
    out = pd.DataFrame(index=rows.index)
    out["baseline"] = rows.price_lag_24
    cols = getattr(model, "features", None) or FEATURES
    out["forecast"] = rows.price_lag_24 + model.predict(rows[cols])
    out["actual"] = rows.price
    return out


# ---------------------------------------------------------------- P10/P90 band

BAND_QUANTILES = (0.1, 0.9)
CALIBRATION_DAYS = 60  # conformal calibration: how far the band missed on the last 60 days


class Band:
    """P10/P90 of the price from quantile regression on the point model's inputs, widened
    (or narrowed) by split-conformal calibration so that ~80 % of hours land inside.

    The quantile models are first fitted without the last CALIBRATION_DAYS and scored on
    them; the 80 % quantile of the misses max(p10 - price, price - p90) is the correction.
    Then they are refitted on everything. Walk-forward 2022–2026 (docs/quantile_research.md):
    coverage 80 % instead of 73 % with the old band, same width, lower pinball loss.
    """

    def __init__(self, low, high, adjust):
        self.low, self.high, self.adjust = low, high, adjust

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo = rows.price_lag_24.to_numpy() + self.low.predict(rows[self.low.feature_name_])
        hi = rows.price_lag_24.to_numpy() + self.high.predict(rows[self.high.feature_name_])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return lo - self.adjust, hi + self.adjust


def _fit_quantiles(train_df, until, half_life_days, params, features):
    w = recency_weights(train_df.index, until, half_life_days)
    out = []
    for a in BAND_QUANTILES:
        p = dict(params, objective="quantile", alpha=a)
        m = LGBMRegressor(**p)
        m.fit(train_df[features], train_df.target, sample_weight=w)
        out.append(m)
    return out


def train_band(feats: pd.DataFrame, until: pd.Timestamp, features=None,
               half_life_days=ACTIVE, window_days=ACTIVE, params=None) -> Band:
    if half_life_days is ACTIVE or window_days is ACTIVE or params is None:
        from .tuning import active_settings, _lgbm
        active = active_settings()
        half_life_days = active["half_life_days"] if half_life_days is ACTIVE else half_life_days
        window_days = active["window_days"] if window_days is ACTIVE else window_days
        params = params or _lgbm(active["lgbm"])
    params = {k: v for k, v in params.items() if k != "alpha"}
    features = list(features or FEATURES)
    d = feats[feats.index < until].dropna(subset=CORE_FEATURES + ["target"])
    if window_days:
        d = d[d.index >= until - pd.Timedelta(days=window_days)]
    cut = until - pd.Timedelta(days=CALIBRATION_DAYS)
    adjust = 0.0
    if (d.index < cut).sum() > 24 * 180:
        low, high = _fit_quantiles(d[d.index < cut], cut, half_life_days, params, features)
        cal = d[d.index >= cut]
        lo = low.predict(cal[features])
        hi = high.predict(cal[features])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        miss = np.maximum(lo - cal.target.to_numpy(), cal.target.to_numpy() - hi)
        adjust = float(np.quantile(miss, 0.8))
    low, high = _fit_quantiles(d, until, half_life_days, params, features)
    return Band(low, high, adjust)
