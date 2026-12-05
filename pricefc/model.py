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

# The P10/P90 band is built from quantile models at 0.2/0.8, widened by calibration to an
# 82 % target. Walk-forward 2022–2026 (docs/band_research.md): narrower than 0.1/0.9 models
# calibrated to 80 % (5 years -2 %, Aug–Dec 2026 -10 %) with coverage 82 % / 80 % instead of
# 80 % / 80 %. The 0.1/0.9 models overfit the tails (58 % inside before calibration), so the
# constant correction had to be large in every hour.
BAND_QUANTILES = (0.2, 0.8)
BAND_LEVEL = 0.82
MID_QUANTILES = (0.25, 0.5, 0.75)
CALIBRATION_DAYS = 60  # conformal calibration: how far the band missed on the last 60 days
# Extra LightGBM settings for the P10/P90 models and the P25/P50/P75 models (on top of the
# point model's settings). The P25/P50/P75 ones are the regularised trees of the study.
BAND_PARAMS: dict = {}
MID_PARAMS = dict(num_leaves=15, min_child_samples=300, colsample_bytree=0.7,
                  subsample=0.8, subsample_freq=1, reg_lambda=10)
MID_FLOOR = 2.5  # EUR/MWh: smallest half-width used to scale the P25/P75 calibration


class Band:
    """P10/P90 of the price from quantile regression on the point model's inputs (models at
    BAND_QUANTILES), widened by split-conformal calibration so that ~BAND_LEVEL of hours
    land inside.

    The quantile models are first fitted without the last CALIBRATION_DAYS and scored on
    them; the BAND_LEVEL quantile of the misses max(low - price, price - high) is the
    correction. Then they are refitted on everything. Walk-forward 2022–2026:
    docs/quantile_research.md (calibration), docs/band_research.md (0.2/0.8 models, 82 %).

    P25/P50/P75 (a 50 % band and the median, as probabilistic vendors publish them):
    quantile models at 0.25/0.5/0.75; P25/P75 are stretched around P50 by a factor
    `mid_k` calibrated on the same 60 days so that ~50 % of hours land inside
    (docs/band_research.md).
    """

    def __init__(self, low, high, adjust, mid=None, mid_k=1.0):
        self.low, self.high, self.adjust = low, high, adjust
        self.mid, self.mid_k = mid, mid_k

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo = rows.price_lag_24.to_numpy() + self.low.predict(rows[self.low.feature_name_])
        hi = rows.price_lag_24.to_numpy() + self.high.predict(rows[self.high.feature_name_])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return lo - self.adjust, hi + self.adjust

    def predict_mid(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """P25, P50, P75, kept inside P10..P90."""
        q = _mid_raw(self.mid, rows)
        dl, du = np.maximum(q[1] - q[0], MID_FLOOR), np.maximum(q[2] - q[1], MID_FLOOR)
        lo, hi = self.predict(rows)
        p50 = np.clip(q[1], lo, hi)
        return np.clip(p50 - self.mid_k * dl, lo, p50), p50, np.clip(p50 + self.mid_k * du, p50, hi)


def _mid_raw(models, rows):
    base = rows.price_lag_24.to_numpy()
    return np.sort([base + m.predict(rows[m.feature_name_]) for m in models], axis=0)


def _fit_quantiles(train_df, until, half_life_days, params, features, quantiles=BAND_QUANTILES,
                   extra=None):
    w = recency_weights(train_df.index, until, half_life_days)
    out = []
    for a in quantiles:
        p = dict(params, **(BAND_PARAMS if extra is None else extra), objective="quantile", alpha=a)
        m = LGBMRegressor(**p)
        m.fit(train_df[features], train_df.target, sample_weight=w)
        out.append(m)
    return out


def train_band(feats: pd.DataFrame, until: pd.Timestamp, features=None,
               half_life_days=ACTIVE, window_days=ACTIVE, params=None, mid=True) -> Band:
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
    adjust, mid_k = 0.0, 1.0
    if (d.index < cut).sum() > 24 * 180:
        early = d[d.index < cut]
        low, high = _fit_quantiles(early, cut, half_life_days, params, features)
        cal = d[d.index >= cut]
        y = cal.target.to_numpy()
        lo = low.predict(cal[features])
        hi = high.predict(cal[features])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        miss = np.maximum(lo - y, y - hi)
        adjust = float(np.quantile(miss, BAND_LEVEL))
        if mid:
            q = np.sort([m.predict(cal[features]) for m in
                         _fit_quantiles(early, cut, half_life_days, params, features, MID_QUANTILES, MID_PARAMS)], axis=0)
            dl, du = np.maximum(q[1] - q[0], MID_FLOOR), np.maximum(q[2] - q[1], MID_FLOOR)
            mid_k = float(np.quantile(np.maximum((q[1] - y) / dl, (y - q[1]) / du), 0.5))
    low, high = _fit_quantiles(d, until, half_life_days, params, features)
    mids = _fit_quantiles(d, until, half_life_days, params, features, MID_QUANTILES, MID_PARAMS) if mid else None
    return Band(low, high, adjust, mids, mid_k)
