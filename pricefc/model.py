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
