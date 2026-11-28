"""Feature engineering for model v3: learn the change vs. the same hour yesterday.

Every input is known before the day-ahead auction closes (12:00 on D-1):
day-ahead forecasts of wind, solar and load for day D, and prices up to day D-1.
"""

import pandas as pd

from . import config

FEATURES = [
    "d_wind_on", "d_wind_off", "d_solar", "d_load", "d_residual_load",
    "residual_load", "hour", "weekday", "price_lag_24",
]
DRIVERS = ["wind_on", "wind_off", "solar", "load", "residual_load"]


def _lag(s: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier, by timestamp (not by row, so gaps don't shift data)."""
    return s.shift(freq=f"{hours}h").reindex(s.index)


def build(history: pd.DataFrame) -> pd.DataFrame:
    df = history.copy()
    # Make sure the index is a gap-free hourly grid so tomorrow's rows exist too.
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    df = df.reindex(full)
    df["residual_load"] = df.load - df.wind_on - df.wind_off - df.solar
    for c in DRIVERS:
        df[f"d_{c}"] = df[c] - _lag(df[c], 24)
    local = df.index.tz_convert(config.TZ)
    df["hour"] = local.hour
    df["weekday"] = local.weekday
    df["price_lag_24"] = _lag(df.price, 24)
    df["target"] = df.price - df.price_lag_24
    return df
