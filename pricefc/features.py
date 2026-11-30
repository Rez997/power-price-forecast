"""Feature engineering for model v3/v4: learn the change vs. the same hour yesterday.

Every input is known before the day-ahead auction closes (12:00 on D-1):
day-ahead forecasts of wind, solar and load for day D, and prices up to day D-1.
"""

import pandas as pd

from . import config

# Inputs that must be present for a forecast; the v4 extras may be missing (e.g. a gap
# in last week's prices) and LightGBM then routes those rows by its learned default.
CORE_FEATURES = [
    "d_wind_on", "d_wind_off", "d_solar", "d_load", "d_residual_load",
    "residual_load", "hour", "weekday", "price_lag_24",
]
FEATURES = [
    "d_wind_on", "d_wind_off", "d_solar", "d_load", "d_residual_load",
    "residual_load", "hour", "weekday", "price_lag_24",
    # v4: last week's price, yesterday's price shape, the shape of tomorrow's residual load
    "price_lag_25", "price_lag_168", "week_change", "d7_residual_load",
    "yday_mean", "yday_max", "yday_min", "lag24_vs_yday_mean",
    "rl_day_mean", "rl_day_max", "rl_vs_day_mean", "rl_ramp", "d_rl_day_mean",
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
    df["price_lag_25"] = _lag(df.price, 25)
    df["price_lag_168"] = _lag(df.price, 168)
    df["week_change"] = df.price_lag_24 - df.price_lag_168
    df["d7_residual_load"] = df.residual_load - _lag(df.residual_load, 168)
    # Yesterday's (local day D-1) price level and range, the same for every hour of D.
    day = pd.DatetimeIndex(local.tz_localize(None)).normalize()  # local calendar date, DST-safe
    stats = df.price.groupby(day).agg(["mean", "max", "min"])
    stats.index = stats.index + pd.Timedelta(days=1)
    for c in ["mean", "max", "min"]:
        df[f"yday_{c}"] = stats[c].reindex(day).to_numpy()
    df["lag24_vs_yday_mean"] = df.price_lag_24 - df.yday_mean
    # Shape of day D's residual load (all day-ahead forecasts, known before the auction).
    rl = df.residual_load.groupby(day)
    df["rl_day_mean"] = rl.transform("mean")
    df["rl_day_max"] = rl.transform("max")
    df["rl_vs_day_mean"] = df.residual_load - df.rl_day_mean
    df["rl_ramp"] = df.residual_load - _lag(df.residual_load, 1)
    df["d_rl_day_mean"] = df.rl_day_mean - _lag(df.rl_day_mean, 24)
    df["target"] = df.price - df.price_lag_24
    return df
