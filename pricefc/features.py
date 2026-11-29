"""Feature engineering for model v3: learn the change vs. the same hour yesterday.

Every input is known before the day-ahead auction closes (12:00 on D-1):
day-ahead forecasts of wind, solar and load for day D, and prices up to day D-1.
"""

import pandas as pd

from . import config, holidays_de

FEATURES = [
    "d_wind_on", "d_wind_off", "d_solar", "d_load", "d_residual_load",
    "residual_load", "hour", "weekday", "price_lag_24",
    # Calendar: a holiday today or yesterday changes demand the same way a Sunday does.
    "holiday", "holiday_prev", "day_type", "day_type_prev",
    # Wind and solar together: how much of the load renewables cover, and its change.
    "renewable_share", "d_renewable_share", "load",
]
BASE_FEATURES = FEATURES[:9]
DRIVERS = ["wind_on", "wind_off", "solar", "load", "residual_load"]


def _lag(s: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier, by timestamp (not by row, so gaps don't shift data)."""
    return s.shift(freq=f"{hours}h").reindex(s.index)


def _day_type(weekday, holiday: pd.Series) -> pd.Series:
    """0 working day, 1 Saturday, 2 Sunday or national holiday (regional ones in between)."""
    wk = pd.Series(weekday, index=holiday.index)
    base = (wk == 5).astype(float) + 2 * (wk == 6).astype(float)
    return pd.concat([base, 2 * holiday], axis=1).max(axis=1).clip(upper=2)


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
    dates = pd.Series(local.date, index=df.index)
    df["holiday"] = dates.map(holidays_de.score).astype(float)
    df["holiday_prev"] = (dates - pd.Timedelta(days=1)).map(holidays_de.score).astype(float)
    df["day_type"] = _day_type(local.weekday, df.holiday)
    df["day_type_prev"] = _day_type((local - pd.Timedelta(days=1)).weekday, df.holiday_prev)
    df["renewable_share"] = (df.wind_on + df.wind_off + df.solar) / df.load
    df["d_renewable_share"] = df.renewable_share - _lag(df.renewable_share, 24)
    df["price_lag_24"] = _lag(df.price, 24)
    df["target"] = df.price - df.price_lag_24
    return df
