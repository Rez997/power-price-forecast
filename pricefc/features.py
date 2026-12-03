"""Feature engineering for model v3/v4/v5: learn the change vs. the same hour yesterday.

Every input is known before the day-ahead auction closes (12:00 on D-1):
day-ahead forecasts of wind, solar and load for day D, and prices up to day D-1.
v5 adds neighbouring markets, cross-border flows, gas and carbon (pricefc/market.py):
neighbour prices of D-1, flows of D-2 and the gas/carbon settlement of D-2.
"""

import numpy as np
import pandas as pd

from . import config
from .market import BORDERS, ZONES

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
# v5: gas and carbon (settlement of D-2)
FUEL_FEATURES = ["gas", "gas_chg", "gas_chg_week", "gas_cost_vs_lag24", "gas_cost_vs_yday_max",
                 "co2_ret", "co2_ret_week"]
# v5: neighbour prices of D-1 and their spread to Germany
NEIGHBOUR_FEATURES = [f"{z}_{k}" for z in ZONES for k in ("lag24", "spread24")] \
    + ["nb_spread_mean", "nb_chg_mean", "nb_vs_de_chg"]
# v5: physical flows and scheduled exchanges of D-2
FLOW_FEATURES = [f"{p}_{k}" for p in ("flow", "sched") for k in ("net_lag48", "net_d2_mean")] \
    + [f"{p}_{b}_lag48" for p in ("flow", "sched") for b in BORDERS]
# Scarcity: how tight D is compared with the past year (docs/spike_research.md). All from
# day-ahead forecasts compared with their own history up to the day before.
SCARCITY_FEATURES = ["rl_vs_q95", "rl_rank_year", "wind_share", "rl_day_max_vs_q95",
                     "evening_low_wind", "fuel_x_tight", "nb_rl_vs_q95"]
FEATURES = FEATURES + FUEL_FEATURES + NEIGHBOUR_FEATURES + FLOW_FEATURES + SCARCITY_FEATURES
# v6: neighbours' day-ahead load and wind+solar forecasts for D (ENTSO-E, pricefc/entsoe.py).
# The wind/solar part is published by 18:00 on D-1, so a forecast uses v6 only when every
# value for D is there and falls back to FEATURES (v5) otherwise (see cli._run_forecast).
NB_FC_FEATURES = ["nb_load_fc", "d_nb_load_fc", "nb_res_fc", "d_nb_res_fc", "nb_residual", "d_nb_residual"] \
    + [f"{k}{z}_resid_fc" for z in ("FR", "NL", "PL", "AT") for k in ("", "d_")]
FEATURES_V6 = FEATURES + NB_FC_FEATURES
DRIVERS = ["wind_on", "wind_off", "solar", "load", "residual_load"]


def _lag(s: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier, by timestamp (not by row, so gaps don't shift data)."""
    return s.shift(freq=f"{hours}h").reindex(s.index)


def build(history: pd.DataFrame, market=None, neighbours=None) -> pd.DataFrame:
    """Features for every hour. `market` = (hourly, daily) from market.load(); without it
    the v5 inputs are empty and the model routes them as missing. `neighbours` = hourly
    ENTSO-E forecasts from entsoe.load() (v6)."""
    df = history[config.COLUMNS].copy()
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
    hourly, daily = market if market is not None else (pd.DataFrame(), pd.DataFrame())
    _add_market(df, hourly.reindex(df.index), daily, day)
    _add_neighbour_forecasts(df, neighbours if neighbours is not None else pd.DataFrame())
    return _add_scarcity(df)


def _add_scarcity(df: pd.DataFrame) -> pd.DataFrame:
    """Residual load vs its 95th percentile / median over the past year (shifted a day),
    wind share, the day's peak vs that percentile, windless evening hours, gas cost scaled
    by tightness, and the same for the neighbours' residual load."""
    new = {}
    rl = df.residual_load
    past = rl.shift(24)
    q95 = past.rolling(24 * 365, min_periods=24 * 60).quantile(0.95)
    q50 = past.rolling(24 * 365, min_periods=24 * 60).quantile(0.5)
    new["rl_vs_q95"] = rl - q95
    new["rl_rank_year"] = (rl - q50) / (q95 - q50)
    new["wind_share"] = (df.wind_on + df.wind_off) / df.load
    new["rl_day_max_vs_q95"] = df.rl_day_max - q95
    new["evening_low_wind"] = (df.hour.between(16, 20) & (new["wind_share"] < 0.15)).astype(float)
    new["fuel_x_tight"] = 2 * df.gas * new["rl_rank_year"].clip(lower=0)
    nq = df.nb_residual.shift(24).rolling(24 * 365, min_periods=24 * 60).quantile(0.95)
    new["nb_rl_vs_q95"] = df.nb_residual - nq
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def _add_neighbour_forecasts(df: pd.DataFrame, nb: pd.DataFrame) -> None:
    nb = nb.reindex(df.index)
    load = [c for c in nb if c.endswith("_load_fc")]
    res = [c for c in nb if c.endswith("_res_fc")]
    # As in the tested version (tools/entsoe_research.py): a sum needs half of the zones.
    df["nb_load_fc"] = nb[load].sum(axis=1, min_count=len(load) // 2) if load else np.nan
    df["nb_res_fc"] = nb[res].sum(axis=1, min_count=len(res) // 2) if res else np.nan
    df["nb_residual"] = df.nb_load_fc - df.nb_res_fc
    for z in ("FR", "NL", "PL", "AT"):
        if f"{z}_load_fc" in nb and f"{z}_res_fc" in nb:
            df[f"{z}_resid_fc"] = nb[f"{z}_load_fc"] - nb[f"{z}_res_fc"].fillna(0)
        else:
            df[f"{z}_resid_fc"] = np.nan
    for c in ["nb_load_fc", "nb_res_fc", "nb_residual"] + [f"{z}_resid_fc" for z in ("FR", "NL", "PL", "AT")]:
        df[f"d_{c}"] = df[c] - _lag(df[c], 24)


def _daily_known(s: pd.Series, day: pd.DatetimeIndex, lag_days: int) -> np.ndarray:
    """Last close on or before local day D - lag_days, for every row's day D."""
    s = s.dropna()
    if s.empty:
        return np.full(len(day), np.nan)
    cal = pd.date_range(min(s.index.min(), day.min()), day.max(), freq="D")
    return s.reindex(cal).ffill().reindex(day - pd.Timedelta(days=lag_days)).to_numpy()


def _col(frame: pd.DataFrame, name: str, index) -> pd.Series:
    return frame[name] if name in frame else pd.Series(np.nan, index=index)


def _add_market(df: pd.DataFrame, hourly: pd.DataFrame, daily: pd.DataFrame, day) -> None:
    gas, co2 = _col(daily, "gas", daily.index), _col(daily, "co2", daily.index)
    df["gas"] = _daily_known(gas, day, 2)
    df["gas_chg"] = df.gas - _daily_known(gas, day, 3)
    df["gas_chg_week"] = df.gas - _daily_known(gas, day, 9)
    # Fuel cost of a ~50 % efficient gas plant vs yesterday's price
    df["gas_cost_vs_lag24"] = 2 * df.gas - df.price_lag_24
    df["gas_cost_vs_yday_max"] = 2 * df.gas - df.yday_max
    co2_d2 = _daily_known(co2, day, 2)
    df["co2_ret"] = np.log(co2_d2 / _daily_known(co2, day, 3))
    df["co2_ret_week"] = np.log(co2_d2 / _daily_known(co2, day, 9))
    for z in ZONES:
        p = _col(hourly, f"p_{z}", df.index)
        df[f"{z}_lag24"] = _lag(p, 24)
        df[f"{z}_spread24"] = df.price_lag_24 - df[f"{z}_lag24"]
        df[f"_{z}_chg"] = df[f"{z}_lag24"] - _lag(p, 48)
    df["nb_spread_mean"] = df[[f"{z}_spread24" for z in ZONES]].mean(axis=1)
    df["nb_chg_mean"] = df[[f"_{z}_chg" for z in ZONES]].mean(axis=1)
    df["nb_vs_de_chg"] = df.nb_chg_mean - (df.price_lag_24 - _lag(df.price, 48))
    df.drop(columns=[f"_{z}_chg" for z in ZONES], inplace=True)
    for prefix in ("flow", "sched"):
        net = _col(hourly, f"{prefix}_sum", df.index)
        df[f"{prefix}_net_lag48"] = _lag(net, 48)
        df[f"{prefix}_net_d2_mean"] = _lag(net.groupby(np.asarray(day)).transform("mean"), 48)
        for b in BORDERS:
            df[f"{prefix}_{b}_lag48"] = _lag(_col(hourly, f"{prefix}_{b}", df.index), 48)
