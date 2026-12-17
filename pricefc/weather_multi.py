"""Multi-model weather inputs for the early forecast (ICON, ECMWF IFS and GFS).

Replaces the single-model, unweighted weather of weather.py where it is available. Three
weather models at 24 land and 4 offshore points weighted by installed capacity; wind speed
is turned into a power-curve share; per-zone and national averages, the models' mean and
their spread. Walk-forward test (docs/weather_research.md, run 48987393424): early price
RMSE -4.3 % with weather from the day before (2024-26), -6 % Aug-Dec 2026, lower in every
year; solar mapping error about halved.

Stored aggregated (not per point): data/weather_multi.csv (live, rewritten every run) on
top of data/archive/weather_multi.csv.gz (frozen history from Open-Meteo's
historical-forecast archive, tools/build_weather_multi.py).
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from . import config, data, weather

NAME = "weather_multi"
FILE = config.DATA_DIR / f"{NAME}.csv"
MODELS = ["icon_seamless", "ecmwf_ifs025", "gfs_seamless"]
ZONES = ["50Hertz", "Amprion", "TenneT", "TransnetBW"]
TARGETS = weather.TARGETS

# (lat, lon, zone, onshore wind GW, solar GW): rough installed capacity per area (MaStR, 2025)
LAND = [
    (53.6, 7.6, "TenneT", 4.5, 1.0), (52.8, 8.5, "TenneT", 4.0, 2.0),
    (52.4, 10.2, "TenneT", 3.0, 2.0), (53.3, 9.8, "TenneT", 2.0, 1.2),
    (54.5, 9.2, "TenneT", 5.0, 0.8), (54.0, 10.3, "TenneT", 2.5, 1.2),
    (51.0, 9.5, "TenneT", 1.5, 1.5), (49.8, 10.5, "TenneT", 1.5, 6.0),
    (48.5, 12.3, "TenneT", 0.4, 8.0), (48.1, 11.5, "TenneT", 0.2, 5.0),
    (53.8, 12.5, "50Hertz", 3.0, 2.0), (53.0, 13.0, "50Hertz", 4.0, 2.0),
    (52.0, 13.5, "50Hertz", 4.0, 4.0), (52.0, 11.5, "50Hertz", 5.0, 3.5),
    (51.0, 11.0, "50Hertz", 2.0, 2.5), (51.1, 13.2, "50Hertz", 1.4, 3.5),
    (51.9, 7.6, "Amprion", 3.0, 3.0), (51.4, 8.5, "Amprion", 3.0, 2.5),
    (51.0, 6.6, "Amprion", 1.5, 3.0), (49.8, 7.5, "Amprion", 4.0, 3.0),
    (49.4, 6.9, "Amprion", 0.5, 0.8), (48.4, 10.6, "Amprion", 0.3, 3.0),
    (48.8, 9.3, "TransnetBW", 1.0, 5.0), (48.0, 8.5, "TransnetBW", 0.8, 4.0),
]
# (lat, lon, zone, offshore GW)
OFFSHORE = [(54.0, 6.6, "TenneT", 4.5), (54.4, 6.2, "TenneT", 2.0),
            (55.0, 7.3, "TenneT", 1.5), (54.6, 13.7, "50Hertz", 1.2)]
LAND_VARS = ["wind_speed_100m", "shortwave_radiation", "cloud_cover"]
KIND = {"wind_on": ["wind"], "wind_off": ["off"], "solar": ["rad", "cloud"]}


# ---------------------------------------------------------------- fetch

def _points(url, sites, variables, extra) -> pd.DataFrame:
    j = weather._get(url, {"latitude": ",".join(str(s[0]) for s in sites),
                           "longitude": ",".join(str(s[1]) for s in sites),
                           "hourly": ",".join(variables), "timezone": "UTC", **extra})
    j = j if isinstance(j, list) else [j]
    cols = {}
    for k, loc in enumerate(j):
        t = pd.to_datetime(loc["hourly"]["time"], utc=True)
        for v in variables:
            cols[f"{v}_{k}"] = pd.Series(loc["hourly"].get(v), index=t, dtype=float)
    return pd.DataFrame(cols)


def fetch_raw(url, extra) -> dict:
    """Per-point weather of every model: {model: frame with L_* and O_* columns}."""
    raw = {}
    for m in MODELS:
        try:
            land = _points(url, LAND, LAND_VARS, {"models": m, **extra}).add_prefix("L_")
            off = _points(url, OFFSHORE, ["wind_speed_100m"], {"models": m, **extra}).add_prefix("O_")
        except Exception as e:  # noqa: BLE001 - one model missing must not stop the others
            print(f"weather model {m} failed: {type(e).__name__}: {e}")
            continue
        raw[m] = pd.concat([land, off], axis=1)
    return raw


# ---------------------------------------------------------------- aggregate

def _power(ws_kmh: pd.DataFrame) -> pd.DataFrame:
    """Share of rated power from 100 m wind speed: cubic from 3 to 12 m/s, cut-out at 25."""
    v = ws_kmh / 3.6
    p = ((v ** 3 - 27) / (12 ** 3 - 27)).clip(0, 1)
    return p.where(v < 25, 0).where(v.notna())


def _wavg(df, cols, weights):
    w = pd.Series(weights, index=cols, dtype=float)
    x = df[cols]
    ok = x.notna()
    return (x.fillna(0) * w).sum(axis=1) / (ok * w).sum(axis=1).replace(0, np.nan)


def aggregate(raw: dict) -> pd.DataFrame:
    """Per-point weather of each model -> capacity-weighted inputs '<model>|<kind>|<zone>',
    plus the models' mean ('ens|…') and spread ('spr|…')."""
    out = {}
    n, n_off = range(len(LAND)), range(len(OFFSHORE))
    for m, df in raw.items():
        if df.empty:
            continue
        on = _power(df[[f"L_wind_speed_100m_{k}" for k in n]].set_axis(list(n), axis=1))
        off = _power(df[[f"O_wind_speed_100m_{k}" for k in n_off]].set_axis(list(n_off), axis=1))
        rad = df[[f"L_shortwave_radiation_{k}" for k in n]].set_axis(list(n), axis=1)
        cloud = df[[f"L_cloud_cover_{k}" for k in n]].set_axis(list(n), axis=1)
        for z in ZONES + ["DE"]:
            idx = [k for k, s in enumerate(LAND) if z in ("DE", s[2])]
            out[f"{m}|wind|{z}"] = _wavg(on, idx, [LAND[k][3] for k in idx])
            out[f"{m}|rad|{z}"] = _wavg(rad, idx, [LAND[k][4] for k in idx])
            out[f"{m}|cloud|{z}"] = _wavg(cloud, idx, [LAND[k][4] for k in idx])
            oidx = [k for k, s in enumerate(OFFSHORE) if z in ("DE", s[2])]
            if oidx:
                out[f"{m}|off|{z}"] = _wavg(off, oidx, [OFFSHORE[k][3] for k in oidx])
    a = pd.DataFrame(out)
    for kind in ["wind", "rad", "cloud", "off"]:
        for z in ZONES + ["DE"]:
            cols = [f"{m}|{kind}|{z}" for m in MODELS if f"{m}|{kind}|{z}" in a]
            if not cols:
                continue
            a[f"ens|{kind}|{z}"] = a[cols].mean(axis=1)
            if kind != "cloud":
                a[f"spr|{kind}|{z}"] = a[cols].std(axis=1).where(a[cols].notna().sum(axis=1) >= 2)
    a.index.name = "time"
    return a.sort_index()


# ---------------------------------------------------------------- storage

def load() -> pd.DataFrame:
    """Archive + live, live wins."""
    live = pd.DataFrame()
    if FILE.exists():
        live = pd.read_csv(FILE, index_col="time")
        live.index = pd.to_datetime(live.index, utc=True)
    return data.with_archive(live, NAME)


def save(df: pd.DataFrame) -> None:
    df = df.sort_index()
    df.index.name = "time"
    df.to_csv(FILE, float_format="%.4g", date_format="%Y-%m-%dT%H:%M:%SZ")


def update() -> pd.DataFrame:
    """Keep data/weather_multi.csv current: live forecasts for the last 3 and next 3 days;
    a gap after the archive (or a long outage) is filled from the historical archive."""
    old = pd.DataFrame()
    if FILE.exists():
        old = pd.read_csv(FILE, index_col="time")
        old.index = pd.to_datetime(old.index, utc=True)
    known = load()
    now = pd.Timestamp.now(tz="UTC").floor("h")
    have = known.index[known.index <= now].max() if len(known) else None
    gap = pd.DataFrame()
    if have is None or now - have > pd.Timedelta(days=3):
        start = (have if have is not None else now - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        end = (now - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        if start <= end:
            gap = aggregate(fetch_raw(weather.ARCHIVE_URL, {"start_date": start, "end_date": end}))
    live = aggregate(fetch_raw(weather.FORECAST_URL, {"past_days": 3, "forecast_days": 3}))
    # Live forecasts win, so tomorrow's value is the forecast as it stood when this ran.
    merged = live
    for part in (old, gap):
        if not part.empty:
            merged = part if merged.empty else merged.combine_first(part)
    if merged.empty:
        return known
    save(merged)
    return data.with_archive(merged, NAME)


# ---------------------------------------------------------------- weather -> generation

def _design(a: pd.DataFrame) -> pd.DataFrame:
    X = a.copy()
    local = X.index.tz_convert(config.TZ)
    X["hour"] = local.hour
    X["doy"] = local.day_of_year
    return X


def _cols(X, target):
    cols = [c for c in X if "|" in c and c.split("|")[1] in KIND[target]]
    return cols + (["hour", "doy"] if target == "solar" else ["doy"])


class Mapping:
    """Multi-model inputs -> wind_on / wind_off / solar [MWh per hour], fitted on hours
    before `until` against SMARD's TSO forecasts."""

    def __init__(self, a: pd.DataFrame, history: pd.DataFrame, until: pd.Timestamp):
        X = _design(a)
        self.models = {}
        for target in TARGETS:
            cols = _cols(X, target)
            key = f"ens|{KIND[target][0]}|DE"
            y = history[target].reindex(X.index)
            mask = y.notna() & X[key].notna() & (X.index < until)
            m = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
            m.fit(X.loc[mask, cols], y[mask])
            self.models[target] = (m, cols, key)

    def apply(self, a: pd.DataFrame) -> pd.DataFrame:
        """NaN where the models' mean is missing."""
        X = _design(a)
        out = pd.DataFrame(index=X.index)
        for target, (m, cols, key) in self.models.items():
            out[target] = np.nan
            ok = X[key].notna() if key in X else pd.Series(False, index=X.index)
            if ok.any():
                out.loc[ok, target] = np.clip(m.predict(X.loc[ok].reindex(columns=cols)), 0, None)
        return out


def to_generation(a: pd.DataFrame, history: pd.DataFrame, fit_until: pd.Timestamp) -> pd.DataFrame:
    return Mapping(a, history, fit_until).apply(a)


def covers(a: pd.DataFrame, day) -> bool:
    """All three kinds of the models' mean are there for every hour of `day`."""
    from .model import day_bounds
    start, end = day_bounds(day)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    keys = [f"ens|{KIND[t][0]}|DE" for t in TARGETS]
    if a.empty or any(k not in a for k in keys):
        return False
    return bool(a.reindex(hours)[keys].notna().all().all())
