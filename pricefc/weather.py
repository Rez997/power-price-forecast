"""Open-Meteo weather forecasts as a pre-auction stand-in for TSO wind/solar forecasts.

SMARD (and Energy-Charts, which carries the same TSO data) publishes the day-ahead
wind/solar forecasts for day D only after the 12:00 auction on D-1. Open-Meteo has
weather forecasts for D and D+1 at any time, so we map weather -> generation with a
model fitted on the past (weather vs. SMARD's TSO forecast) and feed that into v3.

Training history comes from Open-Meteo's archive of past forecasts
(historical-forecast-api), so the mapping is learned on forecasts, not on observations.
"""

import time

import pandas as pd
import requests
from lightgbm import LGBMRegressor

from . import config

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Rough spread over where German capacity is.
WIND_SITES = [(53.5, 8.0), (54.3, 9.5), (53.0, 11.5), (52.3, 12.8), (51.5, 10.5),
              (52.5, 7.5), (50.5, 8.0), (48.8, 10.5), (53.8, 13.5), (51.8, 14.2)]
OFFSHORE_SITES = [(54.5, 6.5), (54.9, 13.8), (54.2, 7.2)]
SOLAR_SITES = [(48.5, 10.0), (49.5, 9.0), (51.0, 7.0), (52.0, 10.0), (51.5, 13.0),
               (48.2, 12.0), (50.0, 11.5), (53.0, 9.0)]
GROUPS = [("on_", WIND_SITES, ["wind_speed_100m"]),
          ("off_", OFFSHORE_SITES, ["wind_speed_100m"]),
          ("sol_", SOLAR_SITES, ["shortwave_radiation", "cloud_cover"])]


def _retry_wait(err: requests.RequestException, attempt: int) -> float:
    """Seconds to wait before the next try. Open-Meteo answers 429 when the shared
    GitHub runner IPs hit its per-minute limit; a few seconds is not enough then."""
    resp = getattr(err, "response", None)
    if resp is not None and resp.status_code == 429:
        try:
            return min(float(resp.headers.get("Retry-After", "")), 120.0)
        except ValueError:
            return 30.0 * (attempt + 1)
    return 5.0 * (attempt + 1)


def _get(url, params, retries=4, sleep=time.sleep):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120,
                             headers={"User-Agent": "power-price-forecast"})
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if i == retries - 1:
                raise
            sleep(_retry_wait(e, i))


def _fetch(url, sites, variables, extra) -> pd.DataFrame:
    j = _get(url, {"latitude": ",".join(str(a) for a, _ in sites),
                   "longitude": ",".join(str(b) for _, b in sites),
                   "hourly": ",".join(variables), "timezone": "UTC", **extra})
    j = j if isinstance(j, list) else [j]
    cols = {}
    for k, loc in enumerate(j):
        t = pd.to_datetime(loc["hourly"]["time"], utc=True)
        for v in variables:
            cols[f"{v}_{k}"] = pd.Series(loc["hourly"][v], index=t, dtype=float)
    return pd.DataFrame(cols)


def _fetch_all(url, extra) -> pd.DataFrame:
    parts = [_fetch(url, sites, vars_, extra).add_prefix(prefix) for prefix, sites, vars_ in GROUPS]
    df = pd.concat(parts, axis=1)
    df.index.name = "time"
    return df


def fetch_archive(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames, cur = [], start
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=180), end)
        frames.append(_fetch_all(ARCHIVE_URL, {"start_date": cur.strftime("%Y-%m-%d"),
                                               "end_date": nxt.strftime("%Y-%m-%d")}))
        cur = nxt + pd.Timedelta(days=1)
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_recent() -> pd.DataFrame:
    """Last few days plus the next three days from the live forecast API."""
    return _fetch_all(FORECAST_URL, {"past_days": 3, "forecast_days": 3})


def load() -> pd.DataFrame:
    if not config.WEATHER_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(config.WEATHER_FILE, index_col="time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def save(df: pd.DataFrame) -> None:
    df = df.sort_index()
    df.index.name = "time"
    df.to_csv(config.WEATHER_FILE, float_format="%.1f", date_format="%Y-%m-%dT%H:%M:%SZ")


def update(history_start: pd.Timestamp) -> pd.DataFrame:
    """Keep data/weather.csv current. The first run back-fills from the archive (~3-4 min)."""
    old = load()
    if old.empty:
        old = fetch_archive(history_start, pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2))
    # Live forecasts overwrite the archive for recent and future hours, so tomorrow's
    # value is the forecast as it stood when this ran.
    merged = fetch_recent().combine_first(old)
    save(merged)
    return merged


# Open-Meteo answers 429 when the shared GitHub runner IPs hit its limits, and the models
# behind it update every 1-6 hours, so a run fetches only if the last fetch is older than
# this. With runs every 15 minutes before the auction that keeps ~3 fetches an hour.
FETCH_EVERY_MINUTES = 20
FETCH_LOG = config.DATA_DIR / "weather_fetched.json"


def fetch_due(name: str, now=None) -> bool:
    """True if `name` was not fetched in the last FETCH_EVERY_MINUTES."""
    import json
    now = now or pd.Timestamp.now(tz="UTC")
    try:
        last = pd.Timestamp(json.loads(FETCH_LOG.read_text())[name])
    except (OSError, ValueError, KeyError):
        return True
    return now - last >= pd.Timedelta(minutes=FETCH_EVERY_MINUTES)


def mark_fetched(name: str, now=None) -> None:
    import json
    try:
        log = json.loads(FETCH_LOG.read_text())
    except (OSError, ValueError):
        log = {}
    log[name] = (now or pd.Timestamp.now(tz="UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    FETCH_LOG.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")


TARGETS = ["wind_on", "wind_off", "solar"]


def _design(weather: pd.DataFrame) -> pd.DataFrame:
    X = weather.copy()
    local = X.index.tz_convert(config.TZ)
    X["hour"] = local.hour
    X["doy"] = local.day_of_year
    return X


def _columns(X, target):
    if target == "wind_on":
        return [c for c in X if c.startswith("on_")]
    if target == "wind_off":
        return [c for c in X if c.startswith("off_")]
    return [c for c in X if c.startswith("sol_")] + ["hour", "doy"]


def to_generation(weather: pd.DataFrame, history: pd.DataFrame, fit_until: pd.Timestamp) -> pd.DataFrame:
    """Predict wind_on / wind_off / solar [MWh per hour] from weather.

    The mapping is fitted only on hours before `fit_until` against SMARD's TSO forecasts.
    """
    X = _design(weather)
    out = pd.DataFrame(index=X.index)
    for target in TARGETS:
        cols = _columns(X, target)
        y = history[target].reindex(X.index)
        ok = X[cols].notna().all(axis=1)
        mask = ok & y.notna() & (X.index < fit_until)
        m = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
        m.fit(X.loc[mask, cols], y[mask])
        out.loc[ok, target] = m.predict(X.loc[ok, cols])
    out["solar"] = out["solar"].clip(lower=0)
    return out


def early_inputs(history: pd.DataFrame, weather: pd.DataFrame, day,
                 multi: pd.DataFrame | None = None) -> tuple[pd.DataFrame, bool]:
    """History where wind/solar come from weather, for a pre-auction forecast of `day`.

    With `multi` (weather_multi inputs that cover `day`), wind/solar come from the
    multi-model mapping; hours it does not cover fall back to the single-model mapping.
    Returns the frame and whether the load for `day` had to be filled with an earlier
    day's values (pricefc/load_fallback.py) because SMARD's load forecast was not
    published yet.
    """
    from .model import day_bounds
    start, end = day_bounds(day)
    gen = to_generation(weather, history, fit_until=start)
    if multi is not None:
        from . import weather_multi
        gen = weather_multi.to_generation(multi, history, fit_until=start).combine_first(gen)
    h = history.reindex(history.index.union(gen.index))
    for c in TARGETS:
        h[c] = gen[c].reindex(h.index)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    h = h.reindex(h.index.union(hours))
    # Nothing from day D may be used except its forecasts: drop any price already known.
    h.loc[hours, "price"] = float("nan")
    load_missing = h.loc[hours, "load"].isna().any()
    if load_missing:
        from .load_fallback import similar_day_load
        h.loc[hours, "load"] = similar_day_load(history.load, day, hours).to_numpy()
    return h[h.index < end][config.COLUMNS], bool(load_missing)
