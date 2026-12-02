"""Neighbours' day-ahead load and wind+solar forecasts from ENTSO-E (inputs added in v6).

Stored as data/entsoe.csv (hourly, UTC): <ZONE>_load_fc and <ZONE>_res_fc (wind + solar)
for the bidding zones around Germany. Needs the ENTSOE_API_KEY secret; without it, or when
ENTSO-E is down, the forecast runs as v5. A walk-forward test is in docs/v6_research.md.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config

ENTSOE_FILE = config.DATA_DIR / "entsoe.csv"
ZONES = ["FR", "NL", "BE", "AT", "PL", "CZ", "CH", "DK_1", "DK_2", "NO_2", "SE_4"]
BACKFILL_DAYS = 400  # first run: enough for the recency-weighted training (half-life 90 days)


def _key():
    return (os.environ.get("ENTSOE_API_KEY") or os.environ.get("ENTSONE_API_KEY") or "").strip()


def _hourly(x) -> pd.Series:
    x = x.to_frame() if isinstance(x, pd.Series) else x
    x.index = pd.DatetimeIndex(x.index).tz_convert("UTC")
    x = x[~x.index.duplicated()]
    return x.resample("h").mean().sum(axis=1, min_count=1)


def _zone(client, z, start, end) -> dict:
    out = {}
    for name, query in [("load_fc", client.query_load_forecast),
                        ("res_fc", client.query_wind_and_solar_forecast)]:
        try:
            out[f"{z}_{name}"] = _hourly(query(z, start=start, end=end))
        except Exception as e:  # noqa: BLE001 - a missing zone just leaves its columns empty
            print(f"ENTSO-E {z} {name}: {type(e).__name__}")
    return out


def fetch(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=_key(), retry_count=3, retry_delay=10)
    start, end = start.tz_convert(config.TZ), end.tz_convert(config.TZ)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda z: _zone(client, z, start, end), ZONES))
    cols = {k: v for p in parts for k, v in p.items()}
    return pd.DataFrame(cols)


def load() -> pd.DataFrame:
    if not ENTSOE_FILE.exists():
        return pd.DataFrame()
    d = pd.read_csv(ENTSOE_FILE, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def update() -> pd.DataFrame:
    """Back-fill once, then re-read the last week and the next two days."""
    old = load()
    if not _key():
        print("ENTSO-E: no ENTSOE_API_KEY, neighbours' forecasts not updated")
        return old
    now = pd.Timestamp.now(tz="UTC").normalize()
    start = old.index.max() - pd.Timedelta(days=7) if len(old) else now - pd.Timedelta(days=BACKFILL_DAYS)
    try:
        fresh = fetch(start, now + pd.Timedelta(days=2))
        merged = fresh.combine_first(old).sort_index() if len(old) else fresh.sort_index()
        merged.index.name = "time"
        merged.to_csv(ENTSOE_FILE, float_format="%.1f", date_format="%Y-%m-%dT%H:%M:%SZ")
        print(f"ENTSO-E: neighbours' forecasts until {merged.dropna(how='all').index.max()}, "
              f"{merged.shape[1]} columns")
        return merged
    except Exception as e:  # noqa: BLE001 - the forecast still runs (as v5)
        print(f"ENTSO-E unavailable: {type(e).__name__}: {e}")
        return old
