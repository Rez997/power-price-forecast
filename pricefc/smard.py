"""Minimal client for the public SMARD.de chart_data API (no key needed).

    /app/chart_data/{filter}/{region}/index_{res}.json
        -> {"timestamps": [ms, ...]}  one per weekly block (Monday 00:00 local time)
    /app/chart_data/{filter}/{region}/{filter}_{region}_{res}_{ms}.json
        -> {"series": [[ms, value | null], ...]}

Timestamps are UTC epoch milliseconds of the interval start. Energy series are MWh per
interval. Since the day-ahead market moved to 15-minute products (Oct 2025) some series
may only be complete in quarter-hour resolution, so hours that are missing in the hourly
series are filled from quarter hours (all four quarters required).
"""

import time

import pandas as pd
import requests

from . import config

BASE_URL = "https://www.smard.de/app/chart_data"
# Quarter-hour data only matters since the 15-minute day-ahead products (Oct 2025);
# skipping older quarter-hour blocks keeps long back-fills fast.
QUARTERHOUR_FROM = pd.Timestamp("2025-09-01", tz="UTC")
HEADERS = {"User-Agent": "power-price-forecast"}


def _get_json(url: str, session: requests.Session, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None


def _fetch_resolution(filter_id, region, res, since_ms, session) -> pd.Series:
    index = _get_json(f"{BASE_URL}/{filter_id}/{region}/index_{res}.json", session)
    stamps = sorted((index or {}).get("timestamps", []))
    if not stamps:
        return pd.Series(dtype=float)
    # Blocks are a week long; keep the block that contains `since` and all later ones.
    first = max([s for s in stamps if s <= since_ms], default=stamps[0])
    points = []
    for stamp in [s for s in stamps if s >= first]:
        url = f"{BASE_URL}/{filter_id}/{region}/{filter_id}_{region}_{res}_{stamp}.json"
        block = _get_json(url, session) or {}
        points += [(p[0], p[1]) for p in block.get("series", []) if p[1] is not None]
    if not points:
        return pd.Series(dtype=float)
    s = pd.Series(dict(points), dtype=float)
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    return s[s.index >= pd.Timestamp(since_ms, unit="ms", tz="UTC")].sort_index()


def quarters_to_hours(q: pd.Series, how: str) -> pd.Series:
    """Aggregate quarter hours to hours, keeping only hours with all four quarters."""
    if q.empty:
        return q
    g = q.groupby(q.index.floor("h"))
    agg = g.mean() if how == "mean" else g.sum()
    return agg[g.count() == 4]


def fetch_series(name: str, since: pd.Timestamp, session=None) -> pd.Series:
    filter_id, region, how = config.SMARD_SERIES[name]
    session = session or requests.Session()
    since_ms = int(since.tz_convert("UTC").timestamp() * 1000)
    hourly = _fetch_resolution(filter_id, region, "hour", since_ms, session)
    q_since = max(since.tz_convert("UTC"), QUARTERHOUR_FROM)
    quarter = _fetch_resolution(filter_id, region, "quarterhour",
                                int(q_since.timestamp() * 1000), session)
    from_quarters = quarters_to_hours(quarter, how)
    return hourly.combine_first(from_quarters).rename(name)


def fetch_all(since: pd.Timestamp, session=None) -> pd.DataFrame:
    session = session or requests.Session()
    frames = [fetch_series(name, since, session) for name in config.COLUMNS]
    df = pd.concat(frames, axis=1)
    df.index.name = "time"
    return df
