"""Neighbouring markets, cross-border flows, gas and carbon (inputs added in v5).

Stored next to history.csv:
    data/market.csv      hourly (UTC): day-ahead prices of the neighbouring bidding zones
                         (p_FR, p_NL, ...), German cross-border physical flows (flow_*)
                         and scheduled exchanges (sched_*), all from Energy-Charts
    data/fuel_daily.csv  daily closes: TTF gas front month (gas, EUR/MWh, Yahoo TTF=F) and
                         EU carbon (co2, WisdomTree Carbon ETC, Yahoo CO2.L)

Only data known before the 12:00 auction on D-1 is used for day D (see features.py):
neighbour prices of D-1, flows of D-2, gas/carbon settlement of D-2. A 10-year
walk-forward test of these inputs is in docs/rmse_research.md.
Every fetch is best effort: when a source is down the forecast runs with the inputs it has.
"""

import time

import numpy as np
import pandas as pd
import requests

from . import config

MARKET_FILE = config.DATA_DIR / "market.csv"
FUEL_FILE = config.DATA_DIR / "fuel_daily.csv"
ZONES = ["FR", "NL", "AT", "PL", "CH", "DK1", "DK2", "SE4", "NO2", "BE", "CZ"]
BORDERS = ["austria", "belgium", "czech_republic", "denmark", "france", "luxembourg",
           "netherlands", "norway", "poland", "sweden", "switzerland"]
# The same prices at SMARD (chart_data filter ids, region DE), used when Energy-Charts is
# down: it was from 2026-12-29 to at least 2027-01-01. Equal to the cent on 20-29 Dec 2026.
SMARD_IDS = {"FR": 254, "NL": 256, "AT": 4170, "PL": 257, "CH": 259, "DK1": 252, "DK2": 253,
             "SE4": 258, "NO2": 4997, "BE": 4996, "CZ": 261}
YAHOO = {"gas": "TTF=F", "co2": "CO2.L"}
EC_URL = "https://api.energy-charts.info"
HEADERS = {"User-Agent": "power-price-forecast"}


def _ec(path: str, params: dict):
    for attempt in range(6):
        try:
            r = requests.get(f"{EC_URL}/{path}", params=params, headers=HEADERS, timeout=120)
        except requests.RequestException as e:  # timeouts happen on long back-fills
            print(f"Energy-Charts {path}: {type(e).__name__}, retrying")
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 429:  # Energy-Charts rate-limits bursts
            time.sleep(int(r.headers.get("Retry-After", 0) or 0) or 15 * (attempt + 1))
            continue
        time.sleep(3)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Energy-Charts {path} kept failing")


def _chunks(start: pd.Timestamp, end: pd.Timestamp, days: int):
    cur = start
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=days), end)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt


def _hourly(s: pd.Series) -> pd.Series:
    s = s.dropna()
    s = s[~s.index.duplicated()]
    return s.groupby(s.index.floor("h")).mean()


def fetch_hourly(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    cols = {}
    for z in ZONES:
        parts = []
        for a, b in _chunks(start, end, 180):
            j = _ec("price", {"bzn": z, "start": a, "end": b})
            if j and j.get("price"):
                parts.append(pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True),
                                       dtype=float))
        if parts:
            cols[f"p_{z}"] = _hourly(pd.concat(parts))
    for path, prefix in [("cbpf", "flow"), ("cbet", "sched")]:
        parts = []
        for a, b in _chunks(start, end, 60):
            j = _ec(path, {"country": "de", "start": a, "end": b})
            if not j:
                continue
            idx = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
            parts.append(pd.DataFrame({
                f"{prefix}_{c['name'].lower().replace(' ', '_')}": pd.Series(c["data"], index=idx, dtype=float)
                for c in j.get("countries", []) if c.get("data")}))
        if parts:
            d = pd.concat(parts)
            d = d[~d.index.duplicated()]
            for c in d:
                cols[c] = d[c].groupby(d.index.floor("h")).mean()
    return pd.DataFrame(cols)


def fetch_smard_prices(since: pd.Timestamp) -> pd.DataFrame:
    """Neighbours' day-ahead prices from SMARD; a zone that fails is left out."""
    from . import smard
    session, cols = requests.Session(), {}
    since_ms = int(since.timestamp() * 1000)
    for z, fid in SMARD_IDS.items():
        try:
            s = smard._fetch_resolution(fid, "DE", "hour", since_ms, session)
        except (requests.RequestException, ValueError) as e:
            print(f"SMARD price {z} unavailable: {type(e).__name__}")
            continue
        if len(s):
            cols[f"p_{z}"] = s
    return pd.DataFrame(cols)


def _fill_prices(hourly: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Fill missing neighbour prices of the last 10 days from SMARD (only the gaps)."""
    cols = [f"p_{z}" for z in ZONES]
    today = now.tz_convert(config.TZ).normalize()
    # Needed for tomorrow's forecast: every price until the end of today.
    need = pd.date_range((today - pd.Timedelta(days=10)).tz_convert("UTC"),
                         (today + pd.Timedelta(days=1)).tz_convert("UTC"), freq="h", inclusive="left")
    gaps = int(hourly.reindex(index=need, columns=cols).isna().sum().sum())
    if not gaps:
        return hourly
    fresh = fetch_smard_prices(need[0])
    if fresh.empty:
        return hourly
    out = hourly.combine_first(fresh).sort_index()
    left = int(out.reindex(index=need, columns=cols).isna().sum().sum())
    print(f"SMARD backup: filled {gaps - left} of {gaps} missing neighbour prices")
    return out.reindex(columns=[*hourly.columns, *out.columns.difference(hourly.columns)])


def _since(hourly: pd.DataFrame) -> pd.Timestamp:
    """Re-read Energy-Charts from a week before its last data. Flows come only from there, so
    they show where an outage began even when the prices were filled from SMARD."""
    flows = hourly[[c for c in hourly if c.startswith("flow_")]].dropna(how="all")
    last = flows.index.max() if len(flows) else hourly.index.max()
    return last - pd.Timedelta(days=7)


def fetch_daily(start: pd.Timestamp) -> pd.DataFrame:
    out = {}
    for name, sym in YAHOO.items():
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=60,
                         params={"period1": int(start.timestamp()), "period2": int(time.time()) + 86400,
                                 "interval": "1d"})
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        dates = pd.to_datetime(np.array(res["timestamp"]) + res["meta"].get("gmtoffset", 0), unit="s").normalize()
        s = pd.Series(res["indicators"]["quote"][0]["close"], index=dates, dtype=float).dropna()
        out[name] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(out)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly, daily = pd.DataFrame(), pd.DataFrame()
    if MARKET_FILE.exists():
        hourly = pd.read_csv(MARKET_FILE, index_col=0)
        hourly.index = pd.to_datetime(hourly.index, utc=True)
    if FUEL_FILE.exists():
        daily = pd.read_csv(FUEL_FILE, index_col=0, parse_dates=True)
    return hourly, daily


def update(history_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Back-fill from the start of the price history once, then re-read the last week."""
    hourly, daily = load()
    now = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2)
    since = _since(hourly) if len(hourly) else history_start - pd.Timedelta(days=3)
    try:
        fresh = fetch_hourly(since, now)
        hourly = fresh.combine_first(hourly).sort_index() if len(hourly) else fresh.sort_index()
        print(f"market data: {len(hourly)} hours until {hourly.index.max()}, {hourly.shape[1]} columns")
    except Exception as e:  # noqa: BLE001 - forecast still runs with what is stored
        print(f"Energy-Charts market data unavailable: {type(e).__name__}: {e}")
    try:
        if len(hourly):
            hourly = _fill_prices(hourly, pd.Timestamp.now(tz="UTC"))
    except Exception as e:  # noqa: BLE001
        print(f"SMARD neighbour prices unavailable: {type(e).__name__}: {e}")
    if len(hourly):
        hourly.index.name = "time"
        hourly.to_csv(MARKET_FILE, float_format="%.2f", date_format="%Y-%m-%dT%H:%M:%SZ")
    try:
        start = daily.index.max() - pd.Timedelta(days=14) if len(daily) else history_start - pd.Timedelta(days=20)
        fresh = fetch_daily(start.tz_localize(None) if start.tzinfo else start)
        daily = fresh.combine_first(daily).sort_index() if len(daily) else fresh
        daily.index.name = "date"
        daily.to_csv(FUEL_FILE, float_format="%.3f", date_format="%Y-%m-%d")
        print(f"gas/carbon: until {daily.index.max().date()}, gas {daily.gas.dropna().iloc[-1]:.2f} EUR/MWh")
    except Exception as e:  # noqa: BLE001
        print(f"gas/carbon prices unavailable: {type(e).__name__}: {e}")
    return hourly, daily
