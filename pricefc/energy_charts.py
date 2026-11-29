"""Day-ahead prices from Energy-Charts (Fraunhofer ISE).

Energy-Charts shows the auction result minutes after it is published (~13:00 Berlin),
while SMARD often adds it hours later. The prices are the same (checked in
tools/compare_sources.py), so we use Energy-Charts only to fill hours SMARD has not
published yet; SMARD's values replace them on a later run.
"""

import pandas as pd
import requests

URL = "https://api.energy-charts.info/price"


def fetch_price(start: pd.Timestamp, end: pd.Timestamp, bzn: str = "DE-LU") -> pd.Series:
    r = requests.get(URL, timeout=60, params={
        "bzn": bzn, "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d")})
    r.raise_for_status()
    j = r.json()
    s = pd.Series(j.get("price") or [], index=pd.to_datetime(j.get("unix_seconds") or [], unit="s", utc=True),
                  dtype=float).dropna()
    s = s[~s.index.duplicated()]
    return s.groupby(s.index.floor("h")).mean()


def fill_missing_prices(history: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, prices: pd.Series) -> pd.DataFrame:
    """Fill the price column between start and end (UTC, end exclusive) where it is empty."""
    idx = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    out = history.reindex(history.index.union(idx))
    gap = out.price.isna() & out.index.isin(idx) & out.index.isin(prices.index)
    out.loc[gap, "price"] = prices.reindex(out.index[gap]).to_numpy()
    return out
