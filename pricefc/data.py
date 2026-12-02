"""Hourly history store: one CSV indexed by UTC hour.

Columns: price, wind_on, wind_off, solar, load (see config.SMARD_SERIES).
Residual load is derived in features.py.
"""

import glob

import pandas as pd

from . import config

SEED_COLUMNS = {
    "price": ("Day-ahead", "Germany/Luxembourg"),
    "wind_on": ("generation", "Wind onshore"),
    "wind_off": ("generation", "Wind offshore"),
    "solar": ("generation", "Photovoltaics ["),
    "load": ("consumption", "grid load"),
}


def _read_smard_export(keyword: str) -> pd.DataFrame:
    """Read one SMARD download-center CSV (English format) with a UTC index."""
    path = sorted(glob.glob(str(config.DATA_DIR / f"*{keyword}*.csv")))[0]
    d = pd.read_csv(path, sep=";", na_values="-", thousands=",")
    local = pd.to_datetime(d["Start date"], format="%b %d, %Y %I:%M %p")
    # The autumn DST hour appears twice in local time; "infer" uses the row order.
    idx = local.dt.tz_localize(config.TZ, ambiguous="infer", nonexistent="shift_forward")
    d.index = pd.DatetimeIndex(idx.dt.tz_convert("UTC"), name="time")
    return d[~d.index.duplicated()]


def load_seed() -> pd.DataFrame:
    """Build the history from the SMARD CSV exports that ship with the repo."""
    cache = {}
    out = {}
    for name, (keyword, column_word) in SEED_COLUMNS.items():
        if keyword not in cache:
            cache[keyword] = _read_smard_export(keyword)
        d = cache[keyword]
        out[name] = d[[c for c in d.columns if column_word in c][0]].astype(float)
    return pd.DataFrame(out)[config.COLUMNS].sort_index()


def load_history() -> pd.DataFrame:
    if config.HISTORY_FILE.exists():
        df = pd.read_csv(config.HISTORY_FILE, index_col="time")
        df.index = pd.to_datetime(df.index, utc=True)
        return df[config.COLUMNS].sort_index()
    return load_seed()


ARCHIVE_DIR = config.DATA_DIR / "archive"


def with_archive(live: pd.DataFrame, name: str, daily: bool = False) -> pd.DataFrame:
    """Live data plus the frozen long history in data/archive/<name>.csv.gz (2019 on).

    The live files (history.csv, market.csv, ...) start around Nov 2024 and are rewritten
    every run; the archive is written once (tools/build_archive.py) and never changes, so
    the repository does not grow by megabytes a day. Live values win where both exist.
    Training on all of it with a slower recency decay lowered the 5-year walk-forward
    RMSE (docs/window_research.md).
    """
    path = ARCHIVE_DIR / f"{name}.csv.gz"
    if not path.exists():
        return live
    old = pd.read_csv(path, index_col=0, parse_dates=daily)
    if not daily:
        old.index = pd.to_datetime(old.index, utc=True)
    if live is None or live.empty:
        return old.sort_index()
    return live.combine_first(old).sort_index()


def save_history(df: pd.DataFrame) -> None:
    df = df[config.COLUMNS].sort_index()
    df.index = df.index.tz_convert("UTC")
    df.index.name = "time"
    df.to_csv(config.HISTORY_FILE, float_format="%.2f", date_format="%Y-%m-%dT%H:%M:%SZ")


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Newer values win (SMARD sometimes revises), missing new values keep the old ones."""
    new = new.reindex(columns=config.COLUMNS)
    return new.combine_first(old).sort_index()[config.COLUMNS]
