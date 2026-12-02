"""Write the frozen long history to data/archive/*.csv.gz (run once, in Actions).

Source: CSVs fetched by earlier research runs (Early backtest data-*, ENTSO-E research
entsoe artifact). Rows before ARCHIVE_END only; the live files in data/ carry everything
after that and win where both exist (pricefc.data.with_archive).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "archive"
ARCHIVE_END = pd.Timestamp("2025-12-01", tz="UTC")


def _read(path, daily=False):
    d = pd.read_csv(path, index_col=0, parse_dates=daily)
    if not daily:
        d.index = pd.to_datetime(d.index, utc=True)
    return d


def _write(d, name, fmt="%.2f", daily=False):
    end = ARCHIVE_END.tz_localize(None) if daily else ARCHIVE_END
    d = d[d.index < end].sort_index()
    d.index.name = "date" if daily else "time"
    d.to_csv(OUT / f"{name}.csv.gz", float_format=fmt,
             date_format="%Y-%m-%d" if daily else "%Y-%m-%dT%H:%M:%SZ")
    print(f"{name}: {len(d)} rows {d.index.min()} – {d.index.max()}, {d.shape[1]} columns, "
          f"{(OUT / f'{name}.csv.gz').stat().st_size / 1e6:.1f} MB")


def main(src):
    src = Path(src)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from pricefc import config
    _write(_read(src / "history_long.csv")[config.COLUMNS], "history")
    _write(pd.concat([_read(src / f) for f in ["market_prices.csv", "market_flows.csv"]], axis=1), "market")
    _write(_read(src / "fuel_long.csv", daily=True), "fuel", "%.3f", daily=True)
    e = _read(src / "entsoe_hourly.csv")
    _write(e[[c for c in e if c.endswith("_load_fc") or c.endswith("_res_fc")]], "entsoe", "%.1f")
    _write(_read(src / "w_archive.csv"), "weather", "%.1f")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
