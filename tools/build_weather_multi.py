"""Multi-model weather: build the frozen archive and check it with the production model.

Runs in GitHub Actions (.github/workflows/weather-multi.yml) on the weather research run's
artifacts (48987393424: w2_<archive|d1>_<model>.csv per point, w_<archive|d1>.csv) and the
Early backtest's data (46706796276).

    archive          data/archive/weather_multi.csv.gz from w2_archive_*.csv
    year Y           walk-forward over year Y with weather from the day before (d1):
                     early forecast with single-model weather vs multi-model weather,
                     production price model (all history, half-life 365, Huber + L2)
                     -> multi_Y.csv
    report           -> weather_multi.md
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pricefc import config, data, model, weather, weather_multi  # noqa: E402
from pricefc.features import FEATURES, build  # noqa: E402

TEST_START = "2024-03-08"  # previous-day weather of all three models from here
RETRAIN_EVERY = 7


def _read(path):
    d = pd.read_csv(path, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def _multi(source):
    raw = {m: _read(f"w2_{source}_{m}.csv") for m in weather_multi.MODELS
           if Path(f"w2_{source}_{m}.csv").exists()}
    return weather_multi.aggregate({m: d for m, d in raw.items() if len(d)})


def cmd_archive():
    a = _multi("archive")
    # Keep only finished days: the daily job's live file takes over from there.
    a = a[a.index < pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=2)]
    data.ARCHIVE_DIR.mkdir(exist_ok=True)
    path = data.ARCHIVE_DIR / f"{weather_multi.NAME}.csv.gz"
    a.to_csv(path, float_format="%.4g", date_format="%Y-%m-%dT%H:%M:%SZ")
    print(f"{path}: {len(a)} hours, {a.shape[1]} columns, {a.index.min()} – {a.index.max()}, "
          f"{path.stat().st_size / 1e6:.1f} MB")


def cmd_year(year: int):
    from backtest_early import Mapping
    from spike_research import load_inputs
    hist, mk, _ = load_inputs()
    w1 = {s: _read(f"w_{s}.csv") for s in ("archive", "d1")}
    w2 = {s: _multi(s) for s in ("archive", "d1")}
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            fitted = {}
            gen_single = Mapping(w1["archive"], hist, s)
            g1 = gen_single.apply(w1["archive"])
            gen_multi = weather_multi.Mapping(w2["archive"], hist, s)
            g2 = gen_multi.apply(w2["archive"]).combine_first(g1)
            for name, g in (("single", g1), ("multi", g2)):
                alt = hist.copy()
                for c in weather.TARGETS:
                    alt[c] = g[c].reindex(alt.index)
                fitted[name] = (alt, model.train(build(alt, mk), s, half_life_days=365,
                                                 window_days=None, features=FEATURES))
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        hours = pd.date_range(s, e, freq="h", inclusive="left")
        g1 = gen_single.apply(w1["d1"].reindex(hours))
        g2 = gen_multi.apply(w2["d1"].reindex(hours))
        if g1.isna().any().any() or g2.isna().any().any():
            continue
        row = None
        for name, g in (("single", g1), ("multi", g2)):
            alt, fit = fitted[name]
            v = alt[(alt.index >= s - pd.Timedelta(days=400)) & (alt.index < e)].copy()
            for c in weather.TARGETS:
                v.loc[hours, c] = g[c].to_numpy()
            try:
                p = model.predict_day(fit, build(v, mk), day.date())
            except ValueError:
                row = None
                break
            if row is None:
                row = p[["actual", "baseline"]].copy()
            row[name] = p.forecast
            for c in weather.TARGETS:
                row[f"{name}_{c}"] = g[c].to_numpy()
        if row is not None:
            for c in weather.TARGETS:
                row[f"tso_{c}"] = hist[c].reindex(row.index).to_numpy()
            out.append(row)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"multi_{year}.csv", float_format="%.2f")
    print(f"{year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min", flush=True)


def _rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def cmd_report():
    p = pd.concat([_read(f) for f in sorted(Path(".").glob("multi_*.csv"))]).sort_index()
    local = p.index.tz_convert(config.TZ)
    groups = [(f"all ({local.min().date()} – {local.max().date()})", p)]
    groups += [(str(y), g) for y, g in p.groupby(local.year)]
    groups += [("Aug–Dec 2026", p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)])]
    L = ["# Multi-model weather in the early forecast: production model check\n",
         f"Walk-forward from {TEST_START}, retrained every {RETRAIN_EVERY} days; weather for D from the "
         "model run the day before (what a late-morning forecast on D-1 sees). Production price model "
         "(all history, half-life 365, Huber + L2, v5 + scarcity inputs). RMSE in EUR/MWh, % = RMSE / "
         "median price.\n",
         "| period | hours | baseline | single model | multi-model | change |", "|---|---|---|---|---|---|"]
    for label, g in groups:
        med = g.actual.median()
        r = {k: _rmse(g[k] - g.actual) for k in ("baseline", "single", "multi")}
        L.append(f"| {label} | {len(g)} | {r['baseline']:.2f} ({100 * r['baseline'] / med:.1f}%) | "
                 f"{r['single']:.2f} ({100 * r['single'] / med:.1f}%) | "
                 f"{r['multi']:.2f} ({100 * r['multi'] / med:.1f}%) | {100 * (r['multi'] / r['single'] - 1):+.1f}% |")
    L += ["", "Wind/solar from weather vs the TSO forecast (MAE, MW):", "",
          "| target | single model | multi-model |", "|---|---|---|"]
    for c in weather.TARGETS:
        L.append(f"| {c} | {(p[f'single_{c}'] - p[f'tso_{c}']).abs().mean():.0f} | "
                 f"{(p[f'multi_{c}'] - p[f'tso_{c}']).abs().mean():.0f} |")
    Path("weather_multi.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "archive":
        cmd_archive()
    elif cmd == "year":
        cmd_year(int(sys.argv[2]))
    else:
        cmd_report()
