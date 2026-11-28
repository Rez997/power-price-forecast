"""10-year walk-forward backtest (runs in GitHub Actions, needs SMARD/Energy-Charts/Open-Meteo).

1. Fetch hourly history from 2015: SMARD day-ahead forecasts (wind, solar, load) and prices.
   Prices before the bidding-zone split (1 Oct 2018) are DE-AT-LU, from Energy-Charts.
2. Walk forward week by week from 2016: retrain v3 and the negative-price models on the
   last 3 years before each week (with the usual recency weighting), predict each day.
3. Early (Open-Meteo) version from 2023, since archived weather forecasts start ~2022.
4. Write a per-year Markdown report to backtest_10y.md.
"""

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import config, data, model, negative, smard, weather  # noqa: E402
from pricefc.features import build  # noqa: E402

START = pd.Timestamp("2015-01-01", tz=config.TZ)
SPLIT = pd.Timestamp("2018-10-01", tz=config.TZ)  # DE-AT-LU -> DE-LU
TEST_START = "2016-01-01"
EARLY_START = "2023-01-01"
WINDOW_DAYS = 3 * 365
RETRAIN_EVERY = 7
OUT = []


def say(line=""):
    print(line, flush=True)
    OUT.append(line)


def energy_charts_price(bzn, start, end):
    frames, cur = [], start
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=180), end)
        for attempt in range(8):  # the API rate-limits bursts (HTTP 429)
            r = requests.get("https://api.energy-charts.info/price", timeout=120, params={
                "bzn": bzn, "start": cur.strftime("%Y-%m-%d"), "end": nxt.strftime("%Y-%m-%d")})
            if r.status_code != 429:
                break
            wait = int(r.headers.get("Retry-After", 0) or 0) or 30 * (attempt + 1)
            print(f"  Energy-Charts 429, waiting {wait}s", flush=True)
            time.sleep(wait)
        r.raise_for_status()
        time.sleep(5)
        j = r.json()
        s = pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True), dtype=float)
        frames.append(s)
        cur = nxt
    s = pd.concat(frames).dropna()
    s = s[~s.index.duplicated()]
    return s.groupby(s.index.floor("h")).mean()


def long_history() -> pd.DataFrame:
    t0 = time.time()
    fresh = smard.fetch_all(START.tz_convert("UTC"))
    say(f"SMARD fetched in {time.time() - t0:.0f}s: {len(fresh)} hours, "
        f"first price {fresh.price.first_valid_index()}, first wind {fresh.wind_on.first_valid_index()}")
    old_price = energy_charts_price("DE-AT-LU", START, SPLIT + pd.Timedelta(days=1))
    old_price = old_price[old_price.index < SPLIT.tz_convert("UTC")]
    say(f"Energy-Charts DE-AT-LU prices: {len(old_price)} hours "
        f"({old_price.index.min()} – {old_price.index.max()})")
    fresh["price"] = fresh.price.combine_first(old_price)
    hist = data.merge(data.load_history(), fresh)  # SMARD wins, repo values fill gaps
    hist = hist[hist.index >= START.tz_convert("UTC")]
    say(f"History: {hist.index.min()} – {hist.index.max()}, missing share per column: "
        + ", ".join(f"{c} {100 * hist[c].isna().mean():.1f}%" for c in hist))
    hist.to_csv("history_long.csv")
    return hist


def walk(feats, start, end, with_risk=True):
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, fitted, risk_models = [], None, None
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if fitted is None or i % RETRAIN_EVERY == 0:
            fitted = model.train(feats, s, window_days=WINDOW_DAYS)
            if with_risk:
                risk_models = negative.train(feats, s, window_days=WINDOW_DAYS)
        try:
            p = model.predict_day(fitted, feats, day.date())
        except ValueError:
            continue
        if with_risk:
            p = p.join(negative.predict(risk_models, feats, p.index))
        out.append(p)
        if i % 365 == 0:
            print(f"  {day.date()} …", flush=True)
    return pd.concat(out).dropna(subset=["actual"])


def yearly(p: pd.DataFrame, with_risk=True) -> pd.DataFrame:
    year = p.index.tz_convert(config.TZ).year
    rows = []
    for y, g in p.groupby(year):
        r = {"year": y, "hours": len(g),
             "mean price": g.actual.mean(),
             "MAE model": (g.forecast - g.actual).abs().mean(),
             "MAE baseline": (g.baseline - g.actual).abs().mean()}
        r["better than baseline"] = 1 - r["MAE model"] / r["MAE baseline"]
        if with_risk:
            neg = g.actual < 0
            flag = g.p_negative >= 0.5
            r["neg hours"] = int(neg.sum())
            r["caught (p≥0.5)"] = (neg & flag).sum() / max(neg.sum(), 1)
            r["precision"] = (neg & flag).sum() / max(flag.sum(), 1) if flag.sum() else np.nan
            r["AUC"] = roc_auc_score(neg, g.p_negative) if 0 < neg.sum() < len(g) else np.nan
            r["inside p10–p90"] = ((g.actual >= g.price_p10) & (g.actual <= g.price_p90)).mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("year")


def fmt(df: pd.DataFrame) -> str:
    pct = {"better than baseline", "caught (p≥0.5)", "precision", "inside p10–p90"}
    head = "| year | " + " | ".join(df.columns) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    lines = [head, sep]
    for y, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if pd.isna(v):
                cells.append("–")
            elif c in pct:
                cells.append(f"{100 * v:.0f}%")
            elif c in ("hours", "neg hours"):
                cells.append(f"{int(v)}")
            elif c == "AUC":
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{v:.1f}")
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def early_part(hist):
    t0 = time.time()
    w = weather.fetch_archive(pd.Timestamp("2021-06-01", tz="UTC"), hist.index.max())
    say(f"\nOpen-Meteo archive: {len(w)} hours from {w.dropna().index.min()} ({time.time() - t0:.0f}s)")
    days = pd.date_range(EARLY_START, hist.index.max().tz_convert(config.TZ).date(), freq="D", inclusive="left")
    out, fitted, alt_feats = [], None, None
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if fitted is None or i % RETRAIN_EVERY == 0:
            # Weekly: refit the weather -> generation mapping and v3 on mapped inputs.
            gen = weather.to_generation(w, hist, fit_until=s)
            alt = hist.copy()
            for c in weather.TARGETS:
                alt[c] = gen[c].reindex(alt.index)
            alt_feats = build(alt)
            fitted = model.train(alt_feats, s, window_days=WINDOW_DAYS)
        try:
            out.append(model.predict_day(fitted, alt_feats, day.date()))
        except ValueError:
            continue
    return pd.concat(out).dropna(subset=["actual"])


def load_long() -> pd.DataFrame:
    h = pd.read_csv("history_long.csv", index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h


def cmd_fetch():
    long_history()
    Path("fetch_log.md").write_text("\n".join(OUT))


def cmd_year(year: int):
    hist = load_long()
    feats = build(hist)
    last = str(hist.price.last_valid_index().tz_convert(config.TZ).date())
    start, end = f"{year}-01-01", min(f"{year + 1}-01-01", last)
    t0 = time.time()
    p = walk(feats, start, end)
    p.to_csv(f"pred_{year}.csv")
    print(f"{year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min")


def cmd_early():
    e = early_part(load_long())
    e.to_csv("pred_early.csv")
    Path("early_log.md").write_text("\n".join(OUT))


def _read(path):
    d = pd.read_csv(path, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def cmd_report():
    say("# 10-year walk-forward backtest\n")
    say(f"Retrained every {RETRAIN_EVERY} days on the previous {WINDOW_DAYS // 365} years "
        f"(recency half-life {config.HALF_LIFE_DAYS} days). Prices before 2018-10-01 are DE-AT-LU "
        "(from Energy-Charts), after that DE-LU (SMARD).\n")
    for log in ["fetch_log.md"]:
        if Path(log).exists():
            say(Path(log).read_text() + "\n")
    files = sorted(Path(".").glob("pred_[0-9]*.csv"))
    p = pd.concat([_read(f) for f in files]).sort_index()
    say("## Main model (TSO forecasts) and negative-price risk, per year\n")
    say(fmt(yearly(p)))
    tot_m = (p.forecast - p.actual).abs().mean()
    tot_b = (p.baseline - p.actual).abs().mean()
    say(f"\n**All years ({len(p)} hours):** MAE model {tot_m:.1f}, baseline {tot_b:.1f} "
        f"({100 * (1 - tot_m / tot_b):.0f}% better).")
    if Path("pred_early.csv").exists():
        if Path("early_log.md").exists():
            say(Path("early_log.md").read_text())
        say("\n## Early version (Open-Meteo wind/solar, pre-auction), per year\n")
        say(fmt(yearly(_read("pred_early.csv"), with_risk=False)))
    else:
        say("\nEarly version: no result (job failed).")
    p.to_csv("predictions_10y.csv")
    Path("backtest_10y.md").write_text("\n".join(OUT))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        cmd_fetch()
    elif cmd == "year":
        cmd_year(int(sys.argv[2]))
    elif cmd == "early":
        cmd_early()
    elif cmd == "report":
        cmd_report()
