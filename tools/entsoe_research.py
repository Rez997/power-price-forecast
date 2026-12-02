"""v6 research: do ENTSO-E data lower the error? Plant outages, neighbours' forecasts, NTC.

Runs in GitHub Actions (.github/workflows/entsoe-research.yml) with the ENTSOE_API_KEY
secret. The base data (SMARD history, neighbour prices, flows, gas/CO2) comes from the
Early backtest run's `data` artifact, so it is not fetched twice.

    fetch   ENTSO-E data from 2019 -> entsoe_raw/*.csv, then entsoe_hourly.csv
    year Y  walk-forward over year Y for every variant -> v6_Y.csv
    report  RMSE / % of median / MAE per variant, per year and recent months -> entsoe_research.md

What each input may use for day D (the auction closes at 12:00 on D-1):
- Outages (generation units >= 100 MW, DE-LU and FR): only outage notices whose latest
  version was published before 12:00 on D-1. ENTSO-E returns the latest version of each
  notice only, so a notice revised after that time is left out (conservative).
- Neighbours' day-ahead load forecasts: published before the auction (EU rule: two hours
  before gate closure).
- Neighbours' day-ahead wind/solar forecasts: due by 18:00 on D-1, i.e. after the auction,
  exactly like the German TSO wind/solar the reference model already uses. Fine for the
  reference forecast; the early (pre-auction) forecast cannot use them.
- Day-ahead NTC on the borders that are not flow-based (DK1, DK2, SE4, NO2, CH): set
  before the auction.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pricefc import config, features, model  # noqa: E402
from pricefc.features import build  # noqa: E402

START = pd.Timestamp("2019-01-01", tz=config.TZ)
TEST_START = "2022-01-01"
WINDOW_DAYS = 3 * 365
RETRAIN_EVERY = 7
NEIGHBOURS = ["FR", "NL", "BE", "AT", "PL", "CZ", "CH", "DK_1", "DK_2", "NO_2", "SE_4"]
NTC_BORDERS = ["CH", "DK_1", "DK_2", "SE_4", "NO_2"]
OUTAGE_ZONES = ["DE_LU", "FR"]
FUELS = {"B14": "nuclear", "B02": "lignite", "B05": "coal", "B04": "gas"}
RAW = Path("entsoe_raw")


def _client():
    from entsoe import EntsoePandasClient
    key = os.environ.get("ENTSOE_API_KEY") or os.environ.get("ENTSONE_API_KEY")
    if not key:
        raise SystemExit("no ENTSO-E key in the environment (secret ENTSOE_API_KEY)")
    return EntsoePandasClient(api_key=key, retry_count=5, retry_delay=20)


def _years(end):
    cur = START
    while cur < end:
        nxt = min(cur + pd.DateOffset(years=1), end)
        yield cur, nxt
        cur = nxt


def _safe(what, fn):
    for attempt in range(3):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - one missing series must not stop the rest
            name = type(e).__name__
            if name in ("NoMatchingDataError", "InvalidBusinessParameterError", "InvalidPSRTypeError"):
                print(f"  {what}: no data ({name})", flush=True)
                return None
            print(f"  {what}: {name}: {str(e)[:200]} (try {attempt + 1})", flush=True)
            time.sleep(30 * (attempt + 1))
    return None


def _hourly(x) -> pd.DataFrame:
    x = x.to_frame() if isinstance(x, pd.Series) else x
    x.index = pd.DatetimeIndex(x.index).tz_convert("UTC")
    x = x[~x.index.duplicated()]
    return x.resample("h").mean()


# ---------------------------------------------------------------- fetch

def _save(cols: dict, name: str):
    df = pd.DataFrame({k: v[~v.index.duplicated()] for k, v in cols.items()})
    df.index.name = "time"
    df.to_csv(RAW / f"series_{name}.csv", float_format="%.1f")


def fetch_zone(client, end, z):
    """Day-ahead load and wind+solar forecasts of one neighbouring zone."""
    load, ws = [], []
    for a, b in _years(end):
        r = _safe(f"load fc {z} {a.year}", lambda: client.query_load_forecast(z, start=a, end=b))
        if r is not None:
            load.append(_hourly(r).iloc[:, 0])
        r = _safe(f"wind/solar fc {z} {a.year}", lambda: client.query_wind_and_solar_forecast(z, start=a, end=b))
        if r is not None:
            ws.append(_hourly(r).sum(axis=1, min_count=1))
    cols = {}
    if load:
        cols[f"{z}_load_fc"] = pd.concat(load)
    if ws:
        cols[f"{z}_res_fc"] = pd.concat(ws)
    print(f"{z}: load {sum(map(len, load))} h, wind+solar {sum(map(len, ws))} h", flush=True)
    _save(cols, z)


def fetch_ntc(client, end):
    cols = {}
    for z in NTC_BORDERS:
        for frm, to, tag in [("DE_LU", z, "exp"), (z, "DE_LU", "imp")]:
            parts = []
            for a, b in _years(end):
                r = _safe(f"NTC {frm}->{to} {a.year}",
                          lambda: client.query_net_transfer_capacity_dayahead(frm, to, start=a, end=b))
                if r is not None:
                    parts.append(_hourly(r).iloc[:, 0])
            if parts:
                cols[f"ntc_{tag}_{z}"] = pd.concat(parts)
            print(f"NTC {frm}->{to}: {sum(map(len, parts))} h", flush=True)
    _save(cols, "ntc")


def fetch_outages(client, end, z, year):
    keep = ["docstatus", "mrid", "revision", "businesstype", "plant_type", "nominal_power",
            "start", "end", "avail_qty"]
    a = max(START, pd.Timestamp(f"{year}-01-01", tz=config.TZ))
    b = min(end, pd.Timestamp(f"{year + 1}-01-01", tz=config.TZ))
    parts = []
    # month by month: the API caps a query at 200 notices (entsoe-py pages through)
    for m0 in pd.date_range(a, b, freq="MS", inclusive="left"):
        m1 = min(m0 + pd.DateOffset(months=1), b)
        r = _safe(f"outages {z} {m0:%Y-%m}",
                  lambda: client.query_unavailability_of_generation_units(z, start=m0, end=m1))
        if r is not None and len(r):
            parts.append(r.reset_index()[["created_doc_time"] + [c for c in keep if c in r.columns]])
        print(f"outages {z} {m0:%Y-%m}: {sum(len(p) for p in parts)} rows so far", flush=True)
    if parts:
        pd.concat(parts).drop_duplicates().to_csv(RAW / f"outages_{z}_{year}.csv", index=False)


def outage_hourly(rows: pd.DataFrame, days: pd.DatetimeIndex, prefix: str) -> pd.DataFrame:
    """Unavailable MW per hour of each day D, from notices known before 12:00 on D-1."""
    r = rows.copy()
    for c in ["created_doc_time", "start", "end"]:
        r[c] = pd.to_datetime(r[c], utc=True)
    for c in ["nominal_power", "avail_qty"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r[~r.docstatus.astype(str).str.contains("ancel|ithdraw", na=False)]
    r["mw"] = (r.nominal_power - r.avail_qty).clip(lower=0)
    r = r.dropna(subset=["mw", "start", "end"])
    r["fuel"] = r.plant_type.map(lambda p: next((v for k, v in FUELS.items() if str(p).startswith(k)
                                                  or v in str(p).lower()), "other"))
    r["forced"] = r.businesstype.astype(str).str.contains("A54|nplanned|orced")
    def naive(x):  # UTC as numpy datetime64, for fast comparisons
        return x.dt.tz_convert(None).to_numpy() if isinstance(x, pd.Series) \
            else x.tz_convert("UTC").tz_localize(None).to_datetime64()
    created, starts, ends = naive(r.created_doc_time), naive(r.start), naive(r.end)
    out = []
    for day in days:
        s, e = model.day_bounds(day.date())
        cutoff = (pd.Timestamp(day.date()) - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).tz_localize(config.TZ)
        m = (created < naive(cutoff)) & (starts < naive(e)) & (ends > naive(s))
        d = r[m]
        if len(d):  # latest version of each notice known at the cutoff
            d = d[d.created_doc_time == d.groupby("mrid").created_doc_time.transform("max")]
        hours = pd.date_range(s, e, freq="h", inclusive="left")
        frame = pd.DataFrame(0.0, index=hours, columns=["total", "forced"] + list(FUELS.values()))
        for _, x in d.iterrows():
            sl = (hours >= x.start.floor("h")) & (hours < x.end)
            frame.loc[sl, "total"] += x.mw
            if x.forced:
                frame.loc[sl, "forced"] += x.mw
            if x.fuel in frame:
                frame.loc[sl, x.fuel] += x.mw
        out.append(frame)
    f = pd.concat(out)
    return f.add_prefix(f"{prefix}_out_")


def cmd_fetch(what: str):
    """what: a zone (FR, NL, ...), 'ntc', or 'outages-<ZONE>-<YEAR>' (separate jobs: ENTSO-E is slow)."""
    client = _client()
    RAW.mkdir(exist_ok=True)
    end = pd.Timestamp.now(tz=config.TZ).normalize() + pd.Timedelta(days=2)
    t0 = time.time()
    if what == "ntc":
        fetch_ntc(client, end)
    elif what.startswith("outages-"):
        _, z, year = what.split("-")
        fetch_outages(client, end, z, int(year))
    else:
        fetch_zone(client, end, what)
    print(f"{what} done in {time.time() - t0:.0f}s", flush=True)


def cmd_prep():
    frames = []
    for f in sorted(RAW.glob("series_*.csv")):
        d = pd.read_csv(f, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        frames.append(d)
    series = pd.concat(frames, axis=1).sort_index()
    local = series.index.tz_convert(config.TZ)
    days = pd.date_range(local.min().date(), local.max().date(), freq="D")
    parts = [series]
    for z in OUTAGE_ZONES:
        files = sorted(RAW.glob(f"outages_{z}_*.csv"))
        if files:
            t0 = time.time()
            rows = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates()
            print(f"outages {z}: {len(rows)} notice rows from {len(files)} years", flush=True)
            o = outage_hourly(rows, days, z.split("_")[0].lower())
            print(f"outages {z}: {len(o)} hours, mean total {o.iloc[:, 0].mean():.0f} MW "
                  f"({time.time() - t0:.0f}s)", flush=True)
            parts.append(o)
    h = pd.concat(parts, axis=1).sort_index()
    h.index.name = "time"
    h.to_csv("entsoe_hourly.csv", float_format="%.1f")
    print(h.describe().T.round(0).to_string(), flush=True)


# ---------------------------------------------------------------- walk forward

def _read(path, daily=False):
    d = pd.read_csv(path, index_col=0, parse_dates=daily)
    if not daily:
        d.index = pd.to_datetime(d.index, utc=True)
    return d


def add_v6(df: pd.DataFrame, e: pd.DataFrame) -> dict:
    """Add ENTSO-E features to the v5 frame; return the feature groups."""
    e = e.reindex(df.index)
    lag = features._lag
    groups = {"outages": [], "neighbour_fc": [], "ntc": []}
    for c in [c for c in e if "_out_" in c]:
        df[c] = e[c]
        df[f"d_{c}"] = e[c] - lag(e[c], 24)
        groups["outages"] += [c, f"d_{c}"]
    load = [c for c in e if c.endswith("_load_fc")]
    res = [c for c in e if c.endswith("_res_fc")]
    if load:
        df["nb_load_fc"] = e[load].sum(axis=1, min_count=len(load) // 2)
        df["d_nb_load_fc"] = df.nb_load_fc - lag(df.nb_load_fc, 24)
        groups["neighbour_fc"] += ["nb_load_fc", "d_nb_load_fc"]
    if res:
        df["nb_res_fc"] = e[res].sum(axis=1, min_count=len(res) // 2)
        df["d_nb_res_fc"] = df.nb_res_fc - lag(df.nb_res_fc, 24)
        groups["neighbour_fc"] += ["nb_res_fc", "d_nb_res_fc"]
    if load and res:
        df["nb_residual"] = df.nb_load_fc - df.nb_res_fc
        df["d_nb_residual"] = df.nb_residual - lag(df.nb_residual, 24)
        groups["neighbour_fc"] += ["nb_residual", "d_nb_residual"]
    for z in ["FR", "NL", "PL", "AT"]:
        if f"{z}_load_fc" in e and f"{z}_res_fc" in e:
            r = e[f"{z}_load_fc"] - e[f"{z}_res_fc"].fillna(0)
            df[f"{z}_resid_fc"] = r
            df[f"d_{z}_resid_fc"] = r - lag(r, 24)
            groups["neighbour_fc"] += [f"{z}_resid_fc", f"d_{z}_resid_fc"]
    for c in [c for c in e if c.startswith("ntc_")]:
        df[c] = e[c]
        groups["ntc"].append(c)
    return groups


def variants(groups):
    base = list(features.FEATURES)
    v = {"v5": base}
    for g in ["outages", "neighbour_fc", "ntc"]:
        if groups[g]:
            v[f"v5+{g}"] = base + groups[g]
    v["v6 (all)"] = base + sum(groups.values(), [])
    return v


def cmd_year(year: int):
    hist = _read("history_long.csv")
    market = pd.concat([_read(f) for f in ["market_prices.csv", "market_flows.csv"] if Path(f).exists()], axis=1)
    mk = (market, _read("fuel_long.csv", daily=True))
    feats = build(hist, mk)
    groups = add_v6(feats, _read("entsoe_hourly.csv"))
    print({k: len(v) for k, v in groups.items()}, flush=True)
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, fitted, t0 = [], {}, time.time()
    for i, day in enumerate(days):
        s, _ = model.day_bounds(day.date())
        for name, cols in variants(groups).items():
            model.FEATURES = cols
            if i % RETRAIN_EVERY == 0:
                fitted[name] = model.train(feats, s, window_days=WINDOW_DAYS)
            try:
                p = model.predict_day(fitted[name], feats, day.date())
            except ValueError:
                continue
            p["variant"] = name
            out.append(p)
        if i % 30 == 0:
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"v6_{year}.csv")
    print(f"{year}: {len(p)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)


def _rows(p, label):
    rows = []
    for name, g in p.groupby("variant", sort=False):
        e = g.forecast - g.actual
        rmse = float(np.sqrt((e ** 2).mean()))
        rows.append({"period": label, "variant": name, "hours": len(g), "RMSE": rmse,
                     "% of median": 100 * rmse / g.actual.median(), "MAE": e.abs().mean(),
                     "top-5% hours share of sq. error": 100 * np.sort(e ** 2)[-max(len(e) // 20, 1):].sum()
                     / (e ** 2).sum()})
    return rows


def _md(rows):
    t = pd.DataFrame(rows)
    lines = ["| " + " | ".join(t.columns) + " |", "|---" * len(t.columns) + "|"]
    for _, r in t.iterrows():
        cells = [str(r.period), r.variant, str(int(r.hours)), f"{r.RMSE:.2f}", f"{r['% of median']:.1f}%",
                 f"{r.MAE:.2f}", f"{r['top-5% hours share of sq. error']:.0f}%"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_explore():
    """What do the ENTSO-E data look like around the hours v5 gets badly wrong?"""
    e = _read("entsoe_hourly.csv")
    p = pd.concat([_read(f) for f in sorted(Path(".").glob("v6_[0-9]*.csv"))]).sort_index()
    p = p[p.variant == "v5"]
    df = pd.DataFrame(index=e.index)
    add_v6(df, e)
    x = df.reindex(p.index)
    err = p.actual - p.forecast  # > 0: price came out higher than forecast
    sq = err ** 2
    top = sq >= sq.quantile(0.95)
    out = ["# What the ENTSO-E data show around v5's big errors\n",
           f"v5 walk-forward errors, {p.index.min().date()} – {p.index.max().date()}, {len(p)} hours. "
           "'top 5 %' = the 5 % of hours with the largest squared error "
           f"({100 * sq[top].sum() / sq.sum():.0f}% of all squared error); "
           f"in {100 * (err[top] > 0).mean():.0f}% of them the price came out higher than forecast.\n",
           "## Coverage\n", "| column | from | missing in test hours |", "|---|---|---|"]
    for c in e:
        s = e[c].dropna()
        out.append(f"| {c} | {s.index.min().date() if len(s) else '–'} | {100 * x[c].isna().mean() if c in x else 100:.0f}% |"
                   if c in x else f"| {c} | {s.index.min().date() if len(s) else '–'} | – |")
    out += ["\n## Top-5 % error hours vs the rest, and correlation with the signed error\n",
            "| feature | mean, top 5 % | mean, rest | corr with error | corr, top 5 % only |", "|---|---|---|---|---|"]
    for c in x:
        if x[c].notna().mean() < 0.3:
            continue
        out.append(f"| {c} | {x.loc[top, c].mean():.0f} | {x.loc[~top, c].mean():.0f} | "
                   f"{x[c].corr(err):+.2f} | {x.loc[top, c].corr(err[top]):+.2f} |")
    day = p.index.tz_convert(config.TZ).date
    daily = pd.DataFrame({"RMSE": sq.groupby(day).mean() ** 0.5, "bias": err.groupby(day).mean(),
                          "max price": p.actual.groupby(day).max()})
    for c in ["de_out_total", "de_out_forced", "fr_out_nuclear", "d_de_out_total", "d_nb_residual", "d_FR_resid_fc"]:
        if c in x:
            daily[c] = x[c].groupby(day).mean()
    worst = daily.sort_values("RMSE", ascending=False).head(15)
    out += ["\n## 15 worst days for v5 (daily means)\n",
            "| day | " + " | ".join(worst.columns) + " |", "|---" * (len(worst.columns) + 1) + "|"]
    out += [f"| {d} | " + " | ".join("–" if pd.isna(v) else f"{v:.0f}" for v in r) + " |"
            for d, r in worst.iterrows()]
    text = "\n".join(out)
    Path("entsoe_explore.md").write_text(text)
    print(text)


def cmd_report():
    p = pd.concat([_read(f) for f in sorted(Path(".").glob("v6_[0-9]*.csv"))]).sort_index()
    n = p.groupby(level=0).variant.nunique()
    p = p[p.index.isin(n[n == n.max()].index)]  # same hours for every variant
    year = p.index.tz_convert(config.TZ).year
    rows = _rows(p, "all")
    for y, g in p.groupby(year):
        rows += _rows(g, str(y))
    recent = p[p.index >= pd.Timestamp("2026-08-01", tz=config.TZ)]
    if len(recent):
        rows += _rows(recent, "Aug–Dec 2026")
    text = "\n".join([
        "# v6 research: ENTSO-E outages, neighbours' forecasts, NTC\n",
        f"Reference setting (TSO wind/solar). Walk-forward, retrained every {RETRAIN_EVERY} days on the "
        f"{WINDOW_DAYS // 365} years before, Huber+L2 ensemble, same hours for every variant "
        f"({p.index.min().date()} – {p.index.max().date()}). RMSE/MAE in EUR/MWh.\n",
        _md(rows)])
    Path("entsoe_research.md").write_text(text)
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        cmd_fetch(sys.argv[2])
    else:
        {"prep": cmd_prep, "report": cmd_report, "explore": cmd_explore}.get(cmd, lambda: cmd_year(int(sys.argv[2])))()
