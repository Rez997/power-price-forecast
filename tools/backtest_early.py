"""v5.1 validation: walk-forward test of the pre-auction (early) forecast with the v5 model.

Runs in GitHub Actions (.github/workflows/backtest-early.yml), because SMARD, Energy-Charts,
Yahoo and Open-Meteo are not reachable from everywhere.

The reference forecast uses the TSO wind/solar forecasts, which come out after the 12:00
auction on D-1, so it cannot be used for bidding. The early forecast replaces them with
wind/solar mapped from Open-Meteo weather forecasts. This test asks how good that early
forecast really is, with nothing the bidder could not have known before the auction.

Variants, all scored on the same hours, all v5 (neighbours, flows, gas/CO2, Huber+L2):

    reference               TSO wind/solar for D (post-auction; the 15.9 % figure)
    early_archive           weather for D from Open-Meteo's historical-forecast archive.
                            That archive stitches the first hours of each model run, so it
                            is a forecast made only hours ahead: optimistic.
    early_d1                weather for D from the model run one day before each hour
                            (Open-Meteo previous-runs API, *_previous_day1): about what a
                            forecast made late morning on D-1 sees.
    early_d2                same, two days before each hour: conservative.
    early_d2_lastweek_load  early_d2, and D's load taken from the same day last week. This is
                            what the daily job does when it runs before SMARD has published
                            D's load forecast (it often makes the early forecast ~02:30).

The weather -> generation mapping and the price model are refitted weekly, only on hours
before the test week, on archive weather (as in production, where weather.csv holds past
weather from the archive and tomorrow's from the live forecast).

    fetch X  X = smard | prices | flows | archive | d1 | d2 (separate jobs, they are slow)
    year Y   walk forward over year Y, write pred_Y.csv
    report   tables per variant, per year and for recent months -> backtest_early.md
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pricefc import config, market, model, negative, weather  # noqa: E402
from pricefc.features import build  # noqa: E402

WEATHER_START = pd.Timestamp("2021-06-01", tz="UTC")  # Open-Meteo archive starts about here
MARKET_START = pd.Timestamp("2019-01-01", tz="UTC")
TEST_START = "2022-01-01"
WINDOW_DAYS = 3 * 365
RETRAIN_EVERY = 7
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEADS = {"d1": "_previous_day1", "d2": "_previous_day2"}
VARIANTS = ["reference", "early_archive", "early_d1", "early_d2", "early_d2_lastweek_load"]


def _read(path, daily=False):
    d = pd.read_csv(path, index_col=0, parse_dates=daily)
    if not daily:
        d.index = pd.to_datetime(d.index, utc=True)
    return d


# ---------------------------------------------------------------- fetch

def fetch_previous(start, end, suffix) -> pd.DataFrame:
    """Weather from earlier model runs, same columns as weather.fetch_archive()."""
    frames, cur = [], start
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=90), end)
        parts = []
        for prefix, sites, variables in weather.GROUPS:
            j = weather._get(PREVIOUS_URL, {
                "latitude": ",".join(str(a) for a, _ in sites),
                "longitude": ",".join(str(b) for _, b in sites),
                "hourly": ",".join(v + suffix for v in variables), "timezone": "UTC",
                "start_date": cur.strftime("%Y-%m-%d"), "end_date": nxt.strftime("%Y-%m-%d")})
            j = j if isinstance(j, list) else [j]
            cols = {}
            for k, loc in enumerate(j):
                t = pd.to_datetime(loc["hourly"]["time"], utc=True)
                for v in variables:
                    cols[f"{prefix}{v}_{k}"] = pd.Series(loc["hourly"].get(v + suffix), index=t, dtype=float)
            parts.append(pd.DataFrame(cols))
            time.sleep(1)
        frames.append(pd.concat(parts, axis=1))
        cur = nxt + pd.Timedelta(days=1)
    df = pd.concat(frames)
    df.index.name = "time"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _coverage(name, w):
    full = w.notna().all(axis=1)
    first = full[full].index.min() if full.any() else None
    print(f"{name}: {len(w)} hours, complete from {first}, complete share {100 * full.mean():.1f}%", flush=True)


PREVIOUS_START = pd.Timestamp("2024-02-01", tz="UTC")  # previous-run weather exists from ~Mar 2024


def _end():
    return pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)


def fetch_smard():
    from pricefc import data, smard
    # DE-LU only (from Oct 2018): enough for 3-year training windows from 2022 on.
    hist = data.merge(data.load_history(), smard.fetch_all(MARKET_START - pd.Timedelta(days=120)))
    hist = hist[hist.index >= pd.Timestamp("2018-10-01", tz=config.TZ).tz_convert("UTC")]
    hist.to_csv("history_long.csv")
    print(f"SMARD: {hist.index.min()} – {hist.index.max()}", flush=True)
    daily = market.fetch_daily(MARKET_START.tz_localize(None) - pd.Timedelta(days=30))
    daily.index.name = "date"
    daily.to_csv("fuel_long.csv")
    print(f"gas/CO2: {daily.dropna().index.min()} – {daily.index.max()}", flush=True)


def fetch_weather(which):
    if which == "archive":
        w = weather.fetch_archive(WEATHER_START, _end())
    else:
        w = fetch_previous(PREVIOUS_START, _end(), LEADS[which])
    w.to_csv(f"w_{which}.csv")
    _coverage(which, w)


def fetch_market(part):
    """Neighbour prices or cross-border flows, Energy-Charts (slow: separate jobs)."""
    cols = {}
    if part == "prices":
        for z in market.ZONES:
            parts = [pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True), dtype=float)
                     for a, b in market._chunks(MARKET_START, _end(), 180)
                     if (j := market._ec("price", {"bzn": z, "start": a, "end": b})) and j.get("price")]
            if parts:
                cols[f"p_{z}"] = market._hourly(pd.concat(parts))
            print(f"  {z}: {len(cols.get(f'p_{z}', []))} hours", flush=True)
    else:
        for path, prefix in [("cbpf", "flow"), ("cbet", "sched")]:
            parts = []
            for a, b in market._chunks(MARKET_START, _end(), 60):
                j = market._ec(path, {"country": "de", "start": a, "end": b})
                if not j:
                    continue
                idx = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
                parts.append(pd.DataFrame({
                    f"{prefix}_{c['name'].lower().replace(' ', '_')}": pd.Series(c["data"], index=idx, dtype=float)
                    for c in j.get("countries", []) if c.get("data")}))
            d = pd.concat(parts)
            d = d[~d.index.duplicated()]
            for c in d:
                cols[c] = d[c].groupby(d.index.floor("h")).mean()
            print(f"  {path}: {len(d)} rows", flush=True)
    df = pd.DataFrame(cols)
    df.index.name = "time"
    df.to_csv(f"market_{part}.csv", float_format="%.2f")


def _market():
    parts = [_read(f) for f in ["market_prices.csv", "market_flows.csv"] if Path(f).exists()]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


# ---------------------------------------------------------------- walk forward

class Mapping:
    """weather -> wind_on / wind_off / solar, fitted on archive weather before `until`."""

    def __init__(self, w, hist, until):
        X = weather._design(w)
        self.models = {}
        for target in weather.TARGETS:
            cols = weather._columns(X, target)
            y = hist[target].reindex(X.index)
            mask = X[cols].notna().all(axis=1) & y.notna() & (X.index < until)
            m = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
            m.fit(X.loc[mask, cols], y[mask])
            self.models[target] = (m, cols)

    def apply(self, w) -> pd.DataFrame:
        X = weather._design(w)
        out = pd.DataFrame(index=X.index)
        for target, (m, cols) in self.models.items():
            ok = X[cols].notna().all(axis=1)
            out[target] = np.nan
            if ok.any():
                out.loc[ok, target] = m.predict(X.loc[ok, cols])
        out["solar"] = out["solar"].clip(lower=0)
        return out


def _predict(fitted, risk, feats, day, variant):
    p = model.predict_day(fitted, feats, day)
    p = p.join(negative.predict(risk, feats, p.index))
    p["solar"] = feats.solar.reindex(p.index)
    p["variant"] = variant
    return p


def cmd_year(year: int):
    hist = _read("history_long.csv")
    mk = (_market(), _read("fuel_long.csv", daily=True))
    w = {"archive": _read("w_archive.csv")}
    for name in LEADS:
        w[name] = _read(f"w_{name}.csv")
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    feats_ref = build(hist, mk)
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            fit_r = model.train(feats_ref, s, window_days=WINDOW_DAYS)
            risk_r = negative.train(feats_ref, s, window_days=WINDOW_DAYS)
            mapping = Mapping(w["archive"], hist, s)
            alt = hist.copy()
            gen = mapping.apply(w["archive"])
            for c in weather.TARGETS:
                alt[c] = gen[c].reindex(alt.index)
            feats_e = build(alt, mk)
            fit_e = model.train(feats_e, s, window_days=WINDOW_DAYS)
            risk_e = negative.train(feats_e, s, window_days=WINDOW_DAYS)
        try:
            out.append(_predict(fit_r, risk_r, feats_ref, day.date(), "reference"))
        except ValueError:
            continue
        hours = pd.date_range(s, e, freq="h", inclusive="left")
        window = alt[(alt.index >= s - pd.Timedelta(days=10)) & (alt.index < e)].copy()
        for variant, src, lastweek in [("early_archive", "archive", False), ("early_d1", "d1", False),
                                       ("early_d2", "d2", False), ("early_d2_lastweek_load", "d2", True)]:
            gen = mapping.apply(w[src].reindex(hours))
            if gen.isna().any().any():
                continue  # no weather of that kind for this day
            v = window.copy()
            for c in weather.TARGETS:
                v.loc[hours, c] = gen[c].to_numpy()
            if lastweek:
                v.loc[hours, "load"] = hist.load.reindex(hours - pd.Timedelta(days=7)).to_numpy()
            try:
                out.append(_predict(fit_e, risk_e, build(v, mk), day.date(), variant))
            except ValueError:
                continue
        if i % 30 == 0:
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"pred_{year}.csv")
    print(f"{year}: {len(p)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report

def _stats(g: pd.DataFrame) -> dict:
    e = g.forecast - g.actual
    rmse = float(np.sqrt((e ** 2).mean()))
    med = g.actual.median()
    neg, flag = g.actual < 0, g.p_negative >= 0.5
    sw = g.solar.fillna(0)
    return {
        "hours": len(g),
        "RMSE": rmse,
        "% of median": 100 * rmse / med if med > 0 else np.nan,
        "MAE": e.abs().mean(),
        "RMSE baseline": float(np.sqrt(((g.baseline - g.actual) ** 2).mean())),
        "solar-weighted MAE": float((e.abs() * sw).sum() / sw.sum()) if sw.sum() > 0 else np.nan,
        "neg caught": 100 * (neg & flag).sum() / neg.sum() if neg.sum() else np.nan,
        "neg precision": 100 * (neg & flag).sum() / flag.sum() if flag.sum() else np.nan,
        "inside p10–p90": 100 * ((g.actual >= g.price_p10) & (g.actual <= g.price_p90)).mean(),
    }


def _table(p: pd.DataFrame, by=None) -> str:
    rows = []
    groups = [("all", p)] if by is None else list(p.groupby(by))
    for key, g in groups:
        for variant in VARIANTS:
            gv = g[g.variant == variant]
            if len(gv):
                rows.append({"period": key, "variant": variant, **_stats(gv)})
    t = pd.DataFrame(rows)
    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for _, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, str) or c == "period":
                cells.append(str(v))
            elif pd.isna(v):
                cells.append("–")
            elif c == "hours":
                cells.append(str(int(v)))
            elif c in ("% of median", "neg caught", "neg precision", "inside p10–p90"):
                cells.append(f"{v:.1f}%" if c == "% of median" else f"{v:.0f}%")
            else:
                cells.append(f"{v:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _common(p: pd.DataFrame, variants) -> pd.DataFrame:
    """Only hours every listed variant has, so the comparison is on the same hours."""
    q = p[p.variant.isin(variants)]
    n = q.groupby(level=0).variant.nunique()
    return q[q.index.isin(n[n == len(variants)].index)]


def cmd_report():
    p = pd.concat([_read(f) for f in sorted(Path(".").glob("pred_[0-9]*.csv"))]).sort_index()
    out = ["# Early (pre-auction) forecast, walk-forward test of v5\n",
           f"Retrained every {RETRAIN_EVERY} days on the {WINDOW_DAYS // 365} years before "
           f"(recency half-life {config.HALF_LIFE_DAYS} days), v5 features, Huber+L2 ensemble. "
           "Weather -> wind/solar mapping refitted weekly on archive weather before the week. "
           "See tools/backtest_early.py for what each variant may use.\n",
           "RMSE and MAE in EUR/MWh; '% of median' = RMSE / median price of the same hours. "
           "Solar-weighted MAE weights each hour by Germany's solar generation forecast.\n"]
    for v in VARIANTS:
        pv = p[p.variant == v]
        if len(pv):
            out.append(f"- {v}: {len(pv)} hours, {pv.index.min().date()} – {pv.index.max().date()}")
    all_v = [v for v in VARIANTS if (p.variant == v).any()]
    both = _common(p, ["reference", "early_archive"])
    out += ["\n## Reference vs early (archive weather), all years\n", _table(both),
            "\n### Per year\n", _table(both, both.index.tz_convert(config.TZ).year)]
    allc = _common(p, all_v)
    if len(allc) and len(all_v) > 2:
        out += [f"\n## All variants on the hours they share ({allc.index.min().date()} – "
                f"{allc.index.max().date()})\n", _table(allc),
                "\n### Per year\n", _table(allc, allc.index.tz_convert(config.TZ).year)]
        recent = allc[allc.index >= pd.Timestamp("2026-08-01", tz=config.TZ)]
        if len(recent):
            out += ["\n## 1 Aug 2026 – end (the period of the 15.9 % figure)\n", _table(recent)]
    else:
        out.append("\nPrevious-run weather (early_d1/d2) had no usable data; only the archive variant ran.")
    text = "\n".join(out)
    Path("backtest_early.md").write_text(text)
    p.to_csv("predictions_early.csv")
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        part = sys.argv[2]
        if part == "smard":
            fetch_smard()
        elif part in ("prices", "flows"):
            fetch_market(part)
        else:
            fetch_weather(part)
    elif cmd == "year":
        cmd_year(int(sys.argv[2]))
    elif cmd == "report":
        cmd_report()
