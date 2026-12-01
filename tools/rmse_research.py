"""RMSE research: do neighbour markets, gas/CO2 and peak-focused training lower the error?

Runs in GitHub Actions (.github/workflows/rmse-research.yml), because SMARD, Energy-Charts
and Yahoo are not reachable from everywhere.

    fetch   SMARD history from 2015 (as tools/backtest_long.py) plus
            - day-ahead prices of the neighbouring bidding zones (Energy-Charts)
            - German cross-border physical flows and scheduled exchanges (Energy-Charts)
            - TTF gas front month and EU carbon (Yahoo daily closes)
    year Y  walk-forward over year Y for every variant (retrain weekly on the 3 years before)
    report  per-year and per-period RMSE, % of median, MAE for every variant

No leakage: everything a variant uses for day D is known before the 12:00 auction on D-1.
- Neighbour prices: only day D-1 (cleared together with Germany in the D-2 auction).
  Day D's neighbour prices come out of the same coupled auction as Germany's, so unusable.
- Cross-border flows / exchanges: only day D-2 (complete and published by 12:00 on D-1).
- Gas and CO2: the settlement of D-2 (the D-1 close happens after the auction).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pricefc import config, model  # noqa: E402
from pricefc.features import CORE_FEATURES, FEATURES, _lag, build  # noqa: E402

ZONES = ["FR", "NL", "AT", "PL", "CH", "DK1", "DK2", "SE4", "NO2", "BE", "CZ"]
START = pd.Timestamp("2015-01-01", tz="UTC")
WINDOW_DAYS = 3 * 365
RETRAIN_EVERY = 7
EVENING = [17, 18, 19, 20, 21]
H = {"User-Agent": "power-price-forecast research"}


# ---------------------------------------------------------------- fetch

def _ec(path, params):
    for attempt in range(10):
        try:
            r = requests.get(f"https://api.energy-charts.info/{path}", params=params, headers=H, timeout=180)
        except requests.RequestException as e:
            print(f"  {path} {params}: {e}", flush=True)
            time.sleep(20)
            continue
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 0) or 0) or 20 * (attempt + 1)
            time.sleep(wait)
            continue
        time.sleep(4)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Energy-Charts {path} kept failing")


def _chunks(days):
    end = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2)
    cur = START
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def neighbour_prices() -> pd.DataFrame:
    out = {}
    for z in ZONES:
        parts = []
        for a, b in _chunks(180):
            j = _ec("price", {"bzn": z, "start": a.strftime("%Y-%m-%d"), "end": b.strftime("%Y-%m-%d")})
            if j and j.get("price"):
                parts.append(pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True),
                                       dtype=float))
        if parts:
            s = pd.concat(parts).dropna()
            s = s[~s.index.duplicated()]
            out[f"p_{z}"] = s.groupby(s.index.floor("h")).mean()
            print(f"  price {z}: {len(out[f'p_{z}'])} hours from {out[f'p_{z}'].index.min()}", flush=True)
    return pd.DataFrame(out)


def _parse_flows(j, prefix):
    """Energy-Charts cbpf/cbet: {'unix_seconds': [...], 'countries': [{'name', 'data'}, ...]}."""
    idx = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
    cols = {}
    for c in j.get("countries", []):
        name = c.get("name", "?").lower().replace(" ", "_")
        cols[f"{prefix}_{name}"] = pd.Series(c.get("data"), index=idx, dtype=float)
    return pd.DataFrame(cols)


def flows(path, prefix) -> pd.DataFrame:
    parts = []
    for i, (a, b) in enumerate(_chunks(60)):
        j = _ec(path, {"country": "de", "start": a.strftime("%Y-%m-%d"), "end": b.strftime("%Y-%m-%d")})
        if not j:
            continue
        if i == 0:
            print(f"  {path} keys: {list(j)}; countries: {[c.get('name') for c in j.get('countries', [])]}", flush=True)
        parts.append(_parse_flows(j, prefix))
    d = pd.concat(parts)
    d = d[~d.index.duplicated()]
    d = d.groupby(d.index.floor("h")).mean()
    print(f"  {path}: {len(d)} hours, columns {list(d.columns)}", flush=True)
    return d


def yahoo(symbol) -> pd.Series:
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", headers={"User-Agent": "Mozilla/5.0"},
                     params={"period1": 1420070400, "period2": int(time.time()) + 86400, "interval": "1d"}, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    off = res["meta"].get("gmtoffset", 0)
    dates = pd.to_datetime(np.array(res["timestamp"]) + off, unit="s").normalize()
    s = pd.Series(res["indicators"]["quote"][0]["close"], index=dates, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")]
    print(f"  {symbol}: {len(s)} days {s.index.min().date()} – {s.index.max().date()}, "
          f"first {s.iloc[0]:.2f}, last {s.iloc[-1]:.2f}", flush=True)
    return s


def cmd_fetch():
    import backtest_long
    t0 = time.time()
    hist = backtest_long.long_history()  # writes history_long.csv
    print(f"SMARD done {time.time() - t0:.0f}s", flush=True)
    parts = [hist, neighbour_prices()]
    print(f"prices done {time.time() - t0:.0f}s", flush=True)
    for path, prefix in [("cbpf", "flow"), ("cbet", "sched")]:
        try:
            parts.append(flows(path, prefix))
        except Exception as e:  # noqa: BLE001 - keep the rest of the data
            print(f"  {path} failed: {e}", flush=True)
    print(f"flows done {time.time() - t0:.0f}s", flush=True)
    ext = pd.concat(parts, axis=1).sort_index()
    ext = ext[ext.index >= START]
    ext.to_csv("history_ext.csv", float_format="%.2f")
    daily = {}
    for name, sym in [("gas", "TTF=F"), ("co2_idx", "^ICEEUA"), ("co2_etc", "CO2.L"), ("krbn", "KRBN")]:
        try:
            daily[name] = yahoo(sym)
        except Exception as e:  # noqa: BLE001
            print(f"  {sym} failed: {e}", flush=True)
    pd.DataFrame(daily).to_csv("fuel_daily.csv")
    print("missing share: " + ", ".join(f"{c} {100 * ext[c].isna().mean():.0f}%" for c in ext), flush=True)


# ---------------------------------------------------------------- features

def load():
    h = pd.read_csv("history_ext.csv", index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    f = pd.read_csv("fuel_daily.csv", index_col=0, parse_dates=True)
    return h, f


def _daily_known(s: pd.Series, local_day: pd.DatetimeIndex, lag_days: int) -> np.ndarray:
    """Last close on or before (D - lag_days) for every row's local calendar day D."""
    s = s.dropna()
    cal = pd.date_range(min(s.index.min(), local_day.min()), local_day.max(), freq="D")
    s = s.reindex(cal).ffill()
    return s.reindex(local_day - pd.Timedelta(days=lag_days)).to_numpy()


def build_ext(hist: pd.DataFrame, fuel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    base_cols = config.COLUMNS
    df = build(hist[base_cols])
    ext = hist.reindex(df.index)
    local = df.index.tz_convert(config.TZ)
    day = pd.DatetimeIndex(local.tz_localize(None)).normalize()
    groups = {"fuel": [], "nb": [], "flow": []}

    # Fuel: TTF gas (EUR/MWh) and EU carbon, settlement of D-2.
    if "gas" in fuel:
        df["gas"] = _daily_known(fuel.gas, day, 2)
        df["gas_chg"] = df.gas - _daily_known(fuel.gas, day, 3)
        df["gas_chg_week"] = df.gas - _daily_known(fuel.gas, day, 9)
        # A gas plant at ~50 % efficiency: fuel cost per MWh of power vs yesterday's price.
        df["gas_cost_vs_lag24"] = 2 * df.gas - df.price_lag_24
        df["gas_cost_vs_yday_max"] = 2 * df.gas - df.yday_max
        groups["fuel"] += ["gas", "gas_chg", "gas_chg_week", "gas_cost_vs_lag24", "gas_cost_vs_yday_max"]
    co2 = next((c for c in ["co2_idx", "co2_etc", "krbn"] if c in fuel and fuel[c].notna().sum() > 500), None)
    if co2:
        lvl = _daily_known(fuel[co2], day, 2)
        df["co2_ret"] = np.log(lvl / _daily_known(fuel[co2], day, 3))
        df["co2_ret_week"] = np.log(lvl / _daily_known(fuel[co2], day, 9))
        groups["fuel"] += ["co2_ret", "co2_ret_week"]

    # Neighbour prices of day D-1 (same hour, and the day's mean), and the spread to Germany.
    spreads, changes = [], []
    for z in ZONES:
        c = f"p_{z}"
        if c not in ext or ext[c].notna().sum() < 1000:
            continue
        p = ext[c]
        df[f"{z}_lag24"] = _lag(p, 24)
        df[f"{z}_spread24"] = df.price_lag_24 - df[f"{z}_lag24"]
        df[f"{z}_chg"] = df[f"{z}_lag24"] - _lag(p, 48)
        spreads.append(f"{z}_spread24")
        changes.append(f"{z}_chg")
        groups["nb"] += [f"{z}_lag24", f"{z}_spread24"]
    if spreads:
        df["nb_spread_mean"] = df[spreads].mean(axis=1)
        df["nb_chg_mean"] = df[changes].mean(axis=1)
        df["de_chg"] = df.price_lag_24 - _lag(df.price, 48)
        df["nb_vs_de_chg"] = df.nb_chg_mean - df.de_chg
        groups["nb"] += ["nb_spread_mean", "nb_chg_mean", "nb_vs_de_chg"]

    # Cross-border flows of day D-2 (positive = export? whatever the sign, the tree learns it).
    for prefix in ["flow", "sched"]:
        cols = [c for c in ext.columns if c.startswith(prefix + "_") and ext[c].notna().sum() > 1000]
        if not cols:
            continue
        total = [c for c in cols if c.endswith("_sum")]
        each = [c for c in cols if c not in total]
        net = ext[total[0]] if total else ext[each].sum(axis=1, min_count=1)
        df[f"{prefix}_net_lag48"] = _lag(net, 48)
        df[f"{prefix}_net_d2_mean"] = _lag(net.groupby(day).transform("mean"), 48)
        groups["flow"] += [f"{prefix}_net_lag48", f"{prefix}_net_d2_mean"]
        for c in each:
            df[f"{c}_lag48"] = _lag(ext[c], 48)
            groups["flow"].append(f"{c}_lag48")
    return df, groups


# ---------------------------------------------------------------- models

def lgbm(objective="huber", seed=0):
    from pricefc.tuning import _lgbm, active_settings
    p = _lgbm(active_settings()["lgbm"])
    p["random_state"] = seed
    if objective != "huber":
        p["objective"] = objective
        p.pop("alpha", None)
    return p


def fit(feats, until, cols, objective="huber", hours=None, peak_weight=1.0, seed=0):
    d = feats[(feats.index < until) & (feats.index >= until - pd.Timedelta(days=WINDOW_DAYS))]
    d = d.dropna(subset=CORE_FEATURES + ["target"])
    if hours is not None:
        d = d[d.hour.isin(hours)]
    w = model.recency_weights(d.index, until, config.HALF_LIFE_DAYS)
    if peak_weight != 1.0:
        w = w * np.where(d.hour.isin(EVENING), peak_weight, 1.0)
    m = LGBMRegressor(**lgbm(objective, seed))
    m.fit(d[cols], d.target, sample_weight=w)
    return m


def variants(groups):
    base = list(FEATURES)
    fuel = base + groups["fuel"]
    nb = base + groups["nb"]
    flow = base + groups["flow"]
    allf = base + groups["fuel"] + groups["nb"] + groups["flow"]
    # name -> list of (columns, objective, hours, peak weight, seed, share of the average)
    v = {
        "base (current v4)": [(base, "huber", None, 1, 0)],
        "+gas/CO2": [(fuel, "huber", None, 1, 0)],
        "+neighbour prices": [(nb, "huber", None, 1, 0)],
        "+cross-border flows": [(flow, "huber", None, 1, 0)],
        "+all": [(allf, "huber", None, 1, 0)],
        "+all, L2 loss": [(allf, "regression", None, 1, 0)],
        "+all, evening x3 weight": [(allf, "huber", None, 3, 0)],
        "+all, huber+L2 ensemble": [(allf, "huber", None, 1, 0), (allf, "regression", None, 1, 1)],
        "base, huber+L2 ensemble": [(base, "huber", None, 1, 0), (base, "regression", None, 1, 1)],
    }
    return v


def walk_year(feats, groups, year):
    last = feats.price.last_valid_index().tz_convert(config.TZ).date()
    days = pd.date_range(f"{year}-01-01", min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last)),
                         freq="D", inclusive="left")
    vs = variants(groups)
    evening_cols = list(FEATURES) + groups["fuel"] + groups["nb"] + groups["flow"]
    preds = {name: [] for name in vs}
    preds["+all, separate evening model"] = []
    models = {}
    for i, day in enumerate(days):
        s, _ = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            models = {name: [fit(feats, s, *spec) for spec in specs] for name, specs in vs.items()}
            models["_evening"] = fit(feats, s, evening_cols, "huber", EVENING)
        s, e = model.day_bounds(day.date())
        rows = feats[(feats.index >= s) & (feats.index < e)]
        if rows[CORE_FEATURES].isna().any().any() or rows.price.isna().any() or len(rows) < 23:
            continue
        for name, specs in vs.items():
            pr = np.mean([m.predict(rows[sp[0]]) for m, sp in zip(models[name], specs)], axis=0)
            preds[name].append(pd.Series(rows.price_lag_24.to_numpy() + pr, index=rows.index))
        allp = preds["+all"][-1].copy()
        ev = rows.hour.isin(EVENING).to_numpy()
        allp[ev] = rows.price_lag_24.to_numpy()[ev] + models["_evening"].predict(rows[evening_cols][ev])
        preds["+all, separate evening model"].append(allp)
        if i % 60 == 0:
            print(f"  {day.date()}", flush=True)
    out = pd.DataFrame({k: pd.concat(v) for k, v in preds.items()})
    out["actual"] = feats.price.reindex(out.index)
    out["baseline (yesterday)"] = feats.price_lag_24.reindex(out.index)
    out["hour"] = feats.hour.reindex(out.index)
    return out


def cmd_year(year):
    hist, fuel = load()
    feats, groups = build_ext(hist, fuel)
    print("feature groups: " + "; ".join(f"{k}: {v}" for k, v in groups.items()), flush=True)
    t0 = time.time()
    out = walk_year(feats, groups, year)
    out.to_csv(f"rmse_{year}.csv", float_format="%.3f")
    print(f"{year}: {len(out)} hours in {(time.time() - t0) / 60:.1f} min")
    print(score_table(out, by=out.index.tz_convert(config.TZ).year))


# ---------------------------------------------------------------- report

def rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def score_table(p, by):
    models = [c for c in p.columns if c not in ("actual", "hour")]
    rows = []
    for key, g in p.groupby(by):
        med = g.actual.median()
        r = {"period": key, "hours": len(g), "median price": med}
        for m in models:
            r[m] = rmse(g[m] - g.actual)
        rows.append(r)
    t = pd.DataFrame(rows).set_index("period")
    return t


def md(t, pct_of=None):
    lines = ["| " + " | ".join([t.index.name or ""] + list(t.columns)) + " |", "|---" * (len(t.columns) + 1) + "|"]
    for k, r in t.iterrows():
        cells = []
        for c, v in r.items():
            if c == "hours":
                cells.append(f"{int(v)}")
            elif pct_of is not None and c not in ("median price",):
                cells.append(f"{v:.1f} ({100 * v / abs(r['median price']):.0f}%)")
            else:
                cells.append(f"{v:.1f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_report():
    files = sorted(Path(".").glob("rmse_[0-9]*.csv"))
    p = pd.concat([pd.read_csv(f, index_col=0) for f in files]).sort_index()
    p.index = pd.to_datetime(p.index, utc=True)
    local = p.index.tz_convert(config.TZ)
    out = ["# RMSE research: neighbour markets, gas/CO2, peak-focused training\n",
           f"Walk-forward, retrained every {RETRAIN_EVERY} days on the {WINDOW_DAYS // 365} years before, "
           f"recency half-life {config.HALF_LIFE_DAYS} days. Cells: RMSE in EUR/MWh (share of the period's "
           "median price). Target: below 10 %.\n"]
    models = [c for c in p.columns if c not in ("actual", "hour")]
    out.append("## Per year\n")
    out.append(md(score_table(p, local.year).rename_axis("year"), pct_of=True))
    tot = {"hours": len(p), "median price": p.actual.median(), **{m: rmse(p[m] - p.actual) for m in models}}
    out.append("\n**All years:** " + ", ".join(f"{m} {tot[m]:.2f}" for m in models)
               + f" (median price {tot['median price']:.1f})\n")
    recent = p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)]
    if len(recent):
        out.append("## 1 Aug 2026 – today (the period of the LinkedIn discussion)\n")
        out.append(md(score_table(recent, np.zeros(len(recent), int)).rename(index={0: "Aug–Nov 2026"}), pct_of=True))
    out.append("\n## Evening peak hours only (17–21 h), per year\n")
    ev = p[p.hour.isin(EVENING)]
    out.append(md(score_table(ev, ev.index.tz_convert(config.TZ).year).rename_axis("year"), pct_of=True))
    out.append("\n## Per month, last 12 months\n")
    last12 = p[local >= (local.max() - pd.DateOffset(months=12)).normalize()]
    l12 = last12.index.tz_convert(config.TZ)
    out.append(md(score_table(last12, l12.strftime("%Y-%m")).rename_axis("month"), pct_of=True))
    # Which share of the squared error comes from the worst 5 % of hours (best variant)?
    best = min(models, key=lambda m: tot[m])
    se = ((p[best] - p.actual) ** 2).sort_values(ascending=False)
    out.append(f"\nBest overall: **{best}**. Its worst 5 % of hours carry "
               f"{100 * se.iloc[:len(se) // 20].sum() / se.sum():.0f}% of the squared error.")
    # What RMSE would the best variant need, per year, to reach 10 %?
    Path("rmse_research.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        cmd_fetch()
    elif cmd == "year":
        cmd_year(int(sys.argv[2]))
    elif cmd == "report":
        cmd_report()
