"""Better weather inputs for the pre-auction (early) forecast: walk-forward test.

Runs in GitHub Actions (.github/workflows/weather-research.yml): Open-Meteo and SMARD are
not reachable from everywhere.

The early forecast maps Open-Meteo weather to Germany's wind/solar (the TSO day-ahead
forecasts it stands in for) and feeds that to the price model. Today it uses one weather
model (Open-Meteo "best match") at 10 onshore, 3 offshore and 8 solar points, every point
a separate input. This tests what 7C Solarparken describes doing:

    A  current       as in production
    B  multi         3 weather models (ICON, ECMWF IFS, GFS), 24 land + 4 offshore points
                     weighted by installed capacity, wind speed turned into a power-curve
                     share, per-zone and national averages, the models' mean and spread
    C  zones         B, but the mapping is fitted per TSO zone (50Hertz, Amprion, TenneT,
                     TransnetBW) against SMARD's zone forecasts and summed
    D  zones_extra   C plus price-model inputs: temperature (heating demand) and
                     must-run/storage levels (biomass, hydro, pumped storage, lignite;
                     SMARD actual generation of D-2)

Every variant is scored with two kinds of weather for day D:
    archive  Open-Meteo historical-forecast archive (2022 on; forecasts only hours ahead,
             a bit optimistic)
    d1       the model run one day before each hour (previous-runs API, from ~2024):
             about what a forecast made late morning on D-1 sees

Price model: v5 features, retrained weekly on the 3 years before (as tools/backtest_early.py).
Generation is also scored directly: mapped wind/solar vs the TSO forecast and vs actual.

    fetch cur_archive | cur_d1 | new_<archive|d1>_<model> | smard
    year Y VARIANT     walk forward over year Y -> pred_Y_V.csv, gen_Y_V.csv
    report             -> weather_research.md
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import backtest_early as be  # noqa: E402
from pricefc import config, data, market, model, smard, weather  # noqa: E402
from pricefc.features import FEATURES, build  # noqa: E402

TEST_START = "2022-01-01"
WINDOW_DAYS = 3 * 365
RETRAIN_EVERY = 7
ARCHIVE_START = pd.Timestamp("2021-06-01", tz="UTC")
PREVIOUS_START = pd.Timestamp("2024-02-01", tz="UTC")
MODELS = ["icon_seamless", "ecmwf_ifs025", "gfs_seamless"]
ZONES = ["50Hertz", "Amprion", "TenneT", "TransnetBW"]
VARIANTS = ["current", "multi", "zones", "zones_extra"]
SOURCES = ["archive", "d1"]

# (lat, lon, zone, onshore wind GW, solar GW): rough installed capacity per area (MaStR, 2025)
LAND = [
    (53.6, 7.6, "TenneT", 4.5, 1.0), (52.8, 8.5, "TenneT", 4.0, 2.0),
    (52.4, 10.2, "TenneT", 3.0, 2.0), (53.3, 9.8, "TenneT", 2.0, 1.2),
    (54.5, 9.2, "TenneT", 5.0, 0.8), (54.0, 10.3, "TenneT", 2.5, 1.2),
    (51.0, 9.5, "TenneT", 1.5, 1.5), (49.8, 10.5, "TenneT", 1.5, 6.0),
    (48.5, 12.3, "TenneT", 0.4, 8.0), (48.1, 11.5, "TenneT", 0.2, 5.0),
    (53.8, 12.5, "50Hertz", 3.0, 2.0), (53.0, 13.0, "50Hertz", 4.0, 2.0),
    (52.0, 13.5, "50Hertz", 4.0, 4.0), (52.0, 11.5, "50Hertz", 5.0, 3.5),
    (51.0, 11.0, "50Hertz", 2.0, 2.5), (51.1, 13.2, "50Hertz", 1.4, 3.5),
    (51.9, 7.6, "Amprion", 3.0, 3.0), (51.4, 8.5, "Amprion", 3.0, 2.5),
    (51.0, 6.6, "Amprion", 1.5, 3.0), (49.8, 7.5, "Amprion", 4.0, 3.0),
    (49.4, 6.9, "Amprion", 0.5, 0.8), (48.4, 10.6, "Amprion", 0.3, 3.0),
    (48.8, 9.3, "TransnetBW", 1.0, 5.0), (48.0, 8.5, "TransnetBW", 0.8, 4.0),
]
# (lat, lon, zone, offshore GW)
OFFSHORE = [(54.0, 6.6, "TenneT", 4.5), (54.4, 6.2, "TenneT", 2.0),
            (55.0, 7.3, "TenneT", 1.5), (54.6, 13.7, "50Hertz", 1.2)]
LAND_VARS = ["wind_speed_100m", "shortwave_radiation", "cloud_cover", "temperature_2m"]

# SMARD: zone TSO forecasts (targets of the zone mapping) and Germany's actual generation
ZONE_SERIES = {"wind_on": 123, "wind_off": 3791, "solar": 125}
ACTUAL_SERIES = {"act_wind_on": 4067, "act_wind_off": 1225, "act_solar": 4068,
                 "act_biomass": 4066, "act_hydro": 1226, "act_pumped": 4070, "act_lignite": 1223}
MUSTRUN = ["act_biomass", "act_hydro", "act_pumped", "act_lignite"]
EXTRA_FEATURES = ["temp", "d_temp", "hdd_day", "d_hdd_day"] + \
    [f"{c}_{k}" for c in MUSTRUN for k in ("lag48", "d2_mean", "d2_vs_week")]


def _read(path, daily=False):
    d = pd.read_csv(path, index_col=0, parse_dates=daily)
    if not daily:
        d.index = pd.to_datetime(d.index, utc=True)
    return d


def _end():
    return pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)


# ---------------------------------------------------------------- fetch

def _om(url, sites, variables, suffix, extra):
    j = weather._get(url, {"latitude": ",".join(str(s[0]) for s in sites),
                           "longitude": ",".join(str(s[1]) for s in sites),
                           "hourly": ",".join(v + suffix for v in variables),
                           "timezone": "UTC", **extra})
    j = j if isinstance(j, list) else [j]
    cols = {}
    for k, loc in enumerate(j):
        t = pd.to_datetime(loc["hourly"]["time"], utc=True)
        for v in variables:
            cols[f"{v}_{k}"] = pd.Series(loc["hourly"].get(v + suffix), index=t, dtype=float)
    return pd.DataFrame(cols)


def fetch_new(which, wmodel):
    url, suffix, start, step = (weather.ARCHIVE_URL, "", ARCHIVE_START, 120) if which == "archive" \
        else (be.PREVIOUS_URL, "_previous_day1", PREVIOUS_START, 60)
    frames, cur, end = [], start, _end()
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=step), end)
        extra = {"models": wmodel, "start_date": cur.strftime("%Y-%m-%d"), "end_date": nxt.strftime("%Y-%m-%d")}
        for attempt in range(3):
            try:
                land = _om(url, LAND, LAND_VARS, suffix, extra).add_prefix("L_")
                off = _om(url, OFFSHORE, ["wind_speed_100m"], suffix, extra).add_prefix("O_")
                frames.append(pd.concat([land, off], axis=1))
                break
            except Exception as e:  # noqa: BLE001 - rate limit, or a model may not cover the period
                print(f"  {wmodel} {which} {cur.date()} try {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(90)
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(30)  # Open-Meteo's free limit is ~600 weighted calls a minute
    df = pd.concat(frames) if frames else pd.DataFrame()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "time"
    df.to_csv(f"w2_{which}_{wmodel}.csv", float_format="%.1f")
    be._coverage(f"{wmodel} {which}", df) if len(df) else print(f"{wmodel} {which}: no data")


def fetch_smard():
    import requests
    session = requests.Session()
    since = pd.Timestamp("2018-10-01", tz="UTC")
    ms = int(since.timestamp() * 1000)
    cols = {}
    for name, fid in ZONE_SERIES.items():
        for z in ZONES:
            s = smard._fetch_resolution(fid, z, "hour", ms, session)
            q = smard._fetch_resolution(fid, z, "quarterhour", int(smard.QUARTERHOUR_FROM.timestamp() * 1000), session)
            cols[f"{name}_{z}"] = s.combine_first(smard.quarters_to_hours(q, "sum"))
            print(f"  {name} {z}: {len(cols[f'{name}_{z}'])} hours", flush=True)
    for name, fid in ACTUAL_SERIES.items():
        s = smard._fetch_resolution(fid, "DE", "hour", ms, session)
        q = smard._fetch_resolution(fid, "DE", "quarterhour", int(smard.QUARTERHOUR_FROM.timestamp() * 1000), session)
        cols[name] = s.combine_first(smard.quarters_to_hours(q, "sum"))
        print(f"  {name}: {len(cols[name])} hours", flush=True)
    df = pd.DataFrame(cols)
    df.index.name = "time"
    df.to_csv("smard_extra.csv", float_format="%.1f")


# ---------------------------------------------------------------- weather -> inputs

def _power(ws_kmh: pd.DataFrame) -> pd.DataFrame:
    """Share of rated power from 100 m wind speed: cubic from 3 to 12 m/s, cut-out at 25."""
    v = ws_kmh / 3.6
    p = ((v ** 3 - 27) / (12 ** 3 - 27)).clip(0, 1)
    return p.where(v < 25, 0).where(v.notna())


def _wavg(df, cols, weights):
    w = pd.Series(weights, index=cols, dtype=float)
    x = df[cols]
    ok = x.notna()
    return (x.fillna(0) * w).sum(axis=1) / (ok * w).sum(axis=1).replace(0, np.nan)


def aggregate(raw: dict) -> pd.DataFrame:
    """Raw per-point weather of each model -> weighted inputs: '<model>|<kind>|<zone>'."""
    out = {}
    for m, df in raw.items():
        if df.empty:
            continue
        on = _power(df[[f"L_wind_speed_100m_{k}" for k in range(len(LAND))]])
        on.columns = range(len(LAND))
        off = _power(df[[f"O_wind_speed_100m_{k}" for k in range(len(OFFSHORE))]])
        off.columns = range(len(OFFSHORE))
        rad = df[[f"L_shortwave_radiation_{k}" for k in range(len(LAND))]].set_axis(range(len(LAND)), axis=1)
        cloud = df[[f"L_cloud_cover_{k}" for k in range(len(LAND))]].set_axis(range(len(LAND)), axis=1)
        temp = df[[f"L_temperature_2m_{k}" for k in range(len(LAND))]].set_axis(range(len(LAND)), axis=1)
        for z in ZONES + ["DE"]:
            idx = [k for k, s in enumerate(LAND) if z in ("DE", s[2])]
            out[f"{m}|wind|{z}"] = _wavg(on, idx, [LAND[k][3] for k in idx])
            out[f"{m}|rad|{z}"] = _wavg(rad, idx, [LAND[k][4] for k in idx])
            out[f"{m}|cloud|{z}"] = _wavg(cloud, idx, [LAND[k][4] for k in idx])
            # Temperature weighted like solar (a rough stand-in for where people live)
            out[f"{m}|temp|{z}"] = _wavg(temp, idx, [LAND[k][4] for k in idx])
            oidx = [k for k, s in enumerate(OFFSHORE) if z in ("DE", s[2])]
            if oidx:
                out[f"{m}|off|{z}"] = _wavg(off, oidx, [OFFSHORE[k][3] for k in oidx])
    a = pd.DataFrame(out)
    models = sorted({c.split("|")[0] for c in a})
    for kind in ["wind", "rad", "cloud", "temp", "off"]:
        for z in ZONES + ["DE"]:
            cols = [f"{m}|{kind}|{z}" for m in models if f"{m}|{kind}|{z}" in a]
            if not cols:
                continue
            a[f"ens|{kind}|{z}"] = a[cols].mean(axis=1)
            if kind in ("wind", "rad", "off"):
                a[f"spr|{kind}|{z}"] = a[cols].std(axis=1).where(a[cols].notna().sum(axis=1) >= 2)
    return a


def _design(a: pd.DataFrame) -> pd.DataFrame:
    X = a.copy()
    local = X.index.tz_convert(config.TZ)
    X["hour"] = local.hour
    X["doy"] = local.day_of_year
    return X


KIND = {"wind_on": ["wind"], "wind_off": ["off"], "solar": ["rad", "cloud"]}


def _cols(X, target, zone):
    """Inputs for a target in one zone ('DE' = national mapping fed with every zone)."""
    cols = [c for c in X if "|" in c and c.split("|")[1] in KIND[target]
            and (zone == "DE" or c.split("|")[2] in (zone, "DE"))]
    return cols + (["hour", "doy"] if target == "solar" else ["doy"])


class NewMapping:
    """Weighted multi-model inputs -> wind_on / wind_off / solar; national or per zone."""

    def __init__(self, a, hist, zonal, until, per_zone):
        X = _design(a)
        self.per_zone, self.models = per_zone, {}
        for target in weather.TARGETS:
            parts = [z for z in ZONES if f"{target}_{z}" in zonal and zonal[f"{target}_{z}"].abs().sum() > 0] \
                if per_zone else ["DE"]
            for z in parts:
                y = (hist[target] if z == "DE" else zonal[f"{target}_{z}"]).reindex(X.index)
                cols = _cols(X, target, z)
                key = f"ens|{KIND[target][0]}|{z}"
                if key not in X:
                    continue
                mask = y.notna() & X[key].notna() & (X.index < until)
                m = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
                m.fit(X.loc[mask, cols], y[mask])
                self.models[(target, z)] = (m, cols, key)

    def apply(self, a) -> pd.DataFrame:
        X = _design(a)
        out = pd.DataFrame(index=X.index)
        for target in weather.TARGETS:
            parts = [(z, v) for (t, z), v in self.models.items() if t == target]
            total = pd.Series(0.0, index=X.index)
            for z, (m, cols, key) in parts:
                pred = pd.Series(np.nan, index=X.index)
                ok = X[key].notna()
                if ok.any():
                    pred[ok] = m.predict(X.loc[ok, cols])
                total = total + pred.clip(lower=0)
            out[target] = total
        return out


# ---------------------------------------------------------------- extra price inputs

def extra_inputs(temp: pd.Series, act: pd.DataFrame, index) -> pd.DataFrame:
    """Temperature of D (forecast) and must-run/storage levels of D-2 (SMARD actuals)."""
    f = pd.DataFrame(index=index)
    t = temp.reindex(index)
    f["temp"] = t
    f["d_temp"] = t - t.shift(24)
    local = pd.DatetimeIndex(index.tz_convert(config.TZ).tz_localize(None)).normalize()
    hdd = (15 - t).clip(lower=0).groupby(local).transform("mean")
    f["hdd_day"] = hdd
    f["d_hdd_day"] = hdd - hdd.shift(24)
    for c in MUSTRUN:
        s = act[c].reindex(index) if c in act else pd.Series(np.nan, index=index)
        f[f"{c}_lag48"] = s.shift(48)
        daymean = s.groupby(local).transform("mean").shift(48)
        f[f"{c}_d2_mean"] = daymean
        f[f"{c}_d2_vs_week"] = daymean - s.rolling(168, min_periods=100).mean().shift(48)
    return f


# ---------------------------------------------------------------- walk forward

def _inputs():
    hist = data.with_archive(data.load_history(), "history")
    hourly, daily = market.load()
    mk = (data.with_archive(hourly, "market"), data.with_archive(daily, "fuel", daily=True))
    return hist, mk


def _load_weather(variant):
    if variant == "current":
        return {s: _read(f"w_{s}.csv") for s in SOURCES if Path(f"w_{s}.csv").exists()}
    out = {}
    for s in SOURCES:
        raw = {m: _read(f"w2_{s}_{m}.csv") for m in MODELS if Path(f"w2_{s}_{m}.csv").exists()}
        raw = {m: d for m, d in raw.items() if len(d)}
        if raw:
            out[s] = aggregate(raw)
    return out


def cmd_year(year: int, variant: str):
    hist, mk = _inputs()
    w = _load_weather(variant)
    extra = _read("smard_extra.csv")
    zonal = extra[[c for c in extra if c.split("_")[-1] in ZONES]]
    act = extra[[c for c in extra if c.startswith("act_")]]
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    if os.environ.get("DAYS_LIMIT"):  # quick local check
        days = days[-int(os.environ["DAYS_LIMIT"]):]
    use_extra = variant == "zones_extra"
    feats_list = FEATURES + (EXTRA_FEATURES if use_extra else [])
    preds, gens, t0 = [], [], time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            if variant == "current":
                mapping = be.Mapping(w["archive"], hist, s)
            else:
                mapping = NewMapping(w["archive"], hist, zonal, s, per_zone=variant != "multi")
            alt = hist.copy()
            gen = mapping.apply(w["archive"])
            for c in weather.TARGETS:
                alt[c] = gen[c].reindex(alt.index)
            feats_e = build(alt, mk)
            if use_extra:
                temp_hist = w["archive"]["ens|temp|DE"]
                feats_e = feats_e.join(extra_inputs(temp_hist, act, feats_e.index))
            fit = model.train(feats_e, s, window_days=WINDOW_DAYS, features=feats_list)
        hours = pd.date_range(s, e, freq="h", inclusive="left")
        window = alt[(alt.index >= s - pd.Timedelta(days=10)) & (alt.index < e)].copy()
        for src in SOURCES:
            if src not in w:
                continue
            gen = mapping.apply(w[src].reindex(hours))
            if gen.isna().any().any():
                continue
            v = window.copy()
            for c in weather.TARGETS:
                v.loc[hours, c] = gen[c].to_numpy()
            f = build(v, mk)
            if use_extra:
                temp = w["archive"]["ens|temp|DE"].copy()
                temp = temp[temp.index < s].combine_first(w[src]["ens|temp|DE"].reindex(hours))
                f = f.join(extra_inputs(temp, act, f.index))
            try:
                p = model.predict_day(fit, f, day.date())
            except ValueError:
                continue
            p["variant"], p["source"] = variant, src
            preds.append(p)
            g = gen.copy()
            g["source"] = src
            gens.append(g)
        if i % 30 == 0:
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    p = pd.concat(preds).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"pred_{year}_{variant}.csv", float_format="%.2f")
    g = pd.concat(gens)
    g.index.name = "time"
    g.to_csv(f"gen_{year}_{variant}.csv", float_format="%.1f")
    print(f"{year} {variant}: {len(p)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report

def _rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def _price_table(p, by=None):
    rows = []
    groups = [("all", p)] if by is None else list(p.groupby(by))
    for key, g in groups:
        for v in VARIANTS:
            gv = g[g.variant == v]
            if len(gv):
                r = _rmse(gv.forecast - gv.actual)
                rows.append(f"| {key} | {v} | {len(gv)} | {r:.2f} | {100 * r / gv.actual.median():.1f}% | "
                            f"{(gv.forecast - gv.actual).abs().mean():.2f} |")
    return "\n".join(["| period | variant | hours | RMSE | % of median | MAE |", "|---|---|---|---|---|---|"] + rows)


def _common(p):
    n = p.groupby(level=0).variant.nunique()
    return p[p.index.isin(n[n == p.variant.nunique()].index)]


def _gen_table(g, hist, extra):
    rows = []
    for v in VARIANTS:
        gv = g[g.variant == v]
        if not len(gv):
            continue
        for t in weather.TARGETS:
            tso = hist[t].reindex(gv.index)
            act = extra[f"act_{t}"].reindex(gv.index) if f"act_{t}" in extra else pd.Series(np.nan, index=gv.index)
            ok = tso.notna() & act.notna()
            x, tso, act = gv[t][ok], tso[ok], act[ok]
            rows.append(f"| {v} | {t} | {(x - tso).abs().mean():.0f} | {100 * (x - tso).abs().sum() / tso.sum():.1f}% | "
                        f"{(x - act).abs().mean():.0f} | {100 * (x - act).abs().sum() / act.sum():.1f}% | "
                        f"{100 * (tso - act).abs().sum() / act.sum():.1f}% |")
    return "\n".join(["| variant | target | MAE vs TSO [MW] | % of TSO | MAE vs actual [MW] | % of actual | TSO's own % vs actual |",
                      "|---|---|---|---|---|---|---|"] + rows)


def cmd_report():
    p = pd.concat([_read(f) for f in sorted(Path(".").glob("pred_*_*.csv"))]).sort_index()
    g = pd.concat([_read(f).assign(variant=f.stem.split("_", 2)[2]) for f in sorted(Path(".").glob("gen_*_*.csv"))])
    hist, _ = _inputs()
    extra = _read("smard_extra.csv") if Path("smard_extra.csv").exists() else pd.DataFrame()
    out = ["# Better weather inputs for the early forecast (walk-forward)\n",
           "See tools/weather_research.py for the variants. RMSE/MAE in EUR/MWh, "
           "'% of median' = RMSE / median price of the same hours. Each comparison uses only the "
           "hours every variant has.\n"]
    for src in SOURCES:
        ps = _common(p[p.source == src])
        if not len(ps):
            out.append(f"\nNo predictions with {src} weather.")
            continue
        local = ps.index.tz_convert(config.TZ)
        out += [f"\n## Price, {src} weather ({ps.index.min().date()} – {ps.index.max().date()})\n", _price_table(ps),
                "\n### Per year\n", _price_table(ps, local.year)]
        rec = ps[ps.index >= pd.Timestamp("2026-08-01", tz=config.TZ)]
        if len(rec):
            out += ["\n### 1 Aug 2026 – end\n", _price_table(rec)]
        gs = g[g.source == src]
        gs = gs[gs.index.isin(ps.index)]
        if len(gs) and len(extra):
            out += [f"\n## Wind/solar from weather vs TSO forecast and actual, {src} weather\n", _gen_table(gs, hist, extra)]
            dec = gs[(gs.index >= pd.Timestamp("2026-12-07", tz=config.TZ)) & (gs.index < pd.Timestamp("2026-12-10", tz=config.TZ))]
            if len(dec):
                rows = ["| variant | target | forecast vs actual (energy) |", "|---|---|---|"]
                for v in VARIANTS:
                    dv = dec[dec.variant == v]
                    for t in weather.TARGETS:
                        a = extra[f"act_{t}"].reindex(dv.index)
                        if len(dv) and a.notna().all():
                            rows.append(f"| {v} | {t} | {100 * (dv[t].sum() - a.sum()) / a.sum():+.1f}% |")
                out += ["\n### 7–9 Dec 2026\n", "\n".join(rows)]
    text = "\n".join(out)
    Path("weather_research.md").write_text(text)
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        part = sys.argv[2]
        if part == "smard":
            fetch_smard()
        elif part.startswith("cur_"):
            be.fetch_weather(part[4:])
        else:
            _, which, wmodel = part.split("_", 2)
            fetch_new(which, wmodel)
    elif cmd == "year":
        cmd_year(int(sys.argv[2]), sys.argv[3])
    elif cmd == "report":
        cmd_report()
