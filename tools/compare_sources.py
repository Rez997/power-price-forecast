"""Compare data sources for the German day-ahead price model.

Sources: SMARD (current), Energy-Charts (Fraunhofer ISE), aWATTar (prices),
Open-Meteo (weather forecasts as a stand-in for TSO wind/solar forecasts).
ENTSO-E needs a token (ENTSOE_TOKEN env var); it is checked only if one is set.

Prints a Markdown report. Run: python tools/compare_sources.py
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import backtest, config, data, smard  # noqa: E402

TZ = config.TZ
NOW = pd.Timestamp.now(tz="UTC")
TODAY = NOW.tz_convert(TZ).normalize()
D1 = TODAY + pd.Timedelta(days=1)   # tomorrow (local)
D2 = TODAY + pd.Timedelta(days=2)
CMP_START = TODAY - pd.Timedelta(days=60)
S = requests.Session()
S.headers["User-Agent"] = "power-price-forecast-research"
OUT = []


def say(line=""):
    print(line, flush=True)
    OUT.append(line)


def get(url, params=None, retries=3):
    for i in range(retries):
        try:
            r = S.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(3 * (i + 1))


def hourly(s: pd.Series, how="mean") -> pd.Series:
    s = s.dropna().sort_index()
    if s.empty:
        return s
    g = s.groupby(s.index.floor("h"))
    return g.mean() if how == "mean" else g.mean()  # MW-like series: mean of quarters


def coverage(s: pd.Series, day: pd.Timestamp) -> str:
    start, end = day.tz_convert("UTC"), (day + pd.Timedelta(days=1)).tz_convert("UTC")
    n = s[(s.index >= start) & (s.index < end)].dropna().index.floor("h").nunique()
    return f"{n}/24"


# ---------------------------------------------------------------- SMARD
def smard_all():
    since = CMP_START - pd.Timedelta(days=1)
    df = smard.fetch_all(since)
    return df


# ---------------------------------------------------------------- Energy-Charts
EC = "https://api.energy-charts.info"


def ec_series(path, params, value_key):
    j = get(f"{EC}/{path}", params)
    t = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
    return pd.Series(j[value_key], index=t, dtype=float)


def ec_all():
    start = CMP_START.strftime("%Y-%m-%d")
    end = (D2 + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out, notes = {}, []
    try:
        out["price"] = hourly(ec_series("price", {"bzn": "DE-LU", "start": start, "end": end}, "price"))
    except Exception as e:
        notes.append(f"price: {e}")
    for name, ptype in [("wind_on", "wind_onshore"), ("wind_off", "wind_offshore"),
                        ("solar", "solar"), ("load", "load")]:
        try:
            j = get(f"{EC}/public_power_forecast", {
                "country": "de", "production_type": ptype, "forecast_type": "day-ahead",
                "start": start, "end": end})
            t = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
            vals = j.get("forecast_values")
            out[name] = hourly(pd.Series(vals, index=t, dtype=float))  # MW
        except Exception as e:
            notes.append(f"{ptype}: {str(e)[:150]}")
    return pd.DataFrame(out), notes


# ---------------------------------------------------------------- aWATTar
def awattar_price():
    start = int(CMP_START.timestamp() * 1000)
    end = int((D2 + pd.Timedelta(days=1)).timestamp() * 1000)
    j = get("https://api.awattar.de/v1/marketdata", {"start": start, "end": end})
    rows = j["data"]
    s = pd.Series({pd.Timestamp(r["start_timestamp"], unit="ms", tz="UTC"): r["marketprice"]
                   for r in rows}, dtype=float)
    return hourly(s)


# ---------------------------------------------------------------- Open-Meteo
WIND_SITES = [(53.5, 8.0), (54.3, 9.5), (53.0, 11.5), (52.3, 12.8), (51.5, 10.5),
              (52.5, 7.5), (50.5, 8.0), (48.8, 10.5), (53.8, 13.5), (51.8, 14.2)]
OFFSHORE_SITES = [(54.5, 6.5), (54.9, 13.8), (54.2, 7.2)]
SOLAR_SITES = [(48.5, 10.0), (49.5, 9.0), (51.0, 7.0), (52.0, 10.0), (51.5, 13.0),
               (48.2, 12.0), (50.0, 11.5), (53.0, 9.0)]


def om_fetch(base, sites, variables, extra):
    lat = ",".join(str(a) for a, _ in sites)
    lon = ",".join(str(b) for _, b in sites)
    j = get(base, {"latitude": lat, "longitude": lon, "hourly": ",".join(variables),
                   "timezone": "UTC", **extra})
    if isinstance(j, dict):
        j = [j]
    cols = {}
    for k, loc in enumerate(j):
        t = pd.to_datetime(loc["hourly"]["time"], utc=True)
        for v in variables:
            cols[f"{v}_{k}"] = pd.Series(loc["hourly"][v], index=t, dtype=float)
    return pd.DataFrame(cols)


def om_weather(start, end, historical=True):
    if historical:
        base = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        extra = {"start_date": start, "end_date": end}
    else:
        base = "https://api.open-meteo.com/v1/forecast"
        extra = {"forecast_days": 3, "past_days": 2}
    parts = [
        om_fetch(base, WIND_SITES, ["wind_speed_100m"], extra).add_prefix("on_"),
        om_fetch(base, OFFSHORE_SITES, ["wind_speed_100m"], extra).add_prefix("off_"),
        om_fetch(base, SOLAR_SITES, ["shortwave_radiation", "cloud_cover"], extra).add_prefix("sol_"),
    ]
    return pd.concat(parts, axis=1)


def om_historical_chunked(start: pd.Timestamp, end: pd.Timestamp):
    frames, cur = [], start
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=180), end)
        frames.append(om_weather(cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    w = pd.concat(frames)
    return w[~w.index.duplicated()].sort_index()


def weather_to_generation(weather, history, fit_until):
    """Map Open-Meteo weather to MWh per hour with a model fitted only before `fit_until`."""
    from lightgbm import LGBMRegressor
    local = weather.index.tz_convert(TZ)
    X = weather.copy()
    X["hour"] = local.hour
    X["doy"] = local.day_of_year
    groups = {"wind_on": [c for c in X if c.startswith("on_")],
              "wind_off": [c for c in X if c.startswith("off_")],
              "solar": [c for c in X if c.startswith("sol_")] + ["hour", "doy"]}
    out = pd.DataFrame(index=X.index)
    for target, cols in groups.items():
        y = history[target].reindex(X.index)
        mask = (X.index < fit_until) & y.notna() & X[cols].notna().all(axis=1)
        m = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
        m.fit(X.loc[mask, cols], y[mask])
        ok = X[cols].notna().all(axis=1)
        out.loc[ok, target] = m.predict(X.loc[ok, cols])
    if "solar" in out:
        out["solar"] = out["solar"].clip(lower=0)
    return out


# ---------------------------------------------------------------- comparisons
def compare(a: pd.Series, b: pd.Series, label: str):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    j = j[(j.index >= CMP_START.tz_convert("UTC")) & (j.index < TODAY.tz_convert("UTC"))]
    if j.empty:
        say(f"| {label} | – | – | – | no overlap |")
        return
    mae = (j.a - j.b).abs().mean()
    scale = j.a.abs().mean()
    corr = j.a.corr(j.b)
    say(f"| {label} | {len(j)} | {mae:,.2f} ({100 * mae / scale:.1f}%) | {corr:.3f} | max diff {(j.a - j.b).abs().max():,.1f} |")


def main():
    say(f"# Data source comparison\n\nRun at {NOW.tz_convert(TZ):%Y-%m-%d %H:%M %Z}. "
        f"Tomorrow = {D1.date()}, day after = {D2.date()}. Comparison window: last 60 days.\n")

    results = {}
    for name, fn in [("SMARD", smard_all), ("Energy-Charts", ec_all), ("aWATTar", awattar_price)]:
        t0 = time.time()
        try:
            results[name] = fn()
            say(f"- {name}: OK ({time.time() - t0:.0f}s)")
        except Exception as e:
            say(f"- {name}: FAILED {type(e).__name__}: {str(e)[:200]}")
    ec_notes = []
    if "Energy-Charts" in results:
        results["Energy-Charts"], ec_notes = results["Energy-Charts"]
        for n in ec_notes:
            say(f"  - Energy-Charts issue: {n}")
    try:
        om_now = om_weather(None, None, historical=False)
        say(f"- Open-Meteo forecast API: OK, data until {om_now.index.max()}")
    except Exception as e:
        om_now = None
        say(f"- Open-Meteo forecast API: FAILED {e}")
    say(f"- ENTSO-E: {'token set' if os.environ.get('ENTSOE_TOKEN') else 'skipped (needs a free API token)'}")

    # Availability now
    say("\n## What is available right now for tomorrow / the day after\n")
    say("| Source | Series | tomorrow | day after | last value (Berlin) |")
    say("|---|---|---|---|---|")
    for src in ["SMARD", "Energy-Charts"]:
        df = results.get(src)
        if df is None:
            continue
        for c in [c for c in ["price", "wind_on", "wind_off", "solar", "load"] if c in df]:
            s = df[c].dropna()
            last = s.index.max().tz_convert(TZ).strftime("%m-%d %H:%M") if len(s) else "–"
            say(f"| {src} | {c} | {coverage(s, D1)} | {coverage(s, D2)} | {last} |")
    if "aWATTar" in results:
        s = results["aWATTar"]
        say(f"| aWATTar | price | {coverage(s, D1)} | {coverage(s, D2)} | "
            f"{s.index.max().tz_convert(TZ):%m-%d %H:%M} |")
    if om_now is not None:
        s = om_now.iloc[:, 0]
        say(f"| Open-Meteo | weather | {coverage(s, D1)} | {coverage(s, D2)} | "
            f"{s.dropna().index.max().tz_convert(TZ):%m-%d %H:%M} |")

    # Agreement
    say("\n## Agreement with SMARD over the last 60 days (hourly)\n")
    say("| Series | hours | MAE (rel.) | corr | note |")
    say("|---|---|---|---|---|")
    sm = results.get("SMARD")
    if sm is not None:
        if "aWATTar" in results:
            compare(sm.price, results["aWATTar"], "price: aWATTar vs SMARD [€/MWh]")
        ec = results.get("Energy-Charts")
        if ec is not None:
            if "price" in ec:
                compare(sm.price, ec.price, "price: Energy-Charts vs SMARD [€/MWh]")
            for c in ["wind_on", "wind_off", "solar", "load"]:
                if c in ec:
                    # SMARD: MWh per hour == average MW; Energy-Charts: MW
                    compare(sm[c], ec[c], f"{c} DA forecast: Energy-Charts vs SMARD [MW]")

    # Open-Meteo as a pre-auction substitute: backtest the price model with it
    say("\n## Can Open-Meteo replace the TSO wind/solar forecasts? (walk-forward backtest)\n")
    try:
        hist = data.load_history()
        if sm is not None:
            hist = data.merge(hist, sm)
        t0 = time.time()
        weather = om_historical_chunked(pd.Timestamp("2024-11-01", tz="UTC"),
                                        TODAY.tz_convert("UTC") - pd.Timedelta(days=1))
        say(f"Fetched {len(weather)} hours of archived Open-Meteo forecasts ({time.time() - t0:.0f}s).\n")
        bt_start, bt_end = "2026-08-01", str(TODAY.date())
        fit_until = pd.Timestamp(bt_start, tz=TZ).tz_convert("UTC")
        gen = weather_to_generation(weather, hist, fit_until)
        say("Weather → generation mapping, quality on the backtest period (vs SMARD TSO forecast):\n")
        say("| Series | hours | MAE (rel.) | corr | note |")
        say("|---|---|---|---|---|")
        for c in ["wind_on", "wind_off", "solar"]:
            j = pd.concat([hist[c], gen[c]], axis=1, keys=["a", "b"]).dropna()
            j = j[j.index >= fit_until]
            mae = (j.a - j.b).abs().mean()
            say(f"| {c} | {len(j)} | {mae:,.0f} ({100 * mae / j.a.abs().mean():.1f}%) | {j.a.corr(j.b):.3f} | |")
        alt = hist.copy()
        for c in ["wind_on", "wind_off", "solar"]:
            alt[c] = gen[c].reindex(alt.index)
        say("\n| Inputs | period | MAE model | MAE baseline |")
        say("|---|---|---|---|")
        for label, h in [("SMARD TSO forecasts (after auction)", hist),
                         ("Open-Meteo weather (before auction)", alt)]:
            p = backtest.walk_forward(h, bt_start, bt_end)
            sc = backtest.score(p)
            say(f"| {label} | {bt_start} → {bt_end} ({sc['hours']} h) | {sc['mae_model']} | {sc['mae_baseline']} |")
    except Exception:
        say("FAILED:\n```\n" + traceback.format_exc()[-1500:] + "\n```")

    Path("source_report.md").write_text("\n".join(OUT))


if __name__ == "__main__":
    main()
