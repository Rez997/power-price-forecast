"""Walk-forward replay of the daily forecast (point + P10/P90 band) to learn its daily error.

Produces the training table for pricefc/rmse_risk.py: one row per day with what the
forecast looked like (level, band width, wind, evening peak, ...) and how big its RMSE
turned out to be. Retrains every RETRAIN_EVERY days (production retrains daily; ~1 min
per retrain, so daily over 5 years is too slow), with production settings and v5 inputs.

    python tools/rmse_risk_backtest.py run 2022-01-01 2026-12-04 OUTDIR
    python tools/rmse_risk_backtest.py table OUTDIR   -> data/rmse_risk_days.csv
    python tools/rmse_risk_backtest.py report         -> docs/rmse_risk.md

evaluate: walk-forward over the table, month by month from 2023: the error model is fitted
only on days before the month and predicts each day of it. How well does it rank risky days?
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pricefc import data, entsoe, market, model  # noqa: E402
from pricefc.features import build  # noqa: E402

RETRAIN_EVERY = 14
COLS = ["wind_on", "wind_off", "solar", "load", "residual_load"]


def _feats():
    h = data.with_archive(data.load_history(), "history")
    hourly, daily = market.load()
    mk = (data.with_archive(hourly, "market"), data.with_archive(daily, "fuel", daily=True))
    return build(h, mk, data.with_archive(entsoe.load(), "entsoe"))


def run(start, end, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = _feats()
    days = pd.date_range(start, end, freq="D", inclusive="left")
    for i in range(0, len(days), RETRAIN_EVERY):
        chunk = days[i:i + RETRAIN_EVERY]
        path = out_dir / f"{chunk[0].date()}.csv"
        if path.exists():
            continue
        s, _ = model.day_bounds(chunk[0].date())
        fitted, band = model.train(feats, s), model.train_band(feats, s)
        parts = []
        for day in chunk:
            try:
                p = model.predict_day(fitted, feats, day.date())
            except ValueError:
                continue
            rows = feats.loc[p.index]
            p["price_p10"], p["price_p90"] = band.predict(rows)
            for c in COLS:
                p[c + "_mw"] = rows[c].to_numpy()
            p["day"] = day.date().isoformat()
            parts.append(p)
        if parts:
            pd.concat(parts).to_csv(path)
            print(f"{chunk[0].date()}: {len(parts)} days", flush=True)


def table(out_dir):
    from pricefc import rmse_risk
    hourly = pd.concat(pd.read_csv(p, index_col=0) for p in sorted(Path(out_dir).glob("*.csv")))
    rows = []
    for day, f in hourly.groupby("day"):
        f = f.dropna(subset=["actual"])
        if len(f) < 23:
            continue
        r = rmse_risk.day_features(f.rename(columns={"wind_on_mw": "wind_on_mw"}))
        r.update(date=day, rmse_pct=rmse_risk.rmse_pct(f.forecast, f.actual))
        rows.append(r)
    t = pd.DataFrame(rows).set_index("date").sort_index()
    t["source"] = "backtest"
    t.round(4).to_csv(rmse_risk.TABLE_FILE)
    print(f"{len(t)} days -> {rmse_risk.TABLE_FILE}")


def walk(t, features=None, start="2023-01-01"):
    from pricefc import rmse_risk
    if features:
        rmse_risk.FEATURES, old = features, rmse_risk.FEATURES
    try:
        out = []
        for m in pd.period_range(start, t.index.max(), freq="M"):
            test = t[(t.index >= str(m.start_time.date())) & (t.index <= str(m.end_time.date()))]
            if not len(test):
                continue
            fitted = rmse_risk.Model(t[t.index < str(m.start_time.date())])
            p = pd.DataFrame([fitted.predict(r) for r in test[rmse_risk.FEATURES].to_dict("records")],
                             index=test.index)
            out.append(p.assign(actual=test.rmse_pct))
        return pd.concat(out)
    finally:
        if features:
            rmse_risk.FEATURES = old


def scores(p, col="expected"):
    a, e = p.actual, p[col]
    top = e >= e.quantile(0.8)
    real_top = a >= a.quantile(0.8)
    calm = e <= e.quantile(0.2)
    return {
        "days": len(p),
        "spearman": a.corr(e, method="spearman"),
        "top20_hit": (top & real_top).sum() / top.sum(),
        "top20_mean": a[top].mean(), "bottom20_mean": a[calm].mean(), "all_mean": a.mean(),
        "over20_caught": (top & (a > 20)).sum() / max((a > 20).sum(), 1),
        "inside": ((a >= p.low) & (a <= p.high)).mean() if "low" in p else np.nan,
        "median_abs_ratio": np.exp(np.abs(np.log(a.clip(lower=0.5) / e)).median()),
    }


def evaluate():
    from pricefc import rmse_risk
    t = pd.read_csv(rmse_risk.TABLE_FILE, dtype={"date": str}).set_index("date")
    t["lag_rmse"] = t.rmse_pct.shift(1)
    base = walk(t)
    variants = {"model (production)": base,
                "+ yesterday's RMSE": walk(t, rmse_risk.FEATURES + ["lag_rmse"])}
    test = t.loc[base.index]
    naive = {
        "band width only": test.band_rel,
        "yesterday's volatility only": test.yday_spread_rel,
        "yesterday's RMSE (persistence)": test.rmse_pct.shift(1).fillna(test.rmse_pct.median()),
        "same for every day (median)": pd.Series(np.nan, index=test.index),
    }
    rows = {k: scores(v) for k, v in variants.items()}
    for k, v in naive.items():
        rows[k] = scores(pd.DataFrame({"actual": test.rmse_pct, "expected": v}))
        if "RMSE" not in k:  # not an estimate in % of the price: only its ranking counts
            rows[k]["median_abs_ratio"] = np.nan
    res = pd.DataFrame(rows).T
    yearly = pd.DataFrame({y: scores(g) for y, g in base.groupby(base.index.str[:4])}).T
    imp = rmse_risk.Model(t)
    gain = pd.Series(imp.m.booster_.feature_importance("gain"), index=rmse_risk.FEATURES)
    print(res.round(3).to_string())
    print(yearly.round(3).to_string())
    return res, yearly, (gain / gain.sum()).sort_values(ascending=False), base


def report():
    from pricefc import rmse_risk
    res, yearly, gain, base = evaluate()
    names = {"spearman": "rank corr.", "top20_hit": "top-20 % hit", "top20_mean": "actual RMSE % on flagged-riskiest 20 %",
             "bottom20_mean": "on calmest 20 %", "all_mean": "all days", "over20_caught": "days > 20 % caught",
             "inside": "inside 80 % range", "median_abs_ratio": "typical miss (×)"}
    fmt = lambda df: df.rename(columns=names).round(2).to_markdown()
    text = f"""# Expected RMSE: how well does it rank risky days?

Walk-forward test of `pricefc/rmse_risk.py`. Days: a replay of the forecast (point + P10/P90
band, production settings, v5 inputs, retrained every {RETRAIN_EVERY} days) from 2022-01-01
(`tools/rmse_risk_backtest.py`). RMSE % = daily RMSE / the day's median price (floored at
{rmse_risk.MEDIAN_FLOOR:.0f} EUR/MWh). Each month from 2023 on is predicted by an error model fitted
only on the days before it.

How to read it: *rank corr.* (Spearman) 0 = no skill, 1 = perfect order. *Top-20 % hit*: of
the 20 % of days the model calls riskiest, the share that were really among the 20 % worst
(0.20 = guessing). *Days > 20 % caught*: share of days with RMSE above 20 % that were in the
flagged 20 %. *Typical miss*: median factor between expected and actual (1.5 = off by 50 %).

## Model vs simple rules

{fmt(res)}

## Model by year

{fmt(yearly)}

## What drives it (share of gain)

{(gain.round(3).to_frame("gain")).to_markdown()}
"""
    out = ROOT / "docs" / "rmse_risk.md"
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    {"run": lambda: run(*sys.argv[2:5]), "table": lambda: table(sys.argv[2]),
     "evaluate": evaluate, "report": report}[sys.argv[1]]()
