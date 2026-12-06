"""Build the data files behind the results dashboard (forecast vs actual, errors, backtest).

Writes JSON row files to dashboard/data/ (or the folder given as the first argument):

  hourly.json          every hour of every day a forecast was sent: forecast, P10/P90,
                       actual, naive baseline, risk flags, wind/solar (forecast + actual)
  daily.json           one row per sent day: MAE/RMSE vs baseline, RMSE % of median,
                       expected RMSE % (made only from days before it), band coverage
  backtest_years.json  10-year walk-forward table (docs/backtest_10y.md)
  backtest_early.json  pre-auction version per year (docs/backtest_10y.md)
  monthly_replay.json  median daily RMSE % per month, walk-forward replay 2022 on
                       (data/rmse_risk_days.csv)

Run:  python tools/build_dashboard.py [out_dir]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pricefc import config, rmse_risk  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dashboard" / "data"


def _r(x, d=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def _write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rows]
    (OUT / name).write_text(json.dumps(clean, separators=(",", ":")))
    print(f"{name}: {len(rows)} rows")


def history() -> pd.DataFrame:
    h = pd.read_csv(config.HISTORY_FILE)
    h.index = pd.to_datetime(h.time, utc=True)
    return h


def sent_files() -> dict:
    out = {}
    for day in (config.FORECAST_DIR / "telegram_sent.txt").read_text().split():
        for folder, kind in ((config.EARLY_DIR, "pre-auction"), (config.FORECAST_DIR, "post-auction")):
            p = folder / f"{day}.csv"
            if p.exists():
                out[day] = (p, kind)
                break
    return out


def build_hourly_daily(h: pd.DataFrame):
    hourly, daily = [], []
    table = pd.read_csv(rmse_risk.TABLE_FILE, dtype={"date": str}).set_index("date")
    live_rows = {}
    for day, (path, kind) in sorted(sent_files().items()):
        f = pd.read_csv(path)
        t = pd.to_datetime(f.time, utc=True)
        a = h.reindex(t)
        actual = a.price.to_numpy(float)
        known = np.isfinite(actual).all()
        for i, r in f.iterrows():
            hourly.append({
                "date": day, "hour": int(str(r.time)[11:13]), "time": str(r.time)[:16],
                "forecast": _r(r.forecast), "p10": _r(r.price_p10), "p90": _r(r.price_p90),
                "actual": _r(actual[i]), "baseline": _r(r.baseline),
                "p_negative": _r(r.get("p_negative", np.nan), 3),
                "p_zero": _r(r.get("p_zero", np.nan), 3),
                "wind_fc_gw": _r((r.wind_on_mw + r.wind_off_mw) / 1000),
                "solar_fc_gw": _r(r.solar_mw / 1000),
                "wind_actual_gw": _r((a.wind_on.iloc[i] + a.wind_off.iloc[i]) / 1000),
                "solar_actual_gw": _r(a.solar.iloc[i] / 1000),
                "load_fc_gw": _r(r.load_mw / 1000),
            })
        row = {"date": day, "forecast_type": kind, "model": str(f["model"].iloc[0]) if "model" in f else None,
               "generated_at": str(f.generated_at.iloc[0]), "scored": bool(known)}
        feats = rmse_risk.day_features(f)
        # Expected RMSE, from an error model fitted only on days before this one.
        prior = pd.concat([table[table.index < day],
                           pd.DataFrame.from_dict(live_rows, orient="index")])
        prior = prior[~prior.index.duplicated(keep="last")].sort_index()
        try:
            exp = rmse_risk.Model(prior).predict(feats)
        except Exception as e:  # noqa: BLE001
            print(f"{day}: no expected RMSE ({e})")
            exp = {"expected": np.nan, "low": np.nan, "high": np.nan}
        row.update(expected_rmse_pct=_r(exp["expected"], 1), expected_low=_r(exp["low"], 1),
                   expected_high=_r(exp["high"], 1),
                   forecast_mean=_r(f.forecast.mean(), 1), wind_fc_mean_gw=_r(feats["wind_share"] * f.load_mw.mean() / 1000, 1))
        if known:
            fc, base = f.forecast.to_numpy(float), f.baseline.to_numpy(float)
            mae, mae_b = np.abs(fc - actual).mean(), np.abs(base - actual).mean()
            rmse = np.sqrt(((fc - actual) ** 2).mean())
            rp = rmse_risk.rmse_pct(fc, actual)
            inside = ((actual >= f.price_p10) & (actual <= f.price_p90)).mean()
            row.update(actual_mean=_r(actual.mean(), 1), actual_median=_r(np.median(actual), 1),
                       actual_min=_r(actual.min(), 1), actual_max=_r(actual.max(), 1),
                       mae=_r(mae, 1), mae_baseline=_r(mae_b, 1),
                       improvement_pct=_r(100 * (1 - mae / mae_b), 0),
                       rmse=_r(rmse, 1), rmse_baseline=_r(np.sqrt(((base - actual) ** 2).mean()), 1),
                       rmse_pct=_r(rp, 1), inside_band_pct=_r(100 * inside, 0),
                       wind_actual_mean_gw=_r((a.wind_on + a.wind_off).mean() / 1000, 1),
                       negative_hours=int((actual < 0).sum()),
                       flagged_negative=int((f.get("p_negative", pd.Series(0, index=f.index)) >= 0.5).sum()))
            live_rows[day] = {**feats, "rmse_pct": rp, "source": "live"}
        daily.append(row)
    return hourly, daily


def md_table(text: str, header_start: str) -> pd.DataFrame:
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(header_start))
    head = [c.strip() for c in lines[i].strip("|").split("|")]
    rows = []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        rows.append([c.strip() for c in l.strip("|").split("|")])
    return pd.DataFrame(rows, columns=head)


def _num(s):
    return float(str(s).rstrip("%")) if str(s) not in ("", "nan") else None


def build_backtest():
    text = (ROOT / "docs" / "backtest_10y.md").read_text()
    main = md_table(text, "| year | hours | mean price | MAE model | MAE baseline | better than baseline | neg hours")
    years = []
    for _, r in main.iterrows():
        years.append({"year": int(r.year), "hours": int(r.hours), "mean_price": _num(r["mean price"]),
                      "mae_model": _num(r["MAE model"]), "mae_baseline": _num(r["MAE baseline"]),
                      "improvement_pct": _num(r["better than baseline"]), "negative_hours": int(r["neg hours"]),
                      "negative_caught_pct": _num(r["caught (p≥0.5)"]), "negative_precision_pct": _num(r["precision"]),
                      "negative_auc": _num(r["AUC"]), "inside_band_pct": _num(r["inside p10–p90"])})
    early_start = text.index("## Early version")
    early = md_table(text[early_start:], "| year | hours | mean price | MAE model")
    early_rows = [{"year": int(r.year), "mae_model": _num(r["MAE model"]), "mae_baseline": _num(r["MAE baseline"]),
                   "improvement_pct": _num(r["better than baseline"])} for _, r in early.iterrows()]
    m = re.search(r"\*\*All years \((\d+) hours\):\*\* MAE model ([\d.]+), baseline ([\d.]+) \((\d+)% better\)", text)
    summary = [{"hours": int(m.group(1)), "mae_model": float(m.group(2)), "mae_baseline": float(m.group(3)),
                "improvement_pct": float(m.group(4)), "first_year": years[0]["year"], "last_year": years[-1]["year"]}]
    return years, early_rows, summary


def build_monthly():
    t = pd.read_csv(rmse_risk.TABLE_FILE, dtype={"date": str})
    t["month"] = t.date.str[:7]
    g = t.groupby("month")
    out = []
    this_month = pd.Timestamp.today().strftime("%Y-%m")
    for month, d in g:
        if month >= this_month or len(d) < 25:  # complete months only
            continue
        out.append({"month": month, "days": int(len(d)), "median_rmse_pct": _r(d.rmse_pct.median(), 1),
                    "share_days_under_10_pct": _r(100 * (d.rmse_pct <= 10).mean(), 0),
                    "mean_price": _r(d.level.mean(), 1)})
    return out


def main():
    h = history()
    hourly, daily = build_hourly_daily(h)
    years, early, summary = build_backtest()
    _write("hourly.json", hourly)
    _write("daily.json", daily)
    _write("backtest_years.json", years)
    _write("backtest_early.json", early)
    _write("backtest_summary.json", summary)
    _write("monthly_replay.json", build_monthly())


if __name__ == "__main__":
    main()
