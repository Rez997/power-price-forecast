"""Quantile regression: proper P10/P50/P90 models on all v6 inputs vs today's band.

Runs in GitHub Actions (.github/workflows/quantile-research.yml) on data from earlier runs
(as tools/window_research.py). Walk-forward over 2022 – today, retrained every 7 days,
the daily job's training settings (all history up to 2 years, recency half-life 90 days),
reference setting (v6 inputs, TSO wind/solar).

Today's band (pricefc/negative.py): separate small quantile models of the change vs.
yesterday on 12 supply/demand features. Tested here:

    mean        the point forecast (Huber+L2 ensemble, v6)
    band_now    today's P10/P90
    q10/q50/q90 LightGBM quantile regression of the change vs. yesterday on all v6 inputs
    blend       (mean + q50) / 2
    cqr         q10/q90 widened by conformal calibration: by how much the band missed in the
                last 60 days (prices known before the auction), so that 80 % land inside

Scores: RMSE of mean, q50 and blend; P10–P90 coverage (ideal 80 %) and width; pinball
loss for 0.1/0.5/0.9 (lower is better; for 0.5 it is half the MAE).

    run YEAR   -> q_YEAR.csv
    report     -> quantile_research.md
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
from pricefc import config, model, negative  # noqa: E402
from pricefc.features import CORE_FEATURES, FEATURES_V6, build  # noqa: E402
from backtest_early import _market, _read  # noqa: E402

TEST_START = "2022-01-01"
RETRAIN_EVERY = 7
WINDOW, HALF_LIFE = 730, 90
QS = {"q10": 0.1, "q50": 0.5, "q90": 0.9}


def _quantiles(feats, until):
    from pricefc.tuning import _lgbm, active_settings
    d = feats[(feats.index < until) & (feats.index >= until - pd.Timedelta(days=WINDOW))]
    d = d.dropna(subset=CORE_FEATURES + ["target"])
    w = model.recency_weights(d.index, until, HALF_LIFE)
    out = {}
    for name, a in QS.items():
        p = _lgbm(active_settings()["lgbm"])
        p.update(objective="quantile", alpha=a)
        m = LGBMRegressor(**p)
        m.fit(d[FEATURES_V6], d.target, sample_weight=w)
        out[name] = m
    return out


def cmd_run(year):
    hist = _read("history_long.csv")
    mk = (_market(), _read("fuel_long.csv", daily=True))
    nb = _read("entsoe_hourly.csv")
    nb = nb[[c for c in nb if c.endswith("_load_fc") or c.endswith("_res_fc")]]
    feats = build(hist, mk, nb)
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            mean_m = model.train(feats, s, half_life_days=HALF_LIFE, window_days=WINDOW, features=FEATURES_V6)
            band_m = negative.train(feats, s, half_life_days=HALF_LIFE, window_days=WINDOW)
            q_m = _quantiles(feats, s)
        try:
            p = model.predict_day(mean_m, feats, day.date())
        except ValueError:
            continue
        rows = feats.loc[p.index]
        b = negative.predict(band_m, feats, p.index)
        p["now_p10"], p["now_p90"] = b.price_p10, b.price_p90
        for name, m in q_m.items():
            p[name] = rows.price_lag_24 + m.predict(rows[FEATURES_V6])
        q = np.sort(p[list(QS)].to_numpy(), axis=1)  # keep quantiles ordered
        p["q10"], p["q50"], p["q90"] = q[:, 0], q[:, 1], q[:, 2]
        p["actual"] = hist.price.reindex(p.index)
        out.append(p)
        if i % 60 == 0:
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"q_{year}.csv")
    print(f"{year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min", flush=True)


def _pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def _stats(g, label):
    y, med = g.actual, g.actual.median()
    r = {"period": label, "hours": len(g), "median": med}
    for name, col in [("mean", g.forecast), ("q50", g.q50), ("blend", (g.forecast + g.q50) / 2)]:
        r[f"rmse_{name}"] = float(np.sqrt(((col - y) ** 2).mean()))
        r[f"pct_{name}"] = 100 * r[f"rmse_{name}"] / med
    r["mae_mean"], r["mae_q50"] = (g.forecast - y).abs().mean(), (g.q50 - y).abs().mean()
    for tag, lo, hi in [("now", g.now_p10, g.now_p90), ("new", g.q10, g.q90), ("cqr", g.c10, g.c90)]:
        r[f"cover_{tag}"] = 100 * ((y >= lo) & (y <= hi)).mean()
        r[f"below_p10_{tag}"] = 100 * (y < lo).mean()
        r[f"above_p90_{tag}"] = 100 * (y > hi).mean()
        r[f"width_{tag}"] = (hi - lo).mean()
        r[f"pin10_{tag}"], r[f"pin90_{tag}"] = _pinball(y, lo, 0.1), _pinball(y, hi, 0.9)
    r["pin50_mean"], r["pin50_q50"] = _pinball(y, g.forecast, 0.5), _pinball(y, g.q50, 0.5)
    return r


def cmd_report():
    p = pd.concat([pd.read_csv(f, index_col=0) for f in sorted(Path(".").glob("q_*.csv"))]).sort_index()
    p.index = pd.to_datetime(p.index, utc=True)
    local = p.index.tz_convert(config.TZ)
    # Conformalised quantile regression (split-conformal, rolling): for day D take the
    # misses of the last 60 days before D-1 (all those prices are known before D's auction).
    score = np.maximum(p.q10 - p.actual, p.actual - p.q90)
    day = pd.Series(pd.DatetimeIndex(local.tz_localize(None)).normalize(), index=p.index)
    adj = {}
    for d in day.unique():
        past = score[(day < d - pd.Timedelta(days=1)) & (day >= d - pd.Timedelta(days=61))]
        adj[d] = np.quantile(past, 0.8) if len(past) > 24 * 14 else 0.0
    a = day.map(adj).to_numpy()
    p["c10"], p["c90"] = p.q10 - a, p.q90 + a
    rows = [_stats(p, f"all ({local.min().date()} – {local.max().date()})")]
    rows += [_stats(g, str(y)) for y, g in p.groupby(local.year)]
    rows.append(_stats(p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)], "Aug–Dec 2026"))
    t = pd.DataFrame(rows)
    L = ["# Quantile regression vs today's band\n",
         f"Walk-forward from {TEST_START}, retrained every {RETRAIN_EVERY} days, window {WINDOW} days, "
         f"half-life {HALF_LIFE} days, v6 inputs (reference). Ideal P10–P90 coverage: 80 %.\n",
         "## Point forecast: RMSE (% of median)\n",
         "| period | hours | median | mean (production) | P50 | blend (mean+P50)/2 |", "|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.period} | {r.hours} | {r['median']:.1f} | {r.rmse_mean:.2f} ({r.pct_mean:.1f}%) | "
                 f"{r.rmse_q50:.2f} ({r.pct_q50:.1f}%) | {r.rmse_blend:.2f} ({r.pct_blend:.1f}%) |")
    L += ["\n## Band: coverage, misses, width, pinball loss\n",
          "| period | band | inside P10–P90 | below P10 | above P90 | mean width | pinball 0.1 | pinball 0.9 |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        for tag, label in [("now", "today (12 features)"), ("new", "quantile on v6"),
                           ("cqr", "quantile on v6 + conformal")]:
            L.append(f"| {r.period} | {label} | {r[f'cover_{tag}']:.0f}% | {r[f'below_p10_{tag}']:.0f}% | "
                     f"{r[f'above_p90_{tag}']:.0f}% | {r[f'width_{tag}']:.1f} | {r[f'pin10_{tag}']:.2f} | "
                     f"{r[f'pin90_{tag}']:.2f} |")
    L.append("\nCSV:\n```\n" + t.round(3).to_csv(index=False) + "```")
    Path("quantile_research.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(int(sys.argv[2]))
    else:
        cmd_report()
