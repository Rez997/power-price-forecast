"""Sharper raw quantile models: does a better-regularised model give a narrower P10/P90
band once it is calibrated to the same coverage?

tools/band_research.py showed that changing only the calibration step does not narrow the
band (today's constant correction is already the narrowest at equal coverage). The raw
LightGBM quantiles cover only ~62 % before calibration: they overfit the training data,
so the calibration has to add a lot. This study refits the quantile models in other ways:

    base   today: quantile 0.1/0.9, production settings (all history, half-life 365 days,
           800 trees, lr 0.03, 31 leaves, min 50 rows per leaf)
    reg    smaller, more regularised trees: 15 leaves, min 300 rows per leaf, 70 % of the
           features and 80 % of the rows per tree, L2 10
    inner  production settings at 0.2/0.8, widened by calibration instead
    bag    average of 3 `reg` models with different seeds (rows 70 %)
    reg_q25/q50/q75   `reg` at 0.25/0.5/0.75, for a P25/P50/P75 output

Walk-forward 2022 – today, retrained every 7 days, v6 inputs (same data as
quantile_research.py). Calibration and scoring: band_research.py functions.

    run YEAR   -> bm_YEAR.csv
    report     -> band_model_research.md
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
from pricefc import config, model  # noqa: E402
from pricefc.features import CORE_FEATURES, FEATURES_V6, build  # noqa: E402
from backtest_early import _market, _read  # noqa: E402
from band_research import rolling_quantile, score, FLOOR  # noqa: E402

TEST_START = "2022-01-01"
RETRAIN_EVERY = 7
BASE = {k: v for k, v in config.LGBM_PARAMS.items() if k not in ("objective", "alpha")}
REG = dict(BASE, num_leaves=15, min_child_samples=300, colsample_bytree=0.7,
           subsample=0.8, subsample_freq=1, reg_lambda=10)
VARIANTS = {  # name -> list of (params, alpha) whose predictions are averaged per alpha
    "base": [(BASE, 0.1), (BASE, 0.9)],
    "reg": [(REG, 0.1), (REG, 0.9)],
    "inner": [(BASE, 0.2), (BASE, 0.8)],
    "bag": [(dict(REG, subsample=0.7, random_state=s), a) for s in (1, 2, 3) for a in (0.1, 0.9)],
    "reg_mid": [(REG, 0.25), (REG, 0.5), (REG, 0.75)],
}


def _fit(feats, until):
    d = feats[feats.index < until].dropna(subset=CORE_FEATURES + ["target"])
    w = model.recency_weights(d.index, until, config.HALF_LIFE_DAYS)
    out = {}
    for name, specs in VARIANTS.items():
        out[name] = []
        for params, a in specs:
            m = LGBMRegressor(**dict(params, objective="quantile", alpha=a, verbose=-1))
            m.fit(d[FEATURES_V6], d.target, sample_weight=w)
            out[name].append((a, m))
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
    out, t0, fitted = [], time.time(), None
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            fitted = _fit(feats, s)
        rows = feats[(feats.index >= s) & (feats.index < e)]
        if not len(rows) or rows[CORE_FEATURES].isna().any().any():
            continue
        p = pd.DataFrame(index=rows.index)
        base = rows.price_lag_24.to_numpy()
        for name, ms in fitted.items():
            by_a = {}
            for a, m in ms:
                by_a.setdefault(a, []).append(m.predict(rows[FEATURES_V6]))
            q = np.sort(np.array([base + np.mean(by_a[a], axis=0) for a in sorted(by_a)]), axis=0)
            for a, col in zip(sorted(by_a), q):
                p[f"{name}_{int(round(a * 100)):02d}"] = col
        p["actual"] = hist.price.reindex(p.index)
        out.append(p)
        if i % 60 == 0:
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"bm_{year}.csv")
    print(f"{year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min", flush=True)


def _calibrate(p, lo, hi, level, how):
    y = p.actual.to_numpy()
    miss = np.maximum(lo - y, y - hi)
    w = np.maximum(hi - lo, FLOOR)
    day = p.day.reset_index(drop=True)
    if how == "add":
        a = rolling_quantile(pd.Series(miss), day, level)
        return lo - a, hi + a
    c = 0 if how == "scaled" else 25
    k = rolling_quantile(pd.Series(miss / (w + c)), day, level)
    return lo - k * (w + c), hi + k * (w + c)


def cmd_report():
    p = pd.concat([pd.read_csv(f, index_col=0) for f in sorted(Path(".").glob("bm_*.csv"))]).sort_index()
    p.index = pd.to_datetime(p.index, utc=True)
    p = p[~p.index.duplicated()]
    local = p.index.tz_convert(config.TZ)
    p["day"] = pd.DatetimeIndex(local.tz_localize(None)).normalize()
    periods = {"5y": np.ones(len(p), bool), "Aug–Dec 2026": local >= pd.Timestamp("2026-08-01", tz=config.TZ)}
    for yr in sorted(set(local.year)):
        periods[str(yr)] = local.year == yr
    y = p.actual.to_numpy()
    rows, res = [], {}
    pairs = {"base": ("base_10", "base_90"), "reg": ("reg_10", "reg_90"),
             "inner": ("inner_20", "inner_80"), "bag": ("bag_10", "bag_90")}
    for name, (a, b) in pairs.items():
        raw_lo, raw_hi = p[a].to_numpy(), p[b].to_numpy()
        for how in ("add", "scaled", "mixed25"):
            for lev in (0.80, 0.81, 0.82, 0.83):
                lo, hi = _calibrate(p, raw_lo, raw_hi, lev, how)
                res[(name, how, lev)] = (lo, hi)
                ok = ~np.isnan(lo)
                for per, m in periods.items():
                    mm = m & ok
                    rows.append({"model": name, "calib": how, "level": lev, "period": per,
                                 **score(y[mm], lo[mm], hi[mm])})
        ok = np.ones(len(p), bool)
        for per, m in periods.items():
            rows.append({"model": name, "calib": "raw", "level": 0, "period": per,
                         **score(y[m], raw_lo[m], raw_hi[m])})
    t = pd.DataFrame(rows)
    t.to_csv("band_model_research.csv", index=False)
    ref = t[(t.model == "base") & (t.calib == "add") & (t.level == 0.80)].set_index("period")
    piv = t[t.calib != "raw"].pivot_table(index=["model", "calib", "level"], columns="period",
                                          values=["cover", "width", "winkler"])
    ok = (piv[("cover", "5y")] >= ref.loc["5y", "cover"]) & \
         (piv[("cover", "Aug–Dec 2026")] >= ref.loc["Aug–Dec 2026", "cover"])
    cand = piv[ok].sort_values(("width", "5y"))
    best = cand.index[0]
    new = t[(t.model == best[0]) & (t.calib == best[1]) & (t.level == best[2])].set_index("period")

    # P25/P75 from the reg_mid models, calibrated to 50 % around q50 (side half-widths)
    q25, q50, q75 = p.reg_mid_25.to_numpy(), p.reg_mid_50.to_numpy(), p.reg_mid_75.to_numpy()
    dl, du = np.maximum(q50 - q25, FLOOR / 2), np.maximum(q75 - q50, FLOOR / 2)
    k = rolling_quantile(pd.Series(np.maximum((q50 - y) / dl, (y - q50) / du)), p.day.reset_index(drop=True), 0.5)
    c25, c75 = q50 - k * dl, q50 + k * du
    blo, bhi = res[best]

    L = ["# Sharper quantile models: P10/P90 width at equal coverage\n",
         f"Walk-forward {TEST_START} – {local.max().date()}, retrained every {RETRAIN_EVERY} days, "
         "production training settings, v6 inputs. Width in EUR/MWh; Winkler = interval score (lower is better).\n",
         f"Selected: **{best[0]} + {best[1]} calibration at level {best[2]:.2f}** — narrowest 5-year width "
         "with coverage at least today's in both the 5 years and Aug–Dec 2026.\n",
         "## Today vs selected\n",
         "| period | today: inside | today: width | today: Winkler | new: inside | new: width | new: Winkler | width change |",
         "|---|---|---|---|---|---|---|---|"]
    for per in periods:
        a, b = ref.loc[per], new.loc[per]
        L.append(f"| {per} | {a.cover:.1f}% | {a.width:.1f} | {a.winkler:.1f} | {b.cover:.1f}% | {b.width:.1f} | "
                 f"{b.winkler:.1f} | {100 * (b.width / a.width - 1):+.1f}% |")
    L += ["\n## Every model × calibration at level 0.80\n",
          "| model | calibration | inside 5y | width 5y | Winkler 5y | inside Aug–Dec | width Aug–Dec | Winkler Aug–Dec |",
          "|---|---|---|---|---|---|---|---|"]
    for (mname, how), g in t[(t.level == 0.80) | (t.calib == "raw")].groupby(["model", "calib"], sort=False):
        g = g.set_index("period")
        L.append(f"| {mname} | {how} | {g.loc['5y', 'cover']:.1f}% | {g.loc['5y', 'width']:.1f} | "
                 f"{g.loc['5y', 'winkler']:.1f} | {g.loc['Aug–Dec 2026', 'cover']:.1f}% | "
                 f"{g.loc['Aug–Dec 2026', 'width']:.1f} | {g.loc['Aug–Dec 2026', 'winkler']:.1f} |")
    L += ["\n## Candidates holding today's coverage in both periods (narrowest first)\n",
          "| model | calibration | level | inside 5y | width 5y | inside Aug–Dec | width Aug–Dec |",
          "|---|---|---|---|---|---|---|"]
    for (mname, how, lev), r in cand.head(12).iterrows():
        L.append(f"| {mname} | {how} | {lev:.2f} | {r[('cover', '5y')]:.1f}% | {r[('width', '5y')]:.1f} | "
                 f"{r[('cover', 'Aug–Dec 2026')]:.1f}% | {r[('width', 'Aug–Dec 2026')]:.1f} |")
    L += ["\n## P25/P50/P75 (reg models, 50 % band calibrated around P50)\n",
          "| period | inside P25–P75 | width | below P50 | P50 MAE | P25–P75 inside selected P10–P90 |",
          "|---|---|---|---|---|---|"]
    for per, m in periods.items():
        mm = m & ~np.isnan(k) & ~np.isnan(blo)
        s = score(y[mm], c25[mm], c75[mm], 0.5)
        L.append(f"| {per} | {s['cover']:.1f}% | {s['width']:.1f} | {100 * np.mean(y[mm] < q50[mm]):.1f}% | "
                 f"{np.mean(np.abs(y[mm] - q50[mm])):.1f} | "
                 f"{100 * np.mean((blo[mm] <= c25[mm]) & (c75[mm] <= bhi[mm])):.1f}% |")
    L.append("\nFull table: band_model_research.csv")
    Path("band_model_research.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(int(sys.argv[2]))
    else:
        cmd_report()
