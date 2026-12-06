"""Sharper P10/P90 band at the same coverage: which conformal calibration is narrowest?

Reuses the hourly walk-forward output of tools/quantile_research.py (artifacts q-2022 ..
q-2026 of run 46889233813: raw LightGBM quantiles q10/q50/q90 of the price, point forecast
and actual, 2022-01-01 – 2026-12-02). No model is refitted here; only the calibration
step changes, so the whole study takes a few minutes.

Today (model.Band): one constant correction a = 80 % quantile of the misses
max(q10 - y, y - q90) over the last 60 days, the same EUR/MWh added to every hour. A calm
night gets as much extra width as a scarce evening. Tested alternatives (all rolling, for
day D only days before D-1 are used, as in quantile_research.py):

    add          today: constant EUR/MWh on both sides
    add_asym     separate constants for the lower and upper side (10 % misses each)
    scaled       correction proportional to the raw band width (CQR-r):
                 score = miss / max(q90 - q10, floor)
    scaled_side  each side scaled by its own half-width (q50 - q10, q90 - q50)
    mixed        score = miss / (width + c): between constant and proportional
    *_hour       the same, but calibrated separately per block of hours (Mondrian)
    *_wN         calibration window N days instead of 60

Every method is tried at calibration levels 0.80 … 0.84 so that widths can be compared at
equal coverage. Score: coverage (ideal 80 %), mean width, interval (Winkler) score.

P25/P75 (a 50 % band, what probabilistic vendors often show): q50 ± k · side half-width,
k calibrated so that 50 % of hours land inside.

    python tools/band_research.py   (q_*.csv in the working directory) -> band_research.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pricefc import config  # noqa: E402

FLOOR = 5.0  # EUR/MWh: smallest width used as a scale (avoids dividing by ~0)
LEVELS = (0.80, 0.81, 0.82, 0.83, 0.84)
HOUR_BLOCKS = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]  # night, morning, midday, evening, late


def load() -> pd.DataFrame:
    p = pd.concat([pd.read_csv(f, index_col=0) for f in sorted(Path(".").glob("q_*.csv"))]).sort_index()
    p.index = pd.to_datetime(p.index, utc=True)
    p = p[~p.index.duplicated()]
    local = p.index.tz_convert(config.TZ)
    p["day"] = pd.DatetimeIndex(local.tz_localize(None)).normalize()
    p["hour"] = local.hour
    p["block"] = np.array(HOUR_BLOCKS)[p.hour]
    # mean |actual - q50| at the same local hour over days D-8 .. D-2 (known before D's auction)
    err = (p.actual - p.q50).abs()
    by_hour = pd.DataFrame({"day": p.day, "hour": p.hour, "err": err}).pivot_table(
        index="day", columns="hour", values="err")
    by_hour = by_hour.asfreq("D").shift(2).rolling(7, min_periods=3).mean()
    p["vol"] = [by_hour.at[d, h] if d in by_hour.index else np.nan for d, h in zip(p.day, p.hour)]
    p["vol"] = p.vol.fillna(p.vol.median())
    return p


def rolling_quantile(score, day, level, window=60, group=None):
    """For each row: `level`-quantile of `score` over rows of the window ending at D-2
    (and of the same group, if given). Rows of days with < 14 days of history get NaN."""
    days = np.sort(day.unique())
    out = np.full(len(score), np.nan)
    score = np.asarray(score, float)
    dayv = day.to_numpy()
    groups = [None] if group is None else np.unique(group)
    gv = None if group is None else np.asarray(group)
    for g in groups:
        sel = np.ones(len(score), bool) if g is None else gv == g
        s_g, d_g = score[sel], dayv[sel]
        idx_g = np.flatnonzero(sel)
        order = np.argsort(d_g, kind="stable")
        s_g, d_g, idx_g = s_g[order], d_g[order], idx_g[order]
        for d in days:
            lo = np.searchsorted(d_g, d - np.timedelta64(window + 1, "D"))
            hi = np.searchsorted(d_g, d - np.timedelta64(1, "D"))
            here = slice(np.searchsorted(d_g, d), np.searchsorted(d_g, d, side="right"))
            past = s_g[lo:hi]
            if len(past) >= 14 * 24 / (1 if g is None else len(groups)):
                out[idx_g[here]] = np.quantile(past, level)
    return out


def bands(p: pd.DataFrame, level: float) -> dict:
    y, q10, q50, q90 = p.actual.to_numpy(), p.q10.to_numpy(), p.q50.to_numpy(), p.q90.to_numpy()
    w = np.maximum(q90 - q10, FLOOR)
    dl, du = np.maximum(q50 - q10, FLOOR / 2), np.maximum(q90 - q50, FLOOR / 2)
    miss = np.maximum(q10 - y, y - q90)
    out = {}

    def rq(score, lev=level, **kw):
        return rolling_quantile(pd.Series(score), p.day.reset_index(drop=True), lev, **kw)

    a = rq(miss)
    out["add"] = (q10 - a, q90 + a)
    lev_side = 1 - (1 - level) / 2
    out["add_asym"] = (q10 - rq(q10 - y, lev_side), q90 + rq(y - q90, lev_side))
    k = rq(miss / w)
    out["scaled"] = (q10 - k * w, q90 + k * w)
    k = rq(np.maximum((q10 - y) / dl, (y - q90) / du))
    out["scaled_side"] = (q10 - k * dl, q90 + k * du)
    for c in (10, 25):
        k = rq(miss / (w + c))
        out[f"mixed{c}"] = (q10 - k * (w + c), q90 + k * (w + c))
    blocks = p.block.to_numpy()
    a = rq(miss, group=blocks)
    out["add_hour"] = (q10 - a, q90 + a)
    k = rq(miss / w, group=blocks)
    out["scaled_hour"] = (q10 - k * w, q90 + k * w)
    # Shortest 80 % interval: leave more of the misses on the long-tail side.
    for pl in (0.05, 0.07, 0.13, 0.15):
        pu = (1 - level) - pl
        out[f"split{int(pl * 100):02d}"] = (q10 - rq(q10 - y, 1 - pl), q90 + rq(y - q90, 1 - pu))
        k_l, k_u = rq((q10 - y) / w, 1 - pl), rq((y - q90) / w, 1 - pu)
        out[f"scaled_split{int(pl * 100):02d}"] = (q10 - k_l * w, q90 + k_u * w)
    # Recent realised error at the same hour (days D-8 .. D-2) as an extra scale.
    vol = np.maximum(p.vol.to_numpy(), FLOOR)
    k = rq(miss / vol)
    out["scaled_vol"] = (q10 - k * vol, q90 + k * vol)
    k = rq(miss / (w + vol))
    out["mixed_vol"] = (q10 - k * (w + vol), q90 + k * (w + vol))
    for win in (30, 120):
        a = rq(miss, window=win)
        out[f"add_w{win}"] = (q10 - a, q90 + a)
        k = rq(miss / w, window=win)
        out[f"scaled_w{win}"] = (q10 - k * w, q90 + k * w)
    return out


def score(y, lo, hi, alpha=0.2):
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    inside = (y >= lo) & (y <= hi)
    winkler = (hi - lo) + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {"cover": 100 * inside.mean(), "below": 100 * (y < lo).mean(), "above": 100 * (y > hi).mean(),
            "width": float(np.mean(hi - lo)), "median_width": float(np.median(hi - lo)),
            "winkler": float(np.mean(winkler))}


def main():
    p = load()
    local = p.index.tz_convert(config.TZ)
    periods = {"5y": np.ones(len(p), bool), "aug_dec_2026": local >= pd.Timestamp("2026-08-01", tz=config.TZ)}
    for yr in sorted(set(local.year)):
        periods[str(yr)] = local.year == yr
    rows = []
    cache = {}
    for lev in LEVELS:
        b = bands(p, lev)
        cache[lev] = b
        valid = np.all([~np.isnan(lo) for lo, _ in b.values()], axis=0)
        for name, (lo, hi) in b.items():
            for per, m in periods.items():
                mm = m & valid
                rows.append({"method": name, "level": lev, "period": per, "hours": int(mm.sum()),
                             **score(p.actual.to_numpy()[mm], lo[mm], hi[mm])})
        print(f"level {lev} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv("band_research.csv", index=False)

    ref = t[(t.method == "add") & (t.level == 0.80)].set_index("period")
    # Candidates: coverage >= today's in BOTH 5y and Aug–Dec 2026 (and >= 79.5 % in each).
    piv = t.pivot_table(index=["method", "level"], columns="period", values=["cover", "width", "winkler"])
    ok = ((piv[("cover", "5y")] >= ref.loc["5y", "cover"] - 1e-9)
          & (piv[("cover", "aug_dec_2026")] >= ref.loc["aug_dec_2026", "cover"] - 1e-9))
    cand = piv[ok].sort_values(("width", "5y"))
    best = cand.index[0] if len(cand) else ("add", 0.80)

    # P25/P75 from q50 and the side half-widths, calibrated to 50 %.
    y, q10, q50, q90 = p.actual.to_numpy(), p.q10.to_numpy(), p.q50.to_numpy(), p.q90.to_numpy()
    dl, du = np.maximum(q50 - q10, FLOOR / 2), np.maximum(q90 - q50, FLOOR / 2)
    sc = np.maximum((q50 - y) / dl, (y - q50) / du)
    k50 = rolling_quantile(pd.Series(sc), p.day.reset_index(drop=True), 0.5)
    p25, p75 = q50 - k50 * dl, q50 + k50 * du
    # Centered on the point forecast instead of q50
    f = p.forecast.to_numpy()
    sc_f = np.maximum((f - y) / dl, (y - f) / du)
    k50f = rolling_quantile(pd.Series(sc_f), p.day.reset_index(drop=True), 0.5)
    f25, f75 = f - k50f * dl, f + k50f * du
    lo_b, hi_b = cache[best[1]][best[0]]
    r50 = []
    for per, m in periods.items():
        mm = m & ~np.isnan(k50) & ~np.isnan(lo_b)
        r50.append({"period": per, **{f"q50_{k}": v for k, v in score(y[mm], p25[mm], p75[mm], 0.5).items()},
                    **{f"fc_{k}": v for k, v in score(y[mm], f25[mm], f75[mm], 0.5).items()},
                    "order_ok": 100 * np.mean((lo_b[mm] <= p25[mm] + 1e-9) & (p75[mm] <= hi_b[mm] + 1e-9))})
    r50 = pd.DataFrame(r50)

    L = ["# Sharper P10/P90 band at the same coverage\n",
         "Hourly walk-forward 2022-01-01 – 2026-12-02 (raw quantiles from run 46889233813), "
         "only the calibration step varies. Target coverage 80 %. Width in EUR/MWh.\n",
         f"Selected: **{best[0]} at level {best[1]:.2f}** (narrowest 5-year mean width with coverage "
         "at least today's in both the 5 years and Aug–Dec 2026).\n",
         "## Today vs selected, per period\n",
         "| period | hours | today: inside | today: width | today: Winkler | new: inside | new: width | new: Winkler | width change |",
         "|---|---|---|---|---|---|---|---|---|"]
    new = t[(t.method == best[0]) & (t.level == best[1])].set_index("period")
    for per in periods:
        a, b = ref.loc[per], new.loc[per]
        L.append(f"| {per} | {int(a.hours)} | {a.cover:.1f}% | {a.width:.1f} | {a.winkler:.1f} | "
                 f"{b.cover:.1f}% | {b.width:.1f} | {b.winkler:.1f} | {100 * (b.width / a.width - 1):+.1f}% |")
    L += ["\n## All methods at level 0.80 (5 years | Aug–Dec 2026)\n",
          "| method | inside 5y | width 5y | Winkler 5y | inside Aug–Dec | width Aug–Dec | Winkler Aug–Dec |",
          "|---|---|---|---|---|---|---|"]
    for name in cache[0.80]:
        a = t[(t.method == name) & (t.level == 0.80)].set_index("period")
        L.append(f"| {name} | {a.loc['5y', 'cover']:.1f}% | {a.loc['5y', 'width']:.1f} | {a.loc['5y', 'winkler']:.1f} | "
                 f"{a.loc['aug_dec_2026', 'cover']:.1f}% | {a.loc['aug_dec_2026', 'width']:.1f} | "
                 f"{a.loc['aug_dec_2026', 'winkler']:.1f} |")
    L += ["\n## Candidates holding today's coverage in both periods (narrowest first)\n",
          "| method | level | inside 5y | width 5y | inside Aug–Dec | width Aug–Dec |", "|---|---|---|---|---|---|"]
    for (name, lev), r in cand.head(15).iterrows():
        L.append(f"| {name} | {lev:.2f} | {r[('cover', '5y')]:.1f}% | {r[('width', '5y')]:.1f} | "
                 f"{r[('cover', 'aug_dec_2026')]:.1f}% | {r[('width', 'aug_dec_2026')]:.1f} |")
    L += ["\n## P25/P75 (50 % band)\n",
          "| period | around q50: inside | width | around forecast: inside | width | inside selected P10–P90 |",
          "|---|---|---|---|---|---|"]
    for _, r in r50.iterrows():
        L.append(f"| {r.period} | {r.q50_cover:.1f}% | {r.q50_width:.1f} | {r.fc_cover:.1f}% | {r.fc_width:.1f} | {r.order_ok:.1f}% |")
    L.append("\nFull table: band_research.csv")
    Path("band_research.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
