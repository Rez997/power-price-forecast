"""Hard-days research: do days with little wind and sun need their own model?

Idea (reza, 2026-12-16): over the last years some months had much less wind and sun, which
made prices harder to forecast. Separate those "hard" periods and let the model learn them
on their own, so it is more accurate on them. A month is only known afterwards; what is
known before the auction is the day: the day-ahead wind + solar forecast for D compared
with load. So a day is "hard" when its forecast renewable share (wind + solar / load, daily
mean) is in the lowest 20 % of the past 365 days.

Walk-forward 1 Jan 2022 – last price day, retrained every 7 days on data before each week,
production settings and inputs (Huber + L2 ensemble, half-life 365, v6 inputs incl.
scarcity), reference setting (SMARD day-ahead wind/solar/load).

    main         production model
    dayfeat      main + day-level inputs: renewable share of the day, its rank in the past
                 year, hard-day flag
    sep_x        a separate model trained only on hard days (with dayfeat inputs); on hard
                 days: main + x * (sep - main), x = 0.5 / 1
    weight_3     dayfeat model trained with hard days weighted x3, used on hard days

    run YEAR     -> hard_YEAR.csv
    report       -> hard_days_research.md

Data: the Early backtest run's data-* artifacts and the ENTSO-E research run's entsoe
artifact (same as spike research), live files in data/ on top.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pricefc import config, model  # noqa: E402
from pricefc.features import CORE_FEATURES, FEATURES_V6, build  # noqa: E402
from spike_research import load_inputs  # noqa: E402

TEST_START = "2022-01-01"
RETRAIN_EVERY = 7
HARD_Q = 0.20
HARD_WEIGHT = 3.0
DAY_FEATURES = ["re_share_day", "re_share_rank", "hard_day"]


def add_day_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Day-level renewable share from day-ahead forecasts, ranked against the past year."""
    df = df.copy()
    local_day = df.index.tz_convert(config.TZ).normalize()
    share = (df.wind_on + df.wind_off + df.solar) / df.load
    daily = share.groupby(local_day).mean()
    past = daily.shift(1).rolling(365, min_periods=120)
    q = past.quantile(HARD_Q)
    # rank of today's share among the past 365 days (0 = lowest)
    vals = daily.to_numpy()
    r = np.full(len(vals), np.nan)
    for i in range(120, len(vals)):
        w = vals[max(0, i - 365):i]
        w = w[~np.isnan(w)]
        if len(w) >= 120 and not np.isnan(vals[i]):
            r[i] = (w < vals[i]).mean()
    rank = pd.Series(r, index=daily.index)
    df["re_share_day"] = daily.reindex(local_day).to_numpy()
    df["re_share_rank"] = rank.reindex(local_day).to_numpy()
    df["hard_day"] = (daily < q).astype(float).where(q.notna()).reindex(local_day).to_numpy()
    return df


def fit(feats, until, cols, rows_mask=None, hard_weight=1.0):
    """Production ensemble (Huber + L2), optionally on a subset or with hard days up-weighted."""
    from lightgbm import LGBMRegressor
    from pricefc.tuning import _lgbm, active_settings
    params = _lgbm(active_settings()["lgbm"])
    d = feats[feats.index < until]
    if rows_mask is not None:
        d = d[rows_mask.reindex(d.index).fillna(False).to_numpy()]
    d = d.dropna(subset=CORE_FEATURES + ["target"])
    w = model.recency_weights(d.index, until, 365)
    if hard_weight != 1.0:
        w = w * np.where(d.hard_day.to_numpy() == 1, hard_weight, 1.0)
    members = []
    for i, objective in enumerate(config.ENSEMBLE_OBJECTIVES):
        p = dict(params, random_state=i)
        if objective != p.get("objective", "huber"):
            p["objective"] = objective
            if objective != "huber":
                p.pop("alpha", None)
        m = LGBMRegressor(**p)
        m.fit(d[cols], d.target, sample_weight=w)
        members.append(m)
    return model.Ensemble(members, cols)


def cmd_run(year: int):
    hist, mk, nb = load_inputs()
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    feats = add_day_inputs(build(hist, mk, nb))
    cols, cols_d = list(FEATURES_V6), list(FEATURES_V6) + DAY_FEATURES
    hard = feats.hard_day == 1
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        s, _ = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            m_main = fit(feats, s, cols)
            m_day = fit(feats, s, cols_d)
            m_sep = fit(feats, s, cols_d, rows_mask=hard)
            m_w = fit(feats, s, cols_d, hard_weight=HARD_WEIGHT)
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        try:
            p = model.predict_day(m_main, feats, day.date())
        except ValueError:
            continue
        rows = feats.loc[p.index]
        lag = rows.price_lag_24.to_numpy()
        main = p.forecast.to_numpy()
        is_hard = (rows.hard_day == 1).to_numpy()
        sep = lag + m_sep.predict(rows[cols_d])
        r = pd.DataFrame(index=p.index)
        r["actual"] = hist.price.reindex(p.index).to_numpy()
        r["baseline"] = lag
        r["main"] = main
        r["dayfeat"] = lag + m_day.predict(rows[cols_d])
        r["sep_0.5"] = np.where(is_hard, main + 0.5 * (sep - main), main)
        r["sep_1"] = np.where(is_hard, sep, main)
        r["weight_3"] = np.where(is_hard, lag + m_w.predict(rows[cols_d]), main)
        r["hard"] = is_hard
        r["re_share_day"] = rows.re_share_day.to_numpy()
        out.append(r)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"hard_{year}.csv")
    print(f"{year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min", flush=True)


VARIANTS = ["baseline", "main", "dayfeat", "sep_0.5", "sep_1", "weight_3"]


def _rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def _rows(g, label):
    med = g.actual.median()
    return [{"period": label, "variant": v, "hours": len(g), "median": med,
             "rmse": _rmse(g[v] - g.actual), "pct": 100 * _rmse(g[v] - g.actual) / med}
            for v in VARIANTS]


def cmd_report():
    files = sorted(Path(".").glob("hard_*.csv"))
    p = pd.concat([pd.read_csv(f, index_col=0) for f in files]).sort_index()
    p.index = pd.to_datetime(p.index, utc=True)
    local = p.index.tz_convert(config.TZ)
    hard = p.hard.astype(bool)
    rows = _rows(p, f"all ({local.min().date()} – {local.max().date()})")
    for y, g in p.groupby(local.year):
        rows += _rows(g, str(y))
    rows += _rows(p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)], "Aug–Dec 2026")
    rows += _rows(p[hard], "hard days only")
    rows += _rows(p[~hard], "other days")
    for y, g in p[hard].groupby(local[hard].year):
        rows += _rows(g, f"hard days {y}")
    # the months with the least wind + sun in the test period (known only afterwards)
    month = local.to_period("M")
    share = p.re_share_day.groupby(month).mean()
    worst = share.nsmallest(6).index
    rows += _rows(p[month.isin(worst)], "6 months with least wind+sun")
    t = pd.DataFrame(rows)
    L = ["# Hard days (little wind and sun): separate model or not?\n",
         f"Walk-forward from {TEST_START}, retrained every {RETRAIN_EVERY} days; production model "
         f"and inputs (reference setting). A day is hard when its day-ahead wind + solar share of "
         f"load is in the lowest {int(HARD_Q * 100)} % of the past 365 days (known before the "
         f"auction). Hard days: {hard.mean() * 100:.0f} % of hours. RMSE in EUR/MWh, % = RMSE / "
         "median price of the same hours.\n",
         "6 months with least wind+sun: " + ", ".join(str(m) for m in worst) + "\n",
         "| period | " + " | ".join(VARIANTS) + " |", "|---" * (len(VARIANTS) + 1) + "|"]
    for period, g in t.groupby("period", sort=False):
        best = g[g.variant != "baseline"].rmse.min()
        cells = [("**" if r.rmse == best else "") + f"{r.rmse:.2f} ({r.pct:.1f}%)"
                 + ("**" if r.rmse == best else "") for _, r in g.iterrows()]
        L.append(f"| {period} ({g.hours.iloc[0]} h) | " + " | ".join(cells) + " |")
    L += ["", "Variants: `main` = production; `dayfeat` = main + day-level renewable share, its "
          "rank in the past year and the hard-day flag; `sep_x` = separate model trained only on "
          "hard days, blended with weight x on hard days; `weight_3` = dayfeat model with hard "
          "days weighted x3, used on hard days.", "",
          "CSV:\n```\n" + t.round(3).to_csv(index=False) + "```"]
    Path("hard_days_research.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(int(sys.argv[2]))
    else:
        cmd_report()
