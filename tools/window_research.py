"""Does training on more history, weighted for RMSE, lower the RMSE over 5 years?

Runs in GitHub Actions (.github/workflows/window-research.yml). Data comes from earlier
runs' artifacts (no new fetch): the Early backtest run's data-* (SMARD from Oct 2018,
neighbour prices/flows and gas/CO2 from 2019, Open-Meteo weather) and the ENTSO-E
research run's entsoe artifact (neighbours' forecasts from 2019).

Test: walk-forward over every day from 1 Jan 2022 to the last price day (~5 years),
retrained every 7 days on data before that day only.

    reference  v6 features, TSO wind/solar for D (as the daily reference forecast)
    early      v5 features, wind/solar from the previous-day weather run mapped to
               generation (as the 10:30 pre-auction forecast). Its training rows need
               archive weather, which starts in Jun 2021, so 'all' means ~5 years there.

Variants (VARIANTS below): training window (2 years ~ production today, 3 years = earlier
research, 5 years, all since 2019), recency half-life (90 days = production, 365, none),
loss (Huber+L2 average = production, or pure squared error = what RMSE measures), and a
bigger model (more, slower-learning, larger trees) that more data can support.

    run SETTING YEAR   SETTING = reference | early -> win_SETTING_YEAR.csv
    report             RMSE and % of median per variant, all years and per year
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pricefc import config, model, weather  # noqa: E402
from pricefc.features import FEATURES, FEATURES_V6, build  # noqa: E402
from backtest_early import Mapping, _market, _read  # noqa: E402

TEST_START = "2022-01-01"
RETRAIN_EVERY = 7
ENS, L2 = ["huber", "regression"], ["regression"]
BIG = {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50}
# name -> (window days, half-life days, losses, extra LightGBM params)
VARIANTS = {
    "2y, hl90, Huber+L2 (production)": (730, 90, ENS, {}),
    "3y, hl90, Huber+L2": (1095, 90, ENS, {}),
    "5y, hl90, Huber+L2": (1826, 90, ENS, {}),
    "all, hl90, Huber+L2": (None, 90, ENS, {}),
    "all, hl365, Huber+L2": (None, 365, ENS, {}),
    "all, no decay, Huber+L2": (None, None, ENS, {}),
    "all, hl90, L2": (None, 90, L2, {}),
    "all, hl365, L2": (None, 365, L2, {}),
    "all, hl365, L2, big": (None, 365, L2, BIG),
    "all, hl365, Huber+L2, big": (None, 365, ENS, BIG),
}


def _fit(feats, until, spec, cols):
    from pricefc.tuning import _lgbm, active_settings
    window, hl, losses, extra = spec
    config.ENSEMBLE_OBJECTIVES = losses
    params = _lgbm({**active_settings()["lgbm"], **extra})
    return model.train(feats, until, half_life_days=hl, window_days=window, params=params, features=cols)


def cmd_run(setting: str, year: int):
    hist = _read("history_long.csv")
    mk = (_market(), _read("fuel_long.csv", daily=True))
    nb = _read("entsoe_hourly.csv")
    nb = nb[[c for c in nb if c.endswith("_load_fc") or c.endswith("_res_fc")]]
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    if setting == "reference":
        feats, cols = build(hist, mk, nb), FEATURES_V6
    else:
        w_arch, w_d1 = _read("w_archive.csv"), _read("w_d1.csv")
        cols = FEATURES
    out, fitted, t0 = [], {}, time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            if setting == "early":
                mapping = Mapping(w_arch, hist, s)
                alt = hist.copy()
                gen = mapping.apply(w_arch)
                for c in weather.TARGETS:
                    alt[c] = gen[c].reindex(alt.index)
                feats = build(alt, mk)
            fitted = {name: _fit(feats, s, spec, cols) for name, spec in VARIANTS.items()}
            if i % 28 == 0:
                print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        rows_feats = feats
        if setting == "early":
            # The 10:30 forecast: D's wind/solar from the weather run of the day before.
            hours = pd.date_range(s, e, freq="h", inclusive="left")
            gen = mapping.apply(w_d1.reindex(hours))
            if gen.isna().any().any():
                continue  # previous-run weather exists only from Mar 2024
            v = alt[(alt.index >= s - pd.Timedelta(days=10)) & (alt.index < e)].copy()
            for c in weather.TARGETS:
                v.loc[hours, c] = gen[c].to_numpy()
            rows_feats = build(v, mk)
        for name, m in fitted.items():
            try:
                p = model.predict_day(m, rows_feats, day.date())
            except ValueError:
                continue
            p["actual"] = hist.price.reindex(p.index)
            p["variant"] = name
            out.append(p)
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"win_{setting}_{year}.csv")
    print(f"{setting} {year}: {len(p)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)


def _rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def _rows(g, label):
    med = g[g.variant == g.variant.iloc[0]].actual.median()
    out = []
    for name in VARIANTS:
        v = g[g.variant == name]
        if len(v):
            r = _rmse(v.forecast - v.actual)
            out.append({"period": label, "variant": name, "hours": len(v), "median": med, "rmse": r,
                        "pct": 100 * r / med, "mae": (v.forecast - v.actual).abs().mean()})
    return out


def cmd_report():
    lines = ["# Training on more history, weighted for RMSE\n",
             f"Walk-forward from {TEST_START}, retrained every {RETRAIN_EVERY} days on data before each "
             "week only. Same hours for every variant of a setting. RMSE/MAE in EUR/MWh.\n"]
    allrows = []
    for setting in ["reference", "early"]:
        files = sorted(Path(".").glob(f"win_{setting}_*.csv"))
        if not files:
            continue
        p = pd.concat([pd.read_csv(f, index_col=0) for f in files])
        p.index = pd.to_datetime(p.index, utc=True)
        n = p.variant.nunique()
        cnt = p.groupby(level=0).variant.nunique()
        p = p[p.index.isin(cnt[cnt == n].index)]
        local = p.index.tz_convert(config.TZ)
        rows = _rows(p, f"all ({local.min().date()} – {local.max().date()})")
        for y, g in p.groupby(local.year):
            rows += _rows(g, str(y))
        g = p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)]
        rows += _rows(g, "Aug–Dec 2026")
        for r in rows:
            r["setting"] = setting
        allrows += rows
        lines += [f"## {setting}\n", "| period | variant | hours | RMSE | % of median | MAE |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {r['period']} | {r['variant']} | {r['hours']} | {r['rmse']:.2f} | {r['pct']:.1f}% | "
                  f"{r['mae']:.2f} |" for r in rows]
        lines.append("")
    t = pd.DataFrame(allrows)
    lines.append("CSV:\n```\n" + t.round(3).to_csv(index=False) + "```")
    Path("window_research.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]))
    else:
        cmd_report()
