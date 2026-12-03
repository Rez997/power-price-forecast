"""Spike research: can a separate model for tight hours (little wind, high residual load,
evening peak) correct the main forecast and lower RMSE?

Runs in GitHub Actions (.github/workflows/spike-research.yml). Data: the earlier research
runs' artifacts (long history, neighbours, gas/CO2, ENTSO-E, weather) with the live files
in data/ on top, so the newest days (e.g. the windless 3 Dec 2026) are included. The main
model's out-of-sample forecasts for earlier years come from the window research run.

Walk-forward 1 Jan 2022 – last price day, retrained every 7 days, production settings
(all data since 2019, half-life 365 days, 800 trees, Huber+L2 average).

    main         the production model (PR 17)
    +scarcity    main with scarcity inputs: residual load vs its level over the last year,
                 wind share, how tight the day's peak is, fuel cost x tightness
    spike_x      a separate squared-error model trained only on tight hours (residual load
                 in the top 20 % of the past year, or an evening hour with < 15 % wind);
                 for tight hours: main + x * (spike - main), x = 0.5 / 1
    stack_x      a small model of the main model's own past out-of-sample errors (stacking):
                 trained on days before D-1 only, inputs = main forecast + scarcity inputs;
                 main + x * correction, x = 0.5 / 1

    run SETTING YEAR    SETTING = reference | early -> spike_SETTING_YEAR.csv
    report              -> spike_research.md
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
from pricefc import config, data, model, weather  # noqa: E402
from pricefc.features import CORE_FEATURES, FEATURES, FEATURES_V6, _lag, build  # noqa: E402
from backtest_early import Mapping, _market, _read  # noqa: E402

TEST_START = "2022-01-01"
RETRAIN_EVERY = 7
MAIN_VARIANT = "all, hl365, Huber+L2, big"  # name in the window research files
SCARCITY = ["rl_vs_q95", "rl_rank_year", "wind_share", "rl_day_max_vs_q95", "evening_low_wind",
            "fuel_x_tight", "nb_rl_vs_q95"]
TIGHT_RANK = 0.75  # rank 1 = past 95th percentile, 0 = past median; ~top 20 % of hours
STACK_INPUTS = ["main_change", "main_level", "residual_load", "hour", "weekday", "price_lag_24",
                "yday_max", "gas"] + SCARCITY


def add_scarcity(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs that say how tight the system is. All from day-ahead forecasts (known before
    the auction) compared with their own past (shifted by a day, so no leakage)."""
    df = df.copy()
    rl = df.residual_load
    past = rl.shift(24)
    q95 = past.rolling(24 * 365, min_periods=24 * 60).quantile(0.95)
    q50 = past.rolling(24 * 365, min_periods=24 * 60).quantile(0.5)
    df["rl_vs_q95"] = rl - q95
    # approximate rank: where rl sits between the past median and the past 95th percentile
    df["rl_rank_year"] = (rl - q50) / (q95 - q50)
    df["wind_share"] = (df.wind_on + df.wind_off) / df.load
    df["rl_day_max_vs_q95"] = df.rl_day_max - q95
    df["evening_low_wind"] = (df.hour.between(16, 20) & (df.wind_share < 0.15)).astype(float)
    df["fuel_x_tight"] = 2 * df.gas * df.rl_rank_year.clip(lower=0)
    if "nb_residual" in df:
        nb = df.nb_residual
        nq = nb.shift(24).rolling(24 * 365, min_periods=24 * 60).quantile(0.95)
        df["nb_rl_vs_q95"] = nb - nq
    else:
        df["nb_rl_vs_q95"] = np.nan
    df["tight"] = (df.rl_rank_year >= TIGHT_RANK) | (df.evening_low_wind > 0)
    return df


def _params(objective=None):
    from pricefc.tuning import _lgbm, active_settings
    p = _lgbm(active_settings()["lgbm"])
    if objective:
        p["objective"] = objective
        p.pop("alpha", None)
    return p


def fit_main(feats, until, cols):
    return model.train(feats, until, half_life_days=365, window_days=None, features=cols)


def fit_spike(feats, until, cols):
    d = feats[(feats.index < until) & feats.tight].dropna(subset=CORE_FEATURES + ["target"])
    w = model.recency_weights(d.index, until, 365)
    m = LGBMRegressor(**_params("regression"))
    m.fit(d[cols], d.target, sample_weight=w)
    return m


def fit_stack(hist_oos: pd.DataFrame, feats: pd.DataFrame, until: pd.Timestamp):
    """Correction model on the main model's out-of-sample errors before D-1."""
    o = hist_oos[hist_oos.index < until - pd.Timedelta(days=1)].dropna(subset=["main", "actual"])
    if len(o) < 24 * 120:
        return None
    X = stack_X(feats.reindex(o.index), o.main)
    y = (o.actual - o.main).clip(-400, 400)
    w = model.recency_weights(o.index, until, 365)
    m = LGBMRegressor(objective="regression", n_estimators=300, learning_rate=0.03, num_leaves=15,
                      min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                      reg_lambda=10, verbose=-1)
    m.fit(X, y, sample_weight=w)
    return m


def stack_X(rows: pd.DataFrame, main: pd.Series) -> pd.DataFrame:
    X = rows.copy()
    X["main_level"] = main.to_numpy()
    X["main_change"] = X.main_level - X.price_lag_24
    return X[STACK_INPUTS]


def load_inputs():
    hist = data.merge(_read("history_long.csv"), data.load_history())
    from pricefc import entsoe, market
    hourly, daily = market.load()
    mk = (hourly.combine_first(_market()), daily.combine_first(_read("fuel_long.csv", daily=True)))
    nb = entsoe.load().combine_first(_read("entsoe_hourly.csv"))
    nb = nb[[c for c in nb if c.endswith("_load_fc") or c.endswith("_res_fc")]]
    return hist, mk, nb


def prior_oos(setting: str, before: pd.Timestamp) -> pd.DataFrame:
    """Main-model out-of-sample forecasts from the window research run, before `before`."""
    files = sorted(Path(".").glob(f"win_{setting}_*.csv"))
    if not files:
        return pd.DataFrame(columns=["main", "actual"], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    p = pd.concat([pd.read_csv(f, index_col=0) for f in files])
    p.index = pd.to_datetime(p.index, utc=True)
    p = p[(p.variant == MAIN_VARIANT) & (p.index < before)]
    return p.rename(columns={"forecast": "main"})[["main", "actual"]]


def cmd_run(setting: str, year: int):
    hist, mk, nb = load_inputs()
    last = hist.price.last_valid_index().tz_convert(config.TZ).date()
    start = max(pd.Timestamp(TEST_START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(f"{year + 1}-01-01"), pd.Timestamp(last) + pd.Timedelta(days=1))
    days = pd.date_range(start, end, freq="D", inclusive="left")
    if setting == "reference":
        feats, cols = add_scarcity(build(hist, mk, nb)), FEATURES_V6
    else:
        w_arch, w_d1 = _read("w_archive.csv"), _read("w_d1.csv")
        cols = FEATURES
    oos = prior_oos(setting, model.day_bounds(start.date())[0])
    out, t0 = [], time.time()
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if i % RETRAIN_EVERY == 0:
            if setting == "early":
                mapping = Mapping(w_arch, hist, s)
                alt = hist.copy()
                gen = mapping.apply(w_arch)
                for c in weather.TARGETS:
                    alt[c] = gen[c].reindex(alt.index)
                feats = add_scarcity(build(alt, mk))
            m_main = fit_main(feats, s, cols)
            m_scar = fit_main(feats, s, cols + SCARCITY)
            m_spike = fit_spike(feats, s, cols + SCARCITY)
            m_stack = fit_stack(oos, feats, s)
            print(f"  {day.date()} ({(time.time() - t0) / 60:.1f} min, stack on {len(oos)} hours)", flush=True)
        rows_feats = feats
        if setting == "early":
            hours = pd.date_range(s, e, freq="h", inclusive="left")
            gen = mapping.apply(w_d1.reindex(hours))
            if gen.isna().any().any():
                continue
            v = alt[(alt.index >= s - pd.Timedelta(days=400)) & (alt.index < e)].copy()
            for c in weather.TARGETS:
                v.loc[hours, c] = gen[c].to_numpy()
            rows_feats = add_scarcity(build(v, mk))
        try:
            p = model.predict_day(m_main, rows_feats, day.date())
        except ValueError:
            continue
        rows = rows_feats.loc[p.index]
        lag = rows.price_lag_24.to_numpy()
        main = p.forecast.to_numpy()
        r = pd.DataFrame(index=p.index)
        r["actual"] = hist.price.reindex(p.index).to_numpy()
        r["baseline"] = lag
        r["main"] = main
        r["scarcity"] = lag + m_scar.predict(rows[cols + SCARCITY])
        spike = lag + m_spike.predict(rows[cols + SCARCITY])
        tight = rows.tight.to_numpy()
        r["tight"] = tight
        r["spike_0.5"] = np.where(tight, main + 0.5 * (spike - main), main)
        r["spike_1"] = np.where(tight, spike, main)
        corr = m_stack.predict(stack_X(rows, p.forecast)) if m_stack is not None else np.zeros(len(r))
        r["stack_0.5"] = main + 0.5 * corr
        r["stack_1"] = main + corr
        r["wind_share"] = rows.wind_share.to_numpy()
        out.append(r)
        # the stacker learns from this day once its price is known (from D+1's auction on)
        oos = pd.concat([oos, r[["main", "actual"]]])
    p = pd.concat(out).dropna(subset=["actual"])
    p.index.name = "time"
    p.to_csv(f"spike_{setting}_{year}.csv")
    print(f"{setting} {year}: {len(p)} hours in {(time.time() - t0) / 60:.1f} min", flush=True)


VARIANTS = ["baseline", "main", "scarcity", "spike_0.5", "spike_1", "stack_0.5", "stack_1"]


def _rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def _rows(g, label):
    med = g.actual.median()
    return [{"period": label, "variant": v, "hours": len(g), "median": med,
             "rmse": _rmse(g[v] - g.actual), "pct": 100 * _rmse(g[v] - g.actual) / med,
             "mae": (g[v] - g.actual).abs().mean()} for v in VARIANTS]


def cmd_report():
    L = ["# Spike research: a separate model for tight hours\n",
         f"Walk-forward from {TEST_START}, retrained every {RETRAIN_EVERY} days on data before each week "
         "only; production settings (all data since 2019, half-life 365 days, larger trees). "
         "RMSE/MAE in EUR/MWh, % = RMSE / median price of the same hours.\n"]
    allrows = []
    for setting in ["reference", "early"]:
        files = sorted(Path(".").glob(f"spike_{setting}_*.csv"))
        if not files:
            continue
        p = pd.concat([pd.read_csv(f, index_col=0) for f in files]).sort_index()
        p.index = pd.to_datetime(p.index, utc=True)
        local = p.index.tz_convert(config.TZ)
        rows = _rows(p, f"all ({local.min().date()} – {local.max().date()})")
        for y, g in p.groupby(local.year):
            rows += _rows(g, str(y))
        rows += _rows(p[local >= pd.Timestamp("2026-08-01", tz=config.TZ)], "Aug–Dec 2026")
        rows += _rows(p[p.tight.astype(bool)], "tight hours only")
        rows += _rows(p[~p.tight.astype(bool)], "other hours")
        last = local.normalize().max()
        rows += _rows(p[local.normalize() == last], f"last day ({last.date()})")
        for r in rows:
            r["setting"] = setting
        allrows += rows
        L += [f"## {setting}\n", "| period | " + " | ".join(VARIANTS) + " |", "|---" * (len(VARIANTS) + 1) + "|"]
        t = pd.DataFrame(rows)
        for period, g in t.groupby("period", sort=False):
            cells = [f"{r.rmse:.2f} ({r.pct:.1f}%)" for _, r in g.iterrows()]
            L.append(f"| {period} ({g.hours.iloc[0]} h) | " + " | ".join(cells) + " |")
        L.append("")
    L.append("CSV:\n```\n" + pd.DataFrame(allrows).round(3).to_csv(index=False) + "```")
    Path("spike_research.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]))
    else:
        cmd_report()
