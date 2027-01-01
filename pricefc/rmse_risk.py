"""Expected RMSE of a day's forecast, before the day: how risky is tomorrow?

A small model learns, from past days, how the size of the day's error (RMSE as % of the
day's median price, the metric with the 10 % target) depends on what the forecast itself
looks like: price level, width of the P10–P90 band, wind, evening peak, how far it moves
from yesterday, how volatile yesterday was. It gives a point estimate (the median) and an
80 % range.

Training data: data/rmse_risk_days.csv, a walk-forward replay of the forecast
(tools/rmse_risk_backtest.py, 2022 on), plus every live day the bot sent a forecast for
and whose prices are now known. Refitted on every run (a few seconds, ~1 800 rows).

Walk-forward results: docs/rmse_risk.md.
"""

import numpy as np
import pandas as pd

from . import config

TABLE_FILE = config.DATA_DIR / "rmse_risk_days.csv"
LOG_FILE = config.FORECAST_DIR / "rmse_expected.csv"
TARGET_PCT = 10.0
# The day's median price is the yardstick; below this (rare windy/sunny days) the
# percentage explodes, so the yardstick is floored here (EUR/MWh).
MEDIAN_FLOOR = 20.0
RANGE = (0.1, 0.9)

FEATURES = [
    "level", "band_rel", "band_max_rel", "fc_spread_rel", "evening_rel", "change_rel",
    "yday_spread_rel", "wind_share", "wind_min_gw", "rl_max_gw", "solar_share",
]


def _scale(x) -> float:
    return max(abs(float(np.median(x))), MEDIAN_FLOOR)


def rmse_pct(forecast, actual) -> float:
    """RMSE as % of the day's median actual price (floored at MEDIAN_FLOOR)."""
    f, a = np.asarray(forecast, float), np.asarray(actual, float)
    return float(100 * np.sqrt(np.mean((f - a) ** 2)) / _scale(a))


def _local_hours(f: pd.DataFrame) -> np.ndarray:
    if "time" in f:
        return f.time.astype(str).str[11:13].astype(int).to_numpy()
    return pd.DatetimeIndex(pd.to_datetime(f.index, utc=True)).tz_convert(config.TZ).hour.to_numpy()


def day_features(f: pd.DataFrame) -> dict:
    """Features of one day's forecast (a forecast file or a backtest day; all known before the day)."""
    fc, base = f.forecast.to_numpy(float), f.baseline.to_numpy(float)
    s, sb = _scale(fc), _scale(base)
    band = (f.price_p90 - f.price_p10).to_numpy(float)
    hours = _local_hours(f)
    evening = fc[(hours >= 17) & (hours <= 20)]
    wind = (f.wind_on_mw + f.wind_off_mw).to_numpy(float)
    load = f.load_mw.to_numpy(float)
    return {
        "level": float(fc.mean()),
        "band_rel": float(band.mean() / s),
        "band_max_rel": float(band.max() / s),
        "fc_spread_rel": float((fc.max() - fc.min()) / s),
        "evening_rel": float(evening.max() / s) if len(evening) else np.nan,
        "change_rel": float(abs(fc.mean() - base.mean()) / sb),
        # The baseline is yesterday's actual price, so this is how wild yesterday was.
        "yday_spread_rel": float((base.max() - base.min()) / sb),
        "wind_share": float(wind.mean() / load.mean()),
        "wind_min_gw": float(wind.min() / 1000),
        "rl_max_gw": float(f.residual_load_mw.max() / 1000),
        "solar_share": float(f.solar_mw.mean() / load.mean()),
    }


def _params():
    return dict(objective="regression", n_estimators=300, learning_rate=0.03, num_leaves=7,
                min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                verbose=-1, random_state=0)


class Model:
    """LightGBM on log(RMSE %), plus the spread of its past misses for the range."""

    def __init__(self, table: pd.DataFrame):
        from lightgbm import LGBMRegressor
        t = table.dropna(subset=["rmse_pct"])
        y = np.log(t.rmse_pct.clip(lower=0.5))
        self.m = LGBMRegressor(**_params()).fit(t[FEATURES], y)
        # Out-of-sample misses (log scale) for the range: from a fit on all but the last
        # year, scored on that year, so the range is not too narrow from in-sample fit.
        cut = t.index[-min(365, len(t) // 3)]
        old, new = t[t.index < cut], t[t.index >= cut]
        m_old = LGBMRegressor(**_params()).fit(old[FEATURES], np.log(old.rmse_pct.clip(lower=0.5)))
        resid = np.log(new.rmse_pct.clip(lower=0.5)) - m_old.predict(new[FEATURES])
        self.q = {p: float(np.quantile(resid, p)) for p in (RANGE[0], 0.5, RANGE[1])}

    def predict(self, feats: dict) -> dict:
        x = pd.DataFrame([feats])[FEATURES]
        mu = float(self.m.predict(x)[0])
        return {"expected": float(np.exp(mu + self.q[0.5])),
                "low": float(np.exp(mu + self.q[RANGE[0]])),
                "high": float(np.exp(mu + self.q[RANGE[1]]))}


def load_table() -> pd.DataFrame:
    t = pd.read_csv(TABLE_FILE, dtype={"date": str}).set_index("date")
    live = live_days()
    if len(live):
        live = live.assign(source="live")
        t = pd.concat([t[~t.index.isin(live.index)], live[t.columns.intersection(live.columns)]])
    return t.sort_index()


def live_days() -> pd.DataFrame:
    """Days the bot sent a forecast for whose prices are known: features + actual RMSE %."""
    from . import data
    rows = []
    history = None
    for day, path in sent_forecasts().items():
        if history is None:
            history = data.load_history()
        f = pd.read_csv(path)
        actual = history.price.reindex(pd.to_datetime(f.time, utc=True))
        if actual.isna().any():
            continue
        try:
            r = day_features(f)
        except (AttributeError, KeyError):
            continue  # an old file without the supply/demand columns
        r.update(date=day, rmse_pct=rmse_pct(f.forecast, actual.to_numpy()),
                 rmse_eur=float(np.sqrt(np.mean((f.forecast.to_numpy(float) - actual.to_numpy(float)) ** 2))))
        rows.append(r)
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def sent_forecasts() -> dict:
    """day -> the forecast file that went to Telegram (early if there is one)."""
    from . import notify
    out = {}
    for day in notify.sent_days():
        for folder in (config.EARLY_DIR, config.FORECAST_DIR):
            if (folder / f"{day}.csv").exists():
                out[day] = folder / f"{day}.csv"
                break
    return out


def expected(path, day: str) -> dict:
    """Expected RMSE % for the forecast in `path`; logged to LOG_FILE once per day."""
    f = pd.read_csv(path)
    out = Model(load_table()).predict(day_features(f))
    log = pd.read_csv(LOG_FILE, dtype={"date": str}) if LOG_FILE.exists() else None
    if log is None or day not in set(log.date):
        row = pd.DataFrame([{"date": day, **{k: round(v, 1) for k, v in out.items()}}])
        row.to_csv(LOG_FILE, mode="a", header=log is None, index=False)
    return out


def logged_expected() -> dict:
    if not LOG_FILE.exists():
        return {}
    log = pd.read_csv(LOG_FILE, dtype={"date": str}).drop_duplicates("date")
    return {r.date: r._asdict() for r in log.itertuples(index=False)}


def last_days(n: int = 10) -> pd.DataFrame:
    """Actual RMSE (% and EUR/MWh) of the last n sent-and-scored days, with the expected value if logged."""
    live = live_days()
    if not len(live):
        return pd.DataFrame(columns=["rmse_pct", "rmse_eur", "expected", "low", "high"])
    t = live[["rmse_pct", "rmse_eur"]].sort_index().tail(n)
    exp = logged_expected()
    for k in ("expected", "low", "high"):
        t[k] = [exp.get(d, {}).get(k, np.nan) for d in t.index]
    return t


def chart(days: pd.DataFrame) -> bytes:
    """Bar chart of the daily RMSE % of the last days, with the 10 % target line."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(days))
    v = days.rmse_pct.to_numpy(float)
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    colors = ["#2E8B57" if r <= TARGET_PCT else "#D08A2E" if r <= 2 * TARGET_PCT else "#C0392B" for r in v]
    ax.bar(x, v, width=0.6, color=colors, zorder=2)
    for i, r in enumerate(v):
        # Above the bar and the expected range, so the range does not cross the label.
        y = np.nanmax([r, days.high.iloc[i]])
        ax.text(i, y + 0.01 * np.nanmax(v), f"{days.rmse_eur.iloc[i]:.0f} €\n{r:.0f}%", ha="center", va="bottom", fontsize=9)
    has_exp = days.expected.notna()
    if has_exp.any():
        e = days[has_exp]
        xi = x[has_exp.to_numpy()]
        ax.errorbar(xi, e.expected, yerr=[e.expected - e.low, e.high - e.expected], fmt="o",
                    color="#13222B", ms=5, capsize=4, lw=1.2, zorder=3,
                    label="expected the day before (80% range)")
    ax.axhline(TARGET_PCT, color="#13222B", ls="--", lw=1.6, zorder=4, label="target 10%")
    labels = [pd.Timestamp(d).strftime("%b %d") for d in days.index]
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("daily RMSE, % of the day's median price")
    ax.set_ylim(0, max(np.nanmax([*v, *days.high]) * 1.18, 2.5 * TARGET_PCT))
    title = f"Daily RMSE of the forecast sent to Telegram, €/MWh and % · last {len(days)} days"
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#ddd", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
