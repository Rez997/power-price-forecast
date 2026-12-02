"""Self-improvement loop: search for better model settings, promote only proven gains.

The daily job already retrains from scratch on all stored history before every forecast.
This module goes one step further, typically once a week:

1. Replay the last `days` days walk-forward (train only on data before each day) with
   the active settings, to get today's honest error for the current model.
2. Try `n` candidate settings near the active ones (recency half-life, training window,
   tree size, learning rate, number of trees) on exactly the same days.
3. Promote the candidate with the lowest RMSE to model/active.json only if it beats the
   active settings' RMSE by at least `min_gain` overall AND in both halves of the period
   (so one lucky month cannot swap the model), and its MAE is not more than `mae_slack`
   worse. RMSE is the target because large misses cost quadratically; MAE is the guard.
   Every run is logged in model/tuning_log.csv.
"""

import json
import time

import numpy as np
import pandas as pd

from . import config, market, model
from .features import build

ACTIVE_FILE = config.MODEL_DIR / "active.json"
LOG_FILE = config.MODEL_DIR / "tuning_log.csv"

DEFAULTS = {
    "half_life_days": config.HALF_LIFE_DAYS,
    "window_days": config.TRAIN_WINDOW_DAYS,
    "lgbm": dict(config.LGBM_PARAMS),
}

# Values the search may pick from (the active value is always kept too).
SPACE = {
    "half_life_days": [30, 45, 60, 90, 120, 180, 365, None],
    "window_days": [180, 365, 540, None],
    "num_leaves": [7, 15, 31, 63],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "n_estimators": [150, 300, 500, 800],
    "min_child_samples": [20, 50, 100, 200],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "alpha": [20, 30, 50, 80],  # Huber threshold in EUR/MWh
}
LGBM_KEYS = ["num_leaves", "learning_rate", "n_estimators", "min_child_samples",
             "subsample", "colsample_bytree", "alpha"]


def active_settings() -> dict:
    """Settings the daily forecast uses: model/active.json if present, else config defaults."""
    if ACTIVE_FILE.exists():
        s = json.loads(ACTIVE_FILE.read_text())
        out = {k: s.get(k, DEFAULTS[k]) for k in DEFAULTS}
        out["lgbm"] = {**DEFAULTS["lgbm"], **out["lgbm"]}  # new defaults fill missing keys
        return out
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}


def _lgbm(params: dict) -> dict:
    p = dict(params)
    if p.get("subsample", 1.0) < 1.0:
        p["subsample_freq"] = 1  # LightGBM only bags rows when this is set
    p.setdefault("verbose", -1)
    return p


def walk_forward_errors(feats: pd.DataFrame, settings: dict, days: pd.DatetimeIndex,
                        retrain_every: int = 7) -> pd.DataFrame:
    """Hourly absolute errors of model and baseline over `days`, retraining every N days."""
    fitted, out = None, []
    for i, day in enumerate(days):
        start, _ = model.day_bounds(day.date())
        if fitted is None or i % retrain_every == 0:
            fitted = model.train(feats, start, settings["half_life_days"],
                                 settings["window_days"], _lgbm(settings["lgbm"]))
        try:
            p = model.predict_day(fitted, feats, day.date())
        except ValueError:
            continue
        p = p.dropna(subset=["actual"])
        out.append(pd.DataFrame({"model": (p.forecast - p.actual).abs(),
                                 "baseline": (p.baseline - p.actual).abs()}, index=p.index))
    return pd.concat(out) if out else pd.DataFrame(columns=["model", "baseline"])


def _rmse(e: pd.Series) -> float:
    return float(np.sqrt((e ** 2).mean()))


def _halves(err: pd.DataFrame) -> tuple[float, float]:
    mid = len(err) // 2
    return _rmse(err.model.iloc[:mid]), _rmse(err.model.iloc[mid:])


def candidates(current: dict, n: int, seed: int) -> list[dict]:
    """`n` distinct neighbours of the active settings: each changes 1-3 knobs."""
    rng = np.random.default_rng(seed)
    knobs = list(SPACE)
    seen, out = {json.dumps(current, sort_keys=True)}, []
    for _ in range(n * 20):
        if len(out) >= n:
            break
        c = {"half_life_days": current["half_life_days"], "window_days": current["window_days"],
             "lgbm": dict(current["lgbm"])}
        for k in rng.choice(knobs, size=rng.integers(1, 4), replace=False):
            v = SPACE[k][rng.integers(len(SPACE[k]))]
            v = v.item() if hasattr(v, "item") else v
            if k in LGBM_KEYS:
                c["lgbm"][k] = v
            else:
                c[k] = v
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def tune(history: pd.DataFrame, days: int = 182, n: int = 12, retrain_every: int = 7,
         min_gain: float = 0.02, mae_slack: float = 0.01, budget_minutes: float = 40, seed=None, today=None) -> dict:
    """Run one improvement round. Returns a summary dict (also appended to the log)."""
    t0 = time.time()
    from . import data
    hourly, daily = market.load()
    feats = build(history, (data.with_archive(hourly, "market"), data.with_archive(daily, "fuel", daily=True)))
    last_price_day = history.price.dropna().index.max().tz_convert(config.TZ).normalize()
    end = pd.Timestamp(today).tz_localize(config.TZ) if today else last_price_day
    end = min(end, last_price_day)  # only days with a known auction result
    eval_days = pd.date_range(end - pd.Timedelta(days=days), end, freq="D").tz_localize(None)
    seed = int(end.strftime("%Y%m%d")) if seed is None else seed

    current = active_settings()
    base = walk_forward_errors(feats, current, eval_days, retrain_every)
    cur_rmse, cur_mae, cur_h = _rmse(base.model), base.model.mean(), _halves(base)
    print(f"active settings: RMSE {cur_rmse:.2f} (halves {cur_h[0]:.2f} / {cur_h[1]:.2f}), "
          f"MAE {cur_mae:.2f}, baseline RMSE {_rmse(base.baseline):.2f}, {len(base)} hours, "
          f"{eval_days[0].date()} – {eval_days[-1].date()}")

    best, best_rmse, best_mae, best_h, tried = None, cur_rmse, cur_mae, cur_h, 0
    for c in candidates(current, n, seed):
        if time.time() - t0 > budget_minutes * 60:
            print(f"time budget of {budget_minutes} min used up after {tried} candidates")
            break
        err = walk_forward_errors(feats, c, eval_days, retrain_every)
        tried += 1
        rmse, mae, h = _rmse(err.model), err.model.mean(), _halves(err)
        print(f"  candidate {tried}: RMSE {rmse:.2f} (halves {h[0]:.2f} / {h[1]:.2f}), MAE {mae:.2f}")
        if rmse < best_rmse and mae <= cur_mae * (1 + mae_slack):
            best, best_rmse, best_mae, best_h = c, rmse, mae, h

    promoted = (best is not None and best_rmse <= cur_rmse * (1 - min_gain)
                and best_h[0] < cur_h[0] and best_h[1] < cur_h[1])
    summary = {
        "date": pd.Timestamp.now(tz=config.TZ).date().isoformat(),
        "eval_from": eval_days[0].date().isoformat(), "eval_to": eval_days[-1].date().isoformat(),
        "hours": len(base), "rmse_baseline": round(_rmse(base.baseline), 3),
        "rmse_active": round(cur_rmse, 3), "rmse_best": round(best_rmse, 3),
        "mae_baseline": round(base.baseline.mean(), 3),
        "mae_active": round(cur_mae, 3), "mae_best": round(best_mae, 3),
        "candidates": tried, "promoted": promoted,
        "settings": json.dumps(best if promoted else current, sort_keys=True),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    if promoted:
        config.MODEL_DIR.mkdir(exist_ok=True)
        ACTIVE_FILE.write_text(json.dumps({**best, "promoted_on": summary["date"],
                                           "rmse": summary["rmse_best"],
                                           "rmse_before": summary["rmse_active"],
                                           "mae": summary["mae_best"],
                                           "mae_before": summary["mae_active"],
                                           "eval_from": summary["eval_from"],
                                           "eval_to": summary["eval_to"]}, indent=2) + "\n")
        print(f"PROMOTED: RMSE {cur_rmse:.2f} -> {best_rmse:.2f} "
              f"({100 * (1 - best_rmse / cur_rmse):.1f}% better), MAE {cur_mae:.2f} -> {best_mae:.2f}")
    else:
        why = "no candidate was better" if best is None else (
            f"best RMSE {best_rmse:.2f} not {100 * min_gain:.0f}% better in both halves")
        print(f"kept active settings ({why})")
    _log(summary)
    return summary


def _log(summary: dict) -> None:
    config.MODEL_DIR.mkdir(exist_ok=True)
    row = pd.DataFrame([summary])
    if LOG_FILE.exists():
        row = pd.concat([pd.read_csv(LOG_FILE), row])
    row.to_csv(LOG_FILE, index=False)
