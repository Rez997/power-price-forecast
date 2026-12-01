"""Walk-forward backtest: replay the daily job over a past period.

For every day D in the test period the model is (re)trained only on data before D,
exactly as the daily job would have done, and then predicts the 24 hours of D.
"""

import pandas as pd
from sklearn.metrics import mean_absolute_error

from . import config, market, model
from .features import build


def walk_forward(history: pd.DataFrame, start: str, end: str, retrain_every: int = 1,
                 half_life_days=config.HALF_LIFE_DAYS, window_days=config.TRAIN_WINDOW_DAYS,
                 fixed_train: bool = False) -> pd.DataFrame:
    """Return hourly predictions for local days in [start, end).

    retrain_every: refit every N days (1 = daily, like production).
    fixed_train:   fit once before `start` and never again (what the notebook did).
    """
    feats = build(history, market.load())
    days = pd.date_range(start, end, freq="D", inclusive="left")
    fitted, out = None, []
    for i, day in enumerate(days):
        day_start, _ = model.day_bounds(day.date())
        if fitted is None or (not fixed_train and i % retrain_every == 0):
            fitted = model.train(feats, day_start, half_life_days, window_days)
        try:
            out.append(model.predict_day(fitted, feats, day.date()))
        except ValueError:
            continue  # incomplete data for that day
    return pd.concat(out)


def score(pred: pd.DataFrame) -> dict:
    p = pred.dropna(subset=["actual"])
    return {
        "hours": len(p),
        "mae_model": round(mean_absolute_error(p.actual, p.forecast), 2),
        "mae_baseline": round(mean_absolute_error(p.actual, p.baseline), 2),
    }


def monthly(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred.dropna(subset=["actual"])
    month = p.index.tz_convert(config.TZ).strftime("%Y-%m")
    err = pd.DataFrame({"model": (p.forecast - p.actual).abs(),
                        "baseline": (p.baseline - p.actual).abs()})
    return err.groupby(month).mean().round(2)
