"""Command line entry point.

    python -m pricefc update      # pull the latest data from SMARD into data/history.csv
    python -m pricefc forecast    # retrain and forecast tomorrow (Europe/Berlin)
    python -m pricefc evaluate    # score past forecasts once actual prices are known
    python -m pricefc daily       # update + evaluate + forecast (what the scheduled job runs)
    python -m pricefc backtest --start 2026-08-01 --end 2026-11-01
"""

import argparse
import sys

import pandas as pd

from . import backtest, config, data, model
from .features import build


def cmd_update(args) -> None:
    history = data.load_history()
    # Re-read the last 10 days so revisions and late values are picked up.
    since = history.dropna(subset=["price"]).index.max() - pd.Timedelta(days=10)
    from . import smard  # imported here so offline commands don't need `requests`
    fresh = smard.fetch_all(since)
    merged = data.merge(history, fresh)
    data.save_history(merged)
    last_price = merged.price.dropna().index.max().tz_convert(config.TZ)
    last_fc = merged.wind_on.dropna().index.max().tz_convert(config.TZ)
    print(f"history: {len(merged)} hours, prices until {last_price}, forecasts until {last_fc}")


def _tomorrow() -> str:
    return (pd.Timestamp.now(tz=config.TZ).normalize() + pd.Timedelta(days=1)).date().isoformat()


def forecast_path(day: str):
    return config.FORECAST_DIR / f"{day}.csv"


def cmd_forecast(args) -> int:
    day = args.day or _tomorrow()
    history = data.load_history()
    feats = build(history)
    start, _ = model.day_bounds(day)
    fitted = model.train(feats, start)
    try:
        pred = model.predict_day(fitted, feats, day)
    except ValueError as e:
        print(f"no forecast: {e}")
        return 0 if args.allow_missing else 1
    out = pd.DataFrame({
        "time": pred.index.tz_convert(config.TZ).strftime("%Y-%m-%d %H:%M%z"),
        "forecast": pred.forecast.round(2).to_numpy(),
        "baseline": pred.baseline.round(2).to_numpy(),
        # When the forecast was made, to tell pre-auction forecasts from late ones.
        "generated_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
    })
    config.FORECAST_DIR.mkdir(exist_ok=True)
    out.to_csv(forecast_path(day), index=False)
    out.to_csv(config.FORECAST_DIR / "latest.csv", index=False)
    print(f"forecast for {day}: mean {out.forecast.mean():.2f} EUR/MWh, "
          f"min {out.forecast.min():.2f}, max {out.forecast.max():.2f}")
    return 0


def cmd_evaluate(args) -> None:
    history = data.load_history()
    scored = set()
    if config.SCORES_FILE.exists():
        scored = set(pd.read_csv(config.SCORES_FILE).date.astype(str))
    rows = []
    for path in sorted(config.FORECAST_DIR.glob("????-??-??.csv")):
        day = path.stem
        if day in scored:
            continue
        f = pd.read_csv(path)
        f.index = pd.to_datetime(f.time, utc=True)
        actual = history.price.reindex(f.index)
        if actual.isna().any():
            continue  # auction result not in the data yet
        rows.append({
            "date": day,
            "mae_model": round((f.forecast - actual).abs().mean(), 2),
            "mae_baseline": round((f.baseline - actual).abs().mean(), 2),
        })
    if rows:
        new = pd.DataFrame(rows)
        old = pd.read_csv(config.SCORES_FILE) if config.SCORES_FILE.exists() else None
        all_scores = pd.concat([old, new]) if old is not None else new
        all_scores.sort_values("date").to_csv(config.SCORES_FILE, index=False)
        for r in rows:
            print(f"scored {r['date']}: model {r['mae_model']}, baseline {r['mae_baseline']}")
    else:
        print("nothing new to score")


def cmd_daily(args) -> int:
    cmd_update(args)
    cmd_evaluate(args)
    day = args.day or _tomorrow()
    if forecast_path(day).exists():
        # Keep the first forecast of the day: later runs may see post-auction data.
        print(f"forecast for {day} already exists, not overwriting")
        return 0
    args.allow_missing = True
    return cmd_forecast(args)


def cmd_backtest(args) -> None:
    history = data.load_history()
    pred = backtest.walk_forward(history, args.start, args.end,
                                 retrain_every=args.retrain_every,
                                 half_life_days=args.half_life or None,
                                 fixed_train=args.fixed)
    print(backtest.score(pred))
    print(backtest.monthly(pred).to_string())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pricefc")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update")
    f = sub.add_parser("forecast")
    f.add_argument("--day", help="local date YYYY-MM-DD (default: tomorrow)")
    f.add_argument("--allow-missing", action="store_true",
                   help="exit 0 if tomorrow's inputs are not published yet")
    sub.add_parser("evaluate")
    d = sub.add_parser("daily")
    d.add_argument("--day", help=argparse.SUPPRESS)
    b = sub.add_parser("backtest")
    b.add_argument("--start", required=True)
    b.add_argument("--end", required=True)
    b.add_argument("--retrain-every", type=int, default=1)
    b.add_argument("--half-life", type=float, default=config.HALF_LIFE_DAYS,
                   help="recency half-life in days (0 = no weighting)")
    b.add_argument("--fixed", action="store_true", help="train once, never retrain")
    args = p.parse_args(argv)
    handler = {"update": cmd_update, "forecast": cmd_forecast, "evaluate": cmd_evaluate,
               "daily": cmd_daily, "backtest": cmd_backtest}[args.cmd]
    return handler(args) or 0


if __name__ == "__main__":
    sys.exit(main())
