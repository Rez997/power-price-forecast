"""Command line entry point.

    python -m pricefc update      # pull the latest data from SMARD into data/history.csv
    python -m pricefc forecast    # retrain and forecast tomorrow (Europe/Berlin)
    python -m pricefc early       # pre-auction forecast with Open-Meteo wind/solar
    python -m pricefc notify --test   # send a test message + latest forecast to Telegram
    python -m pricefc evaluate    # score past forecasts once actual prices are known
    python -m pricefc daily       # update + evaluate + forecast (what the scheduled job runs)
    python -m pricefc tune        # try better model settings, promote only proven gains
    python -m pricefc backtest --start 2026-08-01 --end 2026-11-01
"""

import argparse
import sys

import pandas as pd

from . import backtest, config, data, market, model, negative, zero_price
from .features import FEATURES_V6, NB_FC_FEATURES, build


def cmd_update(args) -> None:
    history = data.load_history()
    # Re-read the last 10 days so revisions and late values are picked up.
    since = history.dropna(subset=["price"]).index.max() - pd.Timedelta(days=10)
    from . import smard  # imported here so offline commands don't need `requests`
    fresh = smard.fetch_all(since)
    merged = data.merge(history, fresh)
    merged = _fill_auction_prices(merged)
    data.save_history(merged)
    market.update(merged.index.min())
    from . import entsoe
    entsoe.update()
    last_price = merged.price.dropna().index.max().tz_convert(config.TZ)
    last_fc = merged.wind_on.dropna().index.max().tz_convert(config.TZ)
    print(f"history: {len(merged)} hours, prices until {last_price}, forecasts until {last_fc}")


def _fill_auction_prices(history):
    """Take today's and tomorrow's auction prices from Energy-Charts where SMARD has none yet."""
    from . import energy_charts
    start = pd.Timestamp.now(tz=config.TZ).normalize()
    end = start + pd.Timedelta(days=2)
    idx = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="h", inclusive="left")
    if history.price.reindex(idx).notna().all():
        return history
    try:
        prices = energy_charts.fetch_price(start, end)
    except Exception as e:  # SMARD stays the main source; this only makes reports earlier
        print(f"Energy-Charts prices unavailable: {type(e).__name__}: {e}")
        return history
    filled = energy_charts.fill_missing_prices(history, idx[0], idx[-1] + pd.Timedelta(hours=1), prices)
    added = int(filled.price.notna().sum() - history.price.notna().sum())
    if added:
        print(f"Energy-Charts: filled {added} hourly prices SMARD has not published yet")
    return filled


def _tomorrow() -> str:
    return (pd.Timestamp.now(tz=config.TZ).normalize() + pd.Timedelta(days=1)).date().isoformat()


def forecast_path(day: str):
    return config.FORECAST_DIR / f"{day}.csv"


def _run_forecast(history, day, out_dir, extra=None, allow_missing=False, replace=False) -> int:
    """Forecast `day` into out_dir/<day>.csv.

    Every forecast is also kept, never overwritten, as out_dir/archive/<day>_<made at>.csv.
    An existing <day>.csv (the one that is scored and sent) is replaced only with
    replace=True, so a later run cannot swap in a forecast made with more information.
    """
    from . import entsoe
    hourly, daily = market.load()
    mk = (data.with_archive(hourly, "market"), data.with_archive(daily, "fuel", daily=True))
    feats = build(history, mk, data.with_archive(entsoe.load(), "entsoe"))
    start, end = model.day_bounds(day)
    # v6 (neighbours' forecasts) only when every one of them is known for the day, else v5.
    rows = feats[(feats.index >= start) & (feats.index < end)]
    v6 = len(rows) > 0 and rows[NB_FC_FEATURES].notna().all().all()
    fitted = model.train(feats, start, features=FEATURES_V6 if v6 else None)
    print(f"model: {'v6 (with neighbours forecasts)' if v6 else 'v5 (neighbours forecasts for the day not published yet)'}")
    try:
        pred = model.predict_day(fitted, feats, day)
    except ValueError as e:
        print(f"no forecast: {e}")
        return 0 if allow_missing else 1
    risk = negative.predict(negative.train(feats, start), feats, pred.index)
    # P10/P90: quantile regression on the same inputs, conformally calibrated (model.Band).
    band = model.train_band(feats, start, features=FEATURES_V6 if v6 else None)
    risk["price_p10"], risk["price_p90"] = band.predict(feats.loc[pred.index])
    risk["price_p25"], risk["price_p50"], risk["price_p75"] = band.predict_mid(feats.loc[pred.index])
    print(f"P10/P90 band: conformal correction {band.adjust:+.1f} EUR/MWh; P25/P75 factor {band.mid_k:.2f}")
    states = zero_price.predict(zero_price.train(feats, start), feats, pred.index, risk.p_negative)
    sd = negative.supply_demand(feats, pred.index)
    out = pd.DataFrame({
        "time": pred.index.tz_convert(config.TZ).strftime("%Y-%m-%d %H:%M%z"),
        "forecast": pred.forecast.round(2).to_numpy(),
        "baseline": pred.baseline.round(2).to_numpy(),
        "p_negative": risk.p_negative.round(3).to_numpy(),
        "p_zero": states.p_zero.round(3).to_numpy(),
        "p_positive": states.p_positive.round(3).to_numpy(),
        "price_p10": risk.price_p10.round(2).to_numpy(),
        "price_p90": risk.price_p90.round(2).to_numpy(),
        "price_p25": risk.price_p25.round(2).to_numpy(),
        "price_p50": risk.price_p50.round(2).to_numpy(),
        "price_p75": risk.price_p75.round(2).to_numpy(),
        **{c: sd[c].round(0).to_numpy() for c in sd},
        # When the forecast was made, to tell pre-auction forecasts from late ones.
        "generated_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "model": "v6" if v6 else "v5",
        **(extra or {}),
    })
    archive = out_dir / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out.to_csv(archive / f"{day}_{stamp}.csv", index=False)
    if (out_dir / f"{day}.csv").exists() and not replace:
        print(f"{out_dir / f'{day}.csv'} exists, kept; this run is in {archive.name}/ only")
        return 0
    out.to_csv(out_dir / f"{day}.csv", index=False)
    out.to_csv(out_dir / "latest.csv", index=False)
    print(f"{out_dir.name} forecast for {day}: mean {out.forecast.mean():.2f} EUR/MWh, "
          f"min {out.forecast.min():.2f}, max {out.forecast.max():.2f}")
    risky = out[out.p_negative >= 0.5]
    if len(risky):
        print(f"  negative price likely in {len(risky)} hours "
              f"({risky.time.str[11:16].iloc[0]}–{risky.time.str[11:16].iloc[-1]}), "
              f"p10 down to {risky.price_p10.min():.2f} EUR/MWh")
    return 0


def cmd_forecast(args) -> int:
    day = args.day or _tomorrow()
    history = data.with_archive(data.load_history(), "history")  # + long history (2019 on)
    return _run_forecast(history, day, config.FORECAST_DIR,
                         allow_missing=args.allow_missing, replace=getattr(args, "replace", False))


def early_path(day: str):
    return config.EARLY_DIR / f"{day}.csv"


def cmd_early(args) -> int:
    """Pre-auction forecast: wind/solar for tomorrow from Open-Meteo weather forecasts."""
    from . import weather
    day = args.day or _tomorrow()
    now = pd.Timestamp.now(tz=config.TZ)
    close = (pd.Timestamp(day) - pd.Timedelta(days=1)).tz_localize(config.TZ) \
        + pd.Timedelta(hours=config.AUCTION_CLOSE_HOUR)
    if now >= close and not args.force:
        print(f"too late for a pre-auction forecast of {day} (auction closed {close}); skipping")
        return 0
    history = data.load_history()
    w = weather.update(history.index.min()) if not args.offline else weather.load()
    # Long history for the weather -> wind/solar mapping and the price model.
    history = data.with_archive(history, "history")
    w = data.with_archive(w, "weather")
    multi = None
    try:  # multi-model weather (pricefc/weather_multi.py); single-model weather if missing
        from . import weather_multi
        m = weather_multi.update() if not args.offline else weather_multi.load()
        multi = m if weather_multi.covers(m, day) else None
    except Exception as e:  # noqa: BLE001
        print(f"multi-model weather unavailable: {type(e).__name__}: {e}")
    print(f"early forecast weather: {'multi-model' if multi is not None else 'single model'}")
    inputs, load_fallback = weather.early_inputs(history, w, day, multi=multi)
    if load_fallback:
        print("SMARD load forecast for the day is not published yet; using the load of a similar recent day")
    # Before the auction a newer early forecast may replace the day's file; after it
    # (--force) the run is archived only, so the scored early forecast stays pre-auction.
    return _run_forecast(inputs, day, config.EARLY_DIR,
                         # Column name kept from when this was always last week's load.
                         extra={"load_from_last_week": load_fallback,
                                "weather": "multi" if multi is not None else "single"},
                         allow_missing=True, replace=now < close)


def _negative_scores(f: pd.DataFrame, actual: pd.Series) -> dict:
    if "p_negative" not in f:
        return {}
    neg = actual < 0
    flag = f.p_negative >= 0.5
    return {
        "negative_hours": int(neg.sum()),
        "flagged_hours": int(flag.sum()),
        "caught_hours": int((neg & flag).sum()),
        "inside_p10_p90": round(float(((actual >= f.price_p10) & (actual <= f.price_p90)).mean()), 2),
        **({"inside_p25_p75": round(float(((actual >= f.price_p25) & (actual <= f.price_p75)).mean()), 2)}
           if {"price_p25", "price_p75"} <= set(f.columns) else {}),
        **_zero_scores(f, actual),
    }


def _zero_scores(f: pd.DataFrame, actual: pd.Series) -> dict:
    if "p_zero" not in f:
        return {}
    zero, flag = actual == 0, f.p_negative + f.p_zero >= 0.5
    return {"zero_hours": int(zero.sum()), "zero_in_le0_flag": int((zero & flag).sum())}


def _evaluate_dir(history, folder, scores_file) -> None:
    scored = set()
    if scores_file.exists():
        scored = set(pd.read_csv(scores_file).date.astype(str))
    rows = []
    for path in sorted(folder.glob("????-??-??.csv")):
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
            "rmse_model": round(float((((f.forecast - actual) ** 2).mean()) ** 0.5), 2),
            "rmse_baseline": round(float((((f.baseline - actual) ** 2).mean()) ** 0.5), 2),
            **_negative_scores(f, actual),
        })
    if rows:
        new = pd.DataFrame(rows)
        old = pd.read_csv(scores_file) if scores_file.exists() else None
        all_scores = pd.concat([old, new]) if old is not None else new
        all_scores.sort_values("date").to_csv(scores_file, index=False)
        for r in rows:
            print(f"{folder.name}: scored {r['date']}: model {r['mae_model']}, baseline {r['mae_baseline']}")
    else:
        print(f"{folder.name}: nothing new to score")


def cmd_evaluate(args) -> None:
    history = data.load_history()
    _evaluate_dir(history, config.FORECAST_DIR, config.SCORES_FILE)
    _evaluate_dir(history, config.EARLY_DIR, config.EARLY_DIR / "scores.csv")


def cmd_daily(args) -> int:
    cmd_update(args)
    cmd_evaluate(args)
    _report_results()
    day = args.day or _tomorrow()
    try:  # keep weather current every run (first run back-fills the archive)
        from . import weather
        # A failed fetch (e.g. Open-Meteo 429) keeps the stored weather: the forecast is
        # still made, with the last fetched weather forecasts.
        from . import weather_multi
        for name, update in [("single", lambda: weather.update(data.load_history().index.min())),
                             ("multi", weather_multi.update)]:
            if not weather.fetch_due(name):
                print(f"{name}-model weather fetched less than {weather.FETCH_EVERY_MINUTES} min ago; using it")
                continue
            try:
                update()
                weather.mark_fetched(name)
            except Exception as e:  # noqa: BLE001
                print(f"{name}-model weather update failed, using stored weather: {type(e).__name__}: {e}")
        # The early forecast is made in the first run of the day as a backup, then remade
        # in a late-morning run (before the 12:00 auction) once SMARD has D's load forecast
        # and the weather is fresher: about 7 % lower RMSE (docs/backtest_early.md).
        # From 10:00 Berlin until the auction every run retrains and remakes it (about
        # every 15 minutes, see daily-forecast.yml), so it always has the newest inputs.
        if not early_path(day).exists() or not _early_final(day) or _in_retrain_window(day):
            args.force, args.offline = False, True
            cmd_early(args)
    except Exception as e:  # a weather outage must not stop the SMARD forecast
        print(f"early forecast failed: {type(e).__name__}: {e}")
    if forecast_path(day).exists():
        # Keep the first forecast of the day: later runs may see post-auction data.
        print(f"forecast for {day} already exists, not overwriting")
        rc = 0
    else:
        args.allow_missing = True
        rc = cmd_forecast(args)
    _notify_once(day)
    return rc


# Europe/Berlin: an early forecast made from then on is final even with last week's load.
# Until then each run remakes it (every 15 min from 10:00, see daily-forecast.yml) so it
# picks up SMARD's load forecast for D once published: on 2026-12-15 the 10:00 forecast
# used last week's load (3-6 GW too high) and became final, RMSE 33.6 vs baseline 16.6.
EARLY_FINAL_TIME = (11, 30)


def _early_final(day: str) -> bool:
    """The early forecast for `day` is final: made with D's real load forecast or just before the auction."""
    path = early_path(day)
    if not path.exists():
        return False
    f = pd.read_csv(path, nrows=1)
    made = pd.Timestamp(f.generated_at.iloc[0]).tz_convert(config.TZ)
    with_load = "load_from_last_week" in f and not bool(f.load_from_last_week.iloc[0])
    return with_load or (made.hour, made.minute) >= EARLY_FINAL_TIME


def _in_retrain_window(day: str) -> bool:
    """10:00 Berlin until shortly before the auction: retrain every run (about every 15 min)."""
    now = pd.Timestamp.now(tz=config.TZ)
    close = (pd.Timestamp(day) - pd.Timedelta(days=1)).tz_localize(config.TZ) \
        + pd.Timedelta(hours=config.AUCTION_CLOSE_HOUR)
    return close - pd.Timedelta(hours=2) <= now < close - pd.Timedelta(minutes=RETRAIN_STOP_MINUTES)


def cmd_early_pending(args) -> int:
    """Exit 0 while the job should stay alive and retrain again (daily-forecast.yml), else 1."""
    pending = _in_retrain_window(args.day or _tomorrow())
    print("in the pre-auction window: retrain again in 15 minutes" if pending else "outside the window")
    return 0 if pending else 1


# The last retrain starts at least this long before the 12:00 auction (a run takes ~3 min).
RETRAIN_STOP_MINUTES = 15


def _auction_closed(day: str) -> bool:
    close = (pd.Timestamp(day) - pd.Timedelta(days=1)).tz_localize(config.TZ) \
        + pd.Timedelta(hours=config.AUCTION_CLOSE_HOUR)
    return pd.Timestamp.now(tz=config.TZ) >= close


def _notify_once(day: str) -> None:
    """Send the day's forecast to Telegram once: the early one, or the late one if no early exists."""
    from . import notify
    if notify.already_sent(day) or not notify.credentials():
        return
    path, early = _sent_version(day)
    if path is None:
        return
    if early and not _early_final(day) and not _auction_closed(day):
        print(f"early forecast for {day} is the overnight backup; sending the late-morning one")
        return
    risk = None
    try:  # expected RMSE of this forecast (pricefc/rmse_risk.py); optional
        from . import rmse_risk
        risk = rmse_risk.expected(path, day)
        print(f"expected RMSE for {day}: {risk['expected']:.1f}% ({risk['low']:.1f}–{risk['high']:.1f}%)")
    except Exception as e:
        print(f"expected RMSE failed: {type(e).__name__}: {e}")
    try:
        if notify.send_forecast(path, day, early, risk=risk):
            notify.mark_sent(day)
    except Exception as e:  # a messaging problem must not fail the forecast job
        print(f"Telegram failed: {type(e).__name__}: {e}")


def _sent_version(day: str):
    """The forecast file that went to Telegram for a day: early if there is one."""
    path, early = early_path(day), True
    if not path.exists():
        path, early = forecast_path(day), False
    return (path, early) if path.exists() else (None, early)


def _report_results() -> None:
    """Once the auction result is known, send how the forecast sent for that day did."""
    from . import notify
    if not notify.credentials():
        return
    from . import rmse_risk
    history, reported = None, False
    expected = rmse_risk.logged_expected()
    for day in notify.sent_days():
        if notify.already_sent(day, notify.RESULTS_SENT_FILE):
            continue
        path, early = _sent_version(day)
        if path is None:
            continue
        if history is None:
            history = data.load_history()
        f = pd.read_csv(path)
        actual = history.price.reindex(pd.to_datetime(f.time, utc=True))
        if actual.isna().any():
            continue  # auction result not published yet
        try:
            if notify.send_result(path, actual.to_numpy(), day, early, risk=expected.get(day)):
                notify.mark_sent(day, notify.RESULTS_SENT_FILE)
                reported = True
        except Exception as e:  # a messaging problem must not fail the forecast job
            print(f"Telegram report failed: {type(e).__name__}: {e}")
    if reported:  # once a day, with the new day's report: RMSE of the last 10 days
        try:
            notify.send_rmse_days(rmse_risk.last_days(10))
        except Exception as e:
            print(f"Telegram RMSE chart failed: {type(e).__name__}: {e}")


def cmd_notify(args) -> int:
    from . import notify
    if args.test:
        notify.send_test()
    day = args.day
    if not day:
        files = sorted(config.EARLY_DIR.glob("????-??-??.csv")) or sorted(config.FORECAST_DIR.glob("????-??-??.csv"))
        if not files:
            print("no forecast file to send")
            return 0
        day = files[-1].stem
    path, early = early_path(day), True
    if not path.exists():
        path, early = forecast_path(day), False
    notify.send_forecast(path, day, early)
    return 0


def cmd_backtest(args) -> None:
    history = data.load_history()
    pred = backtest.walk_forward(history, args.start, args.end,
                                 retrain_every=args.retrain_every,
                                 half_life_days=args.half_life or None,
                                 fixed_train=args.fixed)
    print(backtest.score(pred))
    print(backtest.monthly(pred).to_string())


def cmd_tune(args) -> int:
    from . import tuning
    tuning.tune(data.with_archive(data.load_history(), "history"), days=args.days, n=args.candidates,
                retrain_every=args.retrain_every, min_gain=args.min_gain,
                budget_minutes=args.budget_minutes)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pricefc")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update")
    f = sub.add_parser("forecast")
    f.add_argument("--day", help="local date YYYY-MM-DD (default: tomorrow)")
    f.add_argument("--allow-missing", action="store_true",
                   help="exit 0 if tomorrow's inputs are not published yet")
    f.add_argument("--replace", action="store_true",
                   help="replace an existing forecast file for the day (old one stays in archive/)")
    e = sub.add_parser("early")
    e.add_argument("--day", help="local date YYYY-MM-DD (default: tomorrow)")
    e.add_argument("--force", action="store_true", help="run even after the auction closed")
    e.add_argument("--offline", action="store_true", help="use data/weather.csv as is")
    sub.add_parser("evaluate")
    n = sub.add_parser("notify", help="send a forecast to Telegram (manual / test)")
    n.add_argument("--day", help="local date YYYY-MM-DD (default: latest forecast)")
    n.add_argument("--test", action="store_true", help="send a connection test message first")
    w = sub.add_parser("early-pending", help="exit 0 while in the 10:00-12:00 Berlin retrain window")
    w.add_argument("--day", help=argparse.SUPPRESS)
    d = sub.add_parser("daily")
    d.add_argument("--day", help=argparse.SUPPRESS)
    b = sub.add_parser("backtest")
    b.add_argument("--start", required=True)
    b.add_argument("--end", required=True)
    b.add_argument("--retrain-every", type=int, default=1)
    b.add_argument("--half-life", type=float, default=config.HALF_LIFE_DAYS,
                   help="recency half-life in days (0 = no weighting)")
    b.add_argument("--fixed", action="store_true", help="train once, never retrain")
    t = sub.add_parser("tune", help="self-improvement round (see pricefc/tuning.py)")
    t.add_argument("--days", type=int, default=182, help="walk-forward evaluation period")
    t.add_argument("--candidates", type=int, default=30)
    t.add_argument("--retrain-every", type=int, default=7)
    t.add_argument("--min-gain", type=float, default=0.02, help="required RMSE improvement (0.02 = 2%%)")
    t.add_argument("--budget-minutes", type=float, default=40)
    args = p.parse_args(argv)
    handler = {"update": cmd_update, "forecast": cmd_forecast, "early": cmd_early, "notify": cmd_notify, "evaluate": cmd_evaluate,
               "daily": cmd_daily, "early-pending": cmd_early_pending, "backtest": cmd_backtest, "tune": cmd_tune}[args.cmd]
    return handler(args) or 0


if __name__ == "__main__":
    sys.exit(main())
