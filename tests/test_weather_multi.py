import numpy as np
import pandas as pd

from pricefc import model, weather, weather_multi
from pricefc.features import build

from test_pipeline import synthetic_history
from test_weather import fake_weather


def fake_raw(hist, models=weather_multi.MODELS, drop_day=None):
    rng = np.random.default_rng(2)
    n = len(hist)
    raw = {}
    for m in models:
        cols = {}
        ws = (hist.wind_on / 1000).clip(lower=0) ** (1 / 3) * 10
        for k in range(len(weather_multi.LAND)):
            cols[f"L_wind_speed_100m_{k}"] = ws + rng.normal(0, 1, n)
            cols[f"L_shortwave_radiation_{k}"] = hist.solar / 40 + rng.normal(0, 5, n)
            cols[f"L_cloud_cover_{k}"] = 50.0
        for k in range(len(weather_multi.OFFSHORE)):
            cols[f"O_wind_speed_100m_{k}"] = (hist.wind_off / 500).clip(lower=0) ** (1 / 3) * 12
        df = pd.DataFrame(cols, index=hist.index)
        if drop_day is not None:
            s, e = model.day_bounds(drop_day)
            df.loc[(df.index >= s) & (df.index < e)] = np.nan
        raw[m] = df
    return raw


def test_aggregate_has_weighted_inputs_mean_and_spread():
    hist = synthetic_history()
    a = weather_multi.aggregate(fake_raw(hist))
    for key in ["ens|wind|DE", "ens|rad|DE", "ens|off|DE", "spr|wind|DE", "icon_seamless|wind|TenneT"]:
        assert key in a and a[key].notna().any()
    assert a["ens|wind|DE"].between(0, 1).all()  # power-curve share


def test_covers_and_early_inputs_with_multi():
    hist = synthetic_history()
    day = "2026-10-30"
    a = weather_multi.aggregate(fake_raw(hist))
    assert weather_multi.covers(a, day)
    assert not weather_multi.covers(weather_multi.aggregate(fake_raw(hist, drop_day=day)), day)
    inputs, _ = weather.early_inputs(hist, fake_weather(hist), day, multi=a)
    feats = build(inputs)
    start, end = model.day_bounds(day)
    pred = model.predict_day(model.train(feats, start), feats, day)
    assert len(pred) == 24 and pred.forecast.notna().all()
    d = inputs[(inputs.index >= start) & (inputs.index < end)]
    assert d.price.isna().all() and (d.solar >= 0).all()
