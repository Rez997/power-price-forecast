import numpy as np
import pandas as pd

from pricefc import model, weather
from pricefc.features import CORE_FEATURES, FEATURES, build

from test_pipeline import synthetic_history


def fake_weather(hist):
    rng = np.random.default_rng(1)
    n = len(hist)
    return pd.DataFrame({
        "on_wind_speed_100m_0": (hist.wind_on / 1000).clip(lower=0) ** (1 / 3) + rng.normal(0, .1, n),
        "off_wind_speed_100m_0": (hist.wind_off / 500).clip(lower=0) ** (1 / 3),
        "sol_shortwave_radiation_0": hist.solar / 40,
        "sol_cloud_cover_0": 50.0,
    }, index=hist.index)


def test_early_inputs_hide_target_day_price_and_fill_missing_load():
    hist = synthetic_history()
    day = "2026-10-30"
    start, end = model.day_bounds(day)
    hours = (hist.index >= start) & (hist.index < end)
    hist_no_load = hist.copy()
    hist_no_load.loc[hours, "load"] = np.nan
    inputs, fallback = weather.early_inputs(hist_no_load, fake_weather(hist), day)
    d = inputs[(inputs.index >= start) & (inputs.index < end)]
    assert fallback
    assert d.price.isna().all()
    assert d.load.notna().all()
    assert inputs.index.max() < end  # nothing after the target day


def test_early_forecast_runs_end_to_end():
    hist = synthetic_history()
    day = "2026-10-30"
    inputs, fallback = weather.early_inputs(hist, fake_weather(hist), day)
    assert not fallback
    feats = build(inputs)
    start, _ = model.day_bounds(day)
    pred = model.predict_day(model.train(feats, start), feats, day)
    assert len(pred) == 24 and pred.forecast.notna().all()
    assert not feats.loc[pred.index, CORE_FEATURES].isna().any().any()
    assert set(FEATURES) <= set(feats.columns)
