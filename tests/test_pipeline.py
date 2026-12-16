import time

import numpy as np
import pandas as pd
import pytest

from pricefc import config, model, smard
from pricefc.features import FEATURES, build


def synthetic_history(days=120, end="2026-11-02"):
    idx = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=days * 24, freq="h", inclusive="left")
    rng = np.random.default_rng(0)
    h = np.arange(len(idx))
    df = pd.DataFrame({
        "wind_on": 15000 + 8000 * np.sin(h / 50) + rng.normal(0, 500, len(idx)),
        "wind_off": 4000 + rng.normal(0, 300, len(idx)),
        "solar": np.clip(10000 * np.sin((idx.hour - 6) / 12 * np.pi), 0, None),
        "load": 50000 + 8000 * np.sin((idx.hour - 6) / 24 * 2 * np.pi),
    }, index=idx)
    resid = df.load - df.wind_on - df.wind_off - df.solar
    df["price"] = 0.004 * resid + rng.normal(0, 3, len(idx))
    return df[config.COLUMNS]


def test_day_bounds_handle_dst():
    for day, hours in [("2026-03-29", 23), ("2026-10-25", 25), ("2026-11-01", 24)]:
        s, e = model.day_bounds(day)
        assert (e - s) == pd.Timedelta(hours=hours)


def test_features_of_day_d_do_not_use_prices_of_day_d():
    hist = synthetic_history()
    start, end = model.day_bounds("2026-10-20")
    a = build(hist)
    changed = hist.copy()
    changed.loc[(changed.index >= start) & (changed.index < end), "price"] += 1000
    b = build(changed)
    rows = (a.index >= start) & (a.index < end)
    pd.testing.assert_frame_equal(a.loc[rows, FEATURES], b.loc[rows, FEATURES])


def test_train_and_predict_beats_baseline_on_synthetic_data():
    hist = synthetic_history()
    feats = build(hist)
    start, _ = model.day_bounds("2026-10-30")
    pred = model.predict_day(model.train(feats, start), feats, "2026-10-30")
    assert len(pred) == 24
    mae_model = (pred.forecast - pred.actual).abs().mean()
    mae_base = (pred.baseline - pred.actual).abs().mean()
    assert mae_model < mae_base


def test_predict_refuses_incomplete_day():
    hist = synthetic_history()
    feats = build(hist)
    with pytest.raises(ValueError):
        model.predict_day(model.train(feats, feats.index.max()), feats, "2026-11-05")


def test_recency_weights_halve_at_half_life():
    until = pd.Timestamp("2026-11-01", tz="UTC")
    idx = pd.DatetimeIndex([until - pd.Timedelta(days=90), until])
    w = model.recency_weights(idx, until, 90)
    assert w[0] == pytest.approx(0.5) and w[1] == pytest.approx(1.0)


class FakeSession:
    """Serves SMARD-shaped JSON: hourly data stops early, quarter hours continue."""

    def __init__(self):
        self.t0 = int(pd.Timestamp("2026-11-02", tz="UTC").timestamp() * 1000)

    def get(self, url, headers=None, timeout=None):
        hour, q = 3600_000, 900_000
        if url.endswith("index_hour.json") or url.endswith("index_quarterhour.json"):
            body = {"timestamps": [self.t0]}
        elif "_hour_" in url:
            body = {"series": [[self.t0, 10.0], [self.t0 + hour, None]]}
        else:  # quarter hours for the 2nd hour, plus an incomplete 3rd hour
            body = {"series": [[self.t0 + hour + i * q, 1.0 + i] for i in range(4)]
                    + [[self.t0 + 2 * hour, 5.0]]}
        return FakeResponse(body)


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_fetch_fills_missing_hours_from_complete_quarter_hours():
    since = pd.Timestamp("2026-11-02", tz="UTC")
    price = smard.fetch_series("price", since, FakeSession())   # mean of quarters
    load = smard.fetch_series("load", since, FakeSession())     # sum of quarters
    assert price.tolist() == [10.0, 2.5]
    assert load.tolist() == [10.0, 10.0]


def test_negative_risk_model_flags_low_residual_load_hours():
    from pricefc import negative
    hist = synthetic_history()
    hist["price"] -= hist.price.quantile(0.1)  # about 10 % negative hours
    feats = build(hist)
    start, end = model.day_bounds("2026-10-30")
    idx = feats.index[(feats.index >= start) & (feats.index < end)]
    risk = negative.predict(negative.train(feats, start), feats, idx)
    assert risk.p_negative.between(0, 1).all()
    assert (risk.price_p10 <= risk.price_p90).all()
    actual_neg = feats.price.reindex(idx) < 0
    assert (feats.price < 0).any()
    if actual_neg.any() and (~actual_neg).any():
        assert risk.p_negative[actual_neg].mean() > risk.p_negative[~actual_neg].mean()
    sd = negative.supply_demand(feats, idx)
    assert np.allclose(sd.residual_load_mw, sd.load_mw - sd.renewables_mw)


def test_negative_risk_model_without_any_negative_history():
    from pricefc import negative
    feats = build(synthetic_history())
    assert not (feats.price < 0).any()
    start, end = model.day_bounds("2026-10-30")
    idx = feats.index[(feats.index >= start) & (feats.index < end)]
    risk = negative.predict(negative.train(feats, start), feats, idx)
    assert (risk.p_negative == 0).all()


def test_energy_charts_fills_only_missing_prices():
    import pandas as pd
    from pricefc import energy_charts
    idx = pd.date_range("2026-11-29 23:00", periods=4, freq="h", tz="UTC")
    hist = pd.DataFrame({"price": [10.0, None, None, None], "load": 1.0}, index=idx[:4])
    ec = pd.Series([99.0, 20.0, 30.0, 40.0, 50.0], index=pd.date_range("2026-11-29 23:00", periods=5, freq="h", tz="UTC"))
    out = energy_charts.fill_missing_prices(hist, idx[0], idx[0] + pd.Timedelta(hours=5), ec)
    assert out.price.tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]


def test_tuning_promotes_only_clear_gains(tmp_path, monkeypatch):
    from pricefc import tuning
    monkeypatch.setattr(tuning, "ACTIVE_FILE", tmp_path / "active.json")
    monkeypatch.setattr(tuning, "LOG_FILE", tmp_path / "log.csv")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    hist = synthetic_history(days=150)
    # A deliberately weak active model: almost no trees.
    weak = {"half_life_days": 90, "window_days": None,
            "lgbm": {"n_estimators": 5, "learning_rate": 0.05, "num_leaves": 3, "min_child_samples": 50}}
    (tmp_path / "active.json").write_text(__import__("json").dumps(weak))
    s = tuning.tune(hist, days=20, n=4, retrain_every=10, seed=1)
    assert s["promoted"] and s["mae_best"] < s["mae_active"]
    assert tuning.active_settings()["lgbm"] != weak["lgbm"]
    # Running again from a good model: nothing beats it by 2 % in both halves forever,
    # and a non-promotion leaves the file untouched.
    before = (tmp_path / "active.json").read_text()
    s2 = tuning.tune(hist, days=20, n=2, retrain_every=10, seed=2, min_gain=0.99)
    assert not s2["promoted"]
    assert (tmp_path / "active.json").read_text() == before
    assert len(__import__("pandas").read_csv(tmp_path / "log.csv")) == 2


def test_train_uses_active_settings(tmp_path, monkeypatch):
    from pricefc import tuning
    monkeypatch.setattr(tuning, "ACTIVE_FILE", tmp_path / "active.json")
    (tmp_path / "active.json").write_text(
        '{"half_life_days": 30, "window_days": 60, "lgbm": {"n_estimators": 7}}')
    feats = build(synthetic_history())
    m = model.train(feats, model.day_bounds("2026-10-30")[0])
    assert [x.n_estimators for x in m.members] == [7, 7]
    assert [x.objective for x in m.members] == ["huber", "regression"]


def test_market_inputs_only_use_data_known_before_the_auction():
    """Neighbour prices from D-1, flows from D-2, gas/carbon from the D-2 settlement."""
    hist = synthetic_history()
    idx = hist.index
    hourly = pd.DataFrame({"p_FR": np.arange(len(idx), dtype=float), "flow_sum": 1.0,
                           "flow_france": 2.0}, index=idx)
    days = pd.date_range("2026-09-01", "2026-11-30", freq="D")
    daily = pd.DataFrame({"gas": np.arange(len(days), dtype=float) + 30, "co2": 70.0}, index=days)
    feats = build(hist, (hourly, daily))
    day = "2026-10-30"
    start, end = model.day_bounds(day)
    rows = feats[(feats.index >= start) & (feats.index < end)]
    # Changing anything from the auction day (D-1, 12:00) on must not change day D's inputs.
    cut = start - pd.Timedelta(hours=12)
    h2 = hourly.copy()
    h2.loc[h2.index >= cut - pd.Timedelta(hours=12)] = -999  # all of D-1 for flows, ...
    h2["p_FR"] = hourly.p_FR.where(hourly.index < start, -999)  # ... prices only from D on
    d2 = daily.copy()
    d2.loc[d2.index >= pd.Timestamp(day) - pd.Timedelta(days=1)] = 999
    feats2 = build(hist, (h2, d2))
    from pricefc.features import FLOW_FEATURES, FUEL_FEATURES, NEIGHBOUR_FEATURES
    cols = FUEL_FEATURES + NEIGHBOUR_FEATURES + FLOW_FEATURES
    pd.testing.assert_frame_equal(rows[cols], feats2.loc[rows.index, cols])
    assert rows.gas.iloc[0] == daily.gas[pd.Timestamp(day) - pd.Timedelta(days=2)]
    assert rows.FR_lag24.notna().all() and rows.flow_net_lag48.notna().all()


def test_forecast_file_is_kept_and_every_run_is_archived(tmp_path, monkeypatch):
    from pricefc import cli
    hist = synthetic_history(days=60)
    first = cli._run_forecast(hist, "2026-11-01", tmp_path)
    kept = (tmp_path / "2026-11-01.csv").read_text()
    changed = hist.copy()
    changed["wind_on"] = changed.wind_on * 1.5
    time.sleep(1.1)  # archive names carry the time to the second
    second = cli._run_forecast(changed, "2026-11-01", tmp_path)
    assert first == second == 0
    assert (tmp_path / "2026-11-01.csv").read_text() == kept
    assert len(list((tmp_path / "archive").glob("2026-11-01_*.csv"))) == 2
    cli._run_forecast(changed, "2026-11-01", tmp_path, replace=True)
    assert (tmp_path / "2026-11-01.csv").read_text() != kept


def test_early_final_needs_real_load_or_late_morning(tmp_path, monkeypatch):
    from pricefc import cli
    monkeypatch.setattr(config, "EARLY_DIR", tmp_path)

    def write(made, lastweek):
        pd.DataFrame({"time": ["2026-12-02 00:00+0100"], "forecast": [1.0],
                      "generated_at": [made], "load_from_last_week": [lastweek]}).to_csv(
            tmp_path / "2026-12-02.csv", index=False)

    assert not cli._early_final("2026-12-02")
    write("2026-12-01T01:32Z", True)       # 02:32 Berlin, last week's load
    assert not cli._early_final("2026-12-02")
    write("2026-12-01T06:00Z", False)      # SMARD load already published
    assert cli._early_final("2026-12-02")
    write("2026-12-01T09:30Z", True)       # 10:30 Berlin: keep waiting for SMARD load
    assert not cli._early_final("2026-12-02")
    write("2026-12-01T10:31Z", True)       # 11:31 Berlin: last chance before the auction
    assert cli._early_final("2026-12-02")


def test_v6_used_only_when_neighbour_forecasts_for_the_day_exist(tmp_path, monkeypatch):
    from pricefc import cli, entsoe
    from pricefc.features import NB_FC_FEATURES
    hist = synthetic_history(days=60)
    rng = np.random.default_rng(3)
    nb = pd.DataFrame({f"{z}_{k}": rng.normal(1000, 100, len(hist))
                       for z in entsoe.ZONES for k in ("load_fc", "res_fc")}, index=hist.index)
    feats = build(hist, None, nb)
    assert feats[NB_FC_FEATURES].iloc[-48:].notna().all().all()
    monkeypatch.setattr(entsoe, "load", lambda: nb)
    cli._run_forecast(hist, "2026-11-01", tmp_path)
    assert (pd.read_csv(tmp_path / "2026-11-01.csv").model == "v6").all()
    monkeypatch.setattr(entsoe, "load", lambda: nb[nb.index < pd.Timestamp("2026-10-31T12:00Z")])
    cli._run_forecast(hist, "2026-11-01", tmp_path / "b")
    assert (pd.read_csv(tmp_path / "b" / "2026-11-01.csv").model == "v5").all()


def test_band_is_ordered_and_calibrated_on_history():
    feats = build(synthetic_history())
    start, _ = model.day_bounds("2026-10-30")
    band = model.train_band(feats, start, half_life_days=None, window_days=None)
    rows = feats[(feats.index >= start)].head(24)
    lo, hi = band.predict(rows)
    assert len(lo) == 24 and (lo <= hi).all() and np.isfinite(band.adjust)
    p25, p50, p75 = band.predict_mid(rows)
    assert (lo <= p25).all() and (p25 <= p50).all() and (p50 <= p75).all() and (p75 <= hi).all()
    assert np.isfinite(band.mid_k) and band.mid_k > 0


def test_archive_fills_older_hours_and_live_data_wins(tmp_path, monkeypatch):
    from pricefc import data
    monkeypatch.setattr(data, "ARCHIVE_DIR", tmp_path)
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    pd.DataFrame({"price": [1.0, 2.0, 3.0, 4.0]}, index=idx.rename("time")).to_csv(tmp_path / "history.csv.gz")
    live = pd.DataFrame({"price": [30.0, 40.0, 50.0]}, index=idx[2:].append(idx[-1:] + pd.Timedelta(hours=1)))
    out = data.with_archive(live, "history")
    assert out.price.tolist() == [1.0, 2.0, 30.0, 40.0, 50.0]
    assert data.with_archive(live, "missing").equals(live)


def test_three_states_sum_to_one_and_keep_p_negative():
    from pricefc import negative, zero_price
    hist = synthetic_history()
    hist["price"] -= hist.price.quantile(0.1)
    # Clamp a band of low prices to exactly 0, like curtailing renewables do.
    hist.loc[hist.price.between(-1, 2), "price"] = 0.0
    feats = build(hist)
    assert (feats.price == 0).sum() > 20
    start, end = model.day_bounds("2026-10-30")
    idx = feats.index[(feats.index >= start) & (feats.index < end)]
    risk = negative.predict(negative.train(feats, start), feats, idx)
    st = zero_price.predict(zero_price.train(feats, start), feats, idx, risk.p_negative)
    assert np.allclose(risk.p_negative + st.p_zero + st.p_positive, 1)
    assert st.p_zero.between(0, 1).all() and (st.p_positive >= -1e-9).all()


def test_zero_model_without_any_zero_history():
    from pricefc import zero_price
    feats = build(synthetic_history())
    start, end = model.day_bounds("2026-10-30")
    idx = feats.index[(feats.index >= start) & (feats.index < end)]
    assert zero_price.train(feats, start) is None
    st = zero_price.predict(None, feats, idx, np.full(len(idx), 0.2))
    assert (st.p_zero == 0).all() and np.allclose(st.p_positive, 0.8)


def test_scarcity_inputs_ignore_later_days():
    from pricefc.features import SCARCITY_FEATURES
    hist = synthetic_history()
    start, end = model.day_bounds("2026-10-20")
    a = build(hist)
    changed = hist.copy()
    changed.loc[changed.index >= end, ["wind_on", "load"]] *= 3
    b = build(changed)
    rows = a.index[(a.index >= start) & (a.index < end)]
    pd.testing.assert_frame_equal(a.loc[rows, SCARCITY_FEATURES], b.loc[rows, SCARCITY_FEATURES])


def test_retrain_window_is_the_two_hours_before_the_auction(monkeypatch):
    from pricefc import cli

    def at(berlin):
        now = pd.Timestamp(berlin, tz=config.TZ)
        monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: now))
        return cli._in_retrain_window("2026-12-02")

    assert not at("2026-12-01 03:00")   # overnight backup only
    assert at("2026-12-01 10:00")
    assert at("2026-12-01 11:40")
    assert not at("2026-12-01 11:50")   # too close to the auction to start another
    assert not at("2026-12-01 12:05")   # auction closed
