import numpy as np
import pandas as pd

from pricefc import notify, rmse_risk


def sample(day="2026-12-01", level=200.0, wind=20000.0, band=40.0):
    t = pd.date_range(day, periods=24, freq="h", tz="Europe/Berlin")
    fc = [level + 50 * (17 <= h.hour <= 20) for h in t]
    return pd.DataFrame({
        "time": t.strftime("%Y-%m-%d %H:%M%z"),
        "forecast": fc, "baseline": [x - 10 for x in fc],
        "p_negative": 0.0,
        "price_p10": [x - band / 2 for x in fc], "price_p90": [x + band / 2 for x in fc],
        "load_mw": 55000.0, "wind_on_mw": wind * 0.7, "wind_off_mw": wind * 0.3,
        "solar_mw": 1000.0, "residual_load_mw": 55000.0 - wind,
    })


def test_rmse_pct_uses_the_median_price_with_a_floor():
    assert abs(rmse_risk.rmse_pct([110, 90, 100], [100, 100, 100]) - 100 * (200 / 3) ** 0.5 / 100) < 1e-9
    # median of 1 EUR/MWh would blow up the percentage: floored at 20
    assert abs(rmse_risk.rmse_pct([11, -9], [1, 1]) - 100 * 10 / 20) < 1e-9


def test_day_features_read_the_forecast_file():
    r = rmse_risk.day_features(sample(band=40))
    assert set(rmse_risk.FEATURES) <= set(r)
    assert abs(r["band_rel"] - 40 / 200) < 1e-9
    assert abs(r["evening_rel"] - 250 / 200) < 1e-9
    assert abs(r["wind_share"] - 20000 / 55000) < 1e-9


def _table(n=900, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, day in enumerate(pd.date_range("2023-01-01", periods=n, freq="D")):
        band = rng.uniform(10, 120)
        r = rmse_risk.day_features(sample(day.date().isoformat(), band=band, wind=rng.uniform(1000, 40000)))
        r.update(date=day.date().isoformat(), rmse_pct=8 * band / 40 * np.exp(rng.normal(0, 0.2)))
        rows.append(r)
    return pd.DataFrame(rows).set_index("date")


def test_model_ranks_wide_band_days_as_riskier_and_gives_a_range():
    m = rmse_risk.Model(_table())
    calm = m.predict(rmse_risk.day_features(sample(band=20)))
    wild = m.predict(rmse_risk.day_features(sample(band=110)))
    assert wild["expected"] > 2 * calm["expected"]
    for p in (calm, wild):
        assert p["low"] < p["expected"] < p["high"]


def test_forecast_and_report_show_expected_error():
    f = sample()
    risk = {"expected": 12.0, "low": 8.0, "high": 20.0}
    text = notify.summary(f, "2026-12-01", early=True, risk=risk)
    assert "حدود ۲۴ €/MWh، یعنی ۱۲٪" in text and "about 24 €/MWh, 12%" in text and "۸ تا ۲۰٪" in text
    assert "12% of the median price, likely range 8–20%" in text
    actual = [x + 30 for x in f.forecast]  # RMSE 30 on a median of 230: 13 %
    text = notify.result_summary(f, actual, "2026-12-01", early=True, risk=risk)
    assert "inside the range" in text and "داخل بازه" in text
    assert "about" not in notify.summary(f, "2026-12-01", early=True)


def test_last_days_and_chart(monkeypatch, tmp_path):
    from pricefc import config, data
    early = tmp_path / "early"
    early.mkdir()
    monkeypatch.setattr(config, "EARLY_DIR", early)
    monkeypatch.setattr(config, "FORECAST_DIR", tmp_path)
    monkeypatch.setattr(notify, "SENT_FILE", tmp_path / "sent.txt")
    monkeypatch.setattr(rmse_risk, "LOG_FILE", tmp_path / "rmse_expected.csv")
    prices = []
    for i, day in enumerate(pd.date_range("2026-11-20", periods=12, freq="D")):
        d = day.date().isoformat()
        f = sample(d)
        f.to_csv(early / f"{d}.csv", index=False)
        notify.mark_sent(d)
        prices.append(pd.Series([x + i for x in f.forecast], index=pd.to_datetime(f.time, utc=True)))
    monkeypatch.setattr(data, "load_history", lambda: pd.DataFrame({"price": pd.concat(prices)}))
    monkeypatch.setattr(rmse_risk, "load_table", lambda: _table(400))
    rmse_risk.expected(early / "2026-12-01.csv", "2026-12-01")
    rmse_risk.expected(early / "2026-12-01.csv", "2026-12-01")  # logged once
    assert len(pd.read_csv(rmse_risk.LOG_FILE)) == 1
    days = rmse_risk.last_days(10)
    assert list(days.index) == [d.date().isoformat() for d in pd.date_range("2026-11-22", periods=10)]
    assert days.expected.notna().sum() == 1 and days.rmse_pct.iloc[-1] > days.rmse_pct.iloc[0]
    assert rmse_risk.chart(days)[:8] == b"\x89PNG\r\n\x1a\n"
    assert "10 days" in notify.rmse_days_caption(days)
