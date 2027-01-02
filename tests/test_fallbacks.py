"""Backups for missing inputs: load of a similar day, neighbour prices from SMARD."""

import numpy as np
import pandas as pd
import pytest

from pricefc import config, load_fallback, market, model, notify


def _hours(day):
    s, e = model.day_bounds(day)
    return pd.date_range(s, e, freq="h", inclusive="left")


def _load_by_day(start, end):
    """Load = 1000 * local day of year + local hour, so the source day can be read back."""
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    loc = idx.tz_convert(config.TZ)
    return pd.Series(loc.dayofyear * 1000.0 + loc.hour, index=idx)


@pytest.mark.parametrize("day, source", [
    ("2027-01-02", "2026-12-19"),  # Saturday: not Boxing Day, not earlier holidays
    ("2026-12-17", "2026-12-10"),  # ordinary Thursday: last week
    ("2026-12-25", "2026-12-20"),  # holiday: latest Sunday
    ("2026-12-28", "2026-12-24"),  # between the holidays
    ("2026-10-31", "2026-10-24"),  # ordinary Saturday after the DST change window
])
def test_similar_day_load(day, source):
    load = _load_by_day("2026-09-01", pd.Timestamp(day) - pd.Timedelta(hours=1))
    got = load_fallback.similar_day_load(load, day, _hours(day))
    assert got.notna().all()
    assert set((got // 1000).astype(int)) == {pd.Timestamp(source).dayofyear}


def test_similar_day_load_keeps_clock_time_over_dst():
    for day in ("2026-10-25", "2026-10-27", "2027-03-28", "2027-03-30"):
        load = _load_by_day("2026-09-01", pd.Timestamp(day) - pd.Timedelta(hours=1))
        hours = _hours(day)
        got = load_fallback.similar_day_load(load, day, hours)
        assert got.notna().all()
        assert (got % 1000 == hours.tz_convert(config.TZ).hour).all()


def test_easter_holidays():
    assert pd.Timestamp("2026-04-03") in load_fallback.holidays(2026)  # Good Friday
    assert pd.Timestamp("2027-03-29") in load_fallback.holidays(2027)  # Easter Monday


def _market(now):
    idx = pd.date_range(now.normalize() - pd.Timedelta(days=20), periods=18 * 24, freq="h")
    return pd.DataFrame({**{f"p_{z}": 50.0 for z in market.ZONES}, "flow_sum": 1.0}, index=idx)


def test_smard_fills_neighbour_prices_when_energy_charts_is_down(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    old = _market(now)
    monkeypatch.setattr(market, "MARKET_FILE", tmp_path / "market.csv")
    monkeypatch.setattr(market, "FUEL_FILE", tmp_path / "fuel.csv")
    old.to_csv(tmp_path / "market.csv")

    def down(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(market, "fetch_hourly", down)
    monkeypatch.setattr(market, "fetch_daily", down)
    idx = pd.date_range(now.normalize() - pd.Timedelta(days=12), periods=15 * 24, freq="h")
    monkeypatch.setattr(market, "fetch_smard_prices", lambda since: pd.DataFrame(
        {f"p_{z}": 70.0 for z in market.ZONES}, index=idx))
    hourly, _ = market.update(old.index.min())
    stored, _ = market.load()
    for h in (hourly, stored):
        assert (h.loc[old.index, "p_FR"] == 50).all()      # Energy-Charts values are kept
        assert h["p_FR"].iloc[-1] == 70 and h.index.max() == idx.max()
    # Flows are still missing, so the next Energy-Charts read starts before the outage.
    assert market._since(stored) == old.index.max() - pd.Timedelta(days=7)


def test_no_smard_call_without_gaps(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    idx = pd.date_range(now.normalize() - pd.Timedelta(days=12), periods=15 * 24, freq="h")
    full = pd.DataFrame({f"p_{z}": 50.0 for z in market.ZONES}, index=idx)
    monkeypatch.setattr(market, "fetch_smard_prices", lambda since: pytest.fail("not needed"))
    assert market._fill_prices(full, now) is full


def test_low_price_day_gets_a_note():
    f = pd.DataFrame({"time": [f"2027-01-01 {h:02d}:00+0100" for h in range(4)],
                      "forecast": [30.0] * 4, "baseline": [90.0] * 4})
    text = notify.result_summary(f, np.array([1.0, 2, 3, 100]), "2027-01-01", True)
    assert "median price was only 2.5" in text and "میانهٔ قیمت این روز فقط" in text
    assert "median price was only" not in notify.result_summary(f, [50.0] * 4, "2027-01-01", True)
