import pandas as pd

from pricefc import notify


def sample():
    t = pd.date_range("2026-06-07", periods=24, freq="h", tz="Europe/Berlin")
    fc = [50 - 60 * (9 <= h.hour <= 15) for h in t]
    return pd.DataFrame({
        "time": t.strftime("%Y-%m-%d %H:%M%z"),
        "forecast": fc, "baseline": [x + 5 for x in fc],
        "p_negative": [0.9 if x < 0 else 0.01 for x in fc],
        "price_p10": [x - 20 for x in fc], "price_p90": [x + 20 for x in fc],
        "residual_load_mw": [20000 - 30000 * (x < 0) for x in fc],
        "load_from_last_week": False,
    })


def test_summary_mentions_negative_hours_and_peak_residual_load():
    text = notify.summary(sample(), "2026-06-07", early=True)
    assert "قیمت منفی در ۷ ساعت" in text
    assert "۰۹:۰۰ تا ۱۵:۰۰" in text
    assert "زودهنگام" in text and "باقیمانده" in text
    assert "Negative-price risk in 7 hours: 09:00 to 15:00" in text


def test_chart_is_a_png():
    assert notify.chart(sample(), "2026-06-07")[:8] == b"\x89PNG\r\n\x1a\n"


def test_send_is_skipped_without_secrets(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    path = tmp_path / "2026-06-07.csv"
    sample().to_csv(path, index=False)
    assert notify.send_forecast(path, "2026-06-07", True) is False


def test_send_posts_message_photo_and_csv(monkeypatch, tmp_path):
    calls = []

    class R:
        ok = True

        def json(self):
            return {"ok": True}

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append((url.rsplit("/", 1)[1], data["chat_id"], sorted(files or {})))
        return R()

    monkeypatch.setattr(notify.requests, "post", fake_post)
    path = tmp_path / "2026-06-07.csv"
    sample().to_csv(path, index=False)
    assert notify.send_forecast(path, "2026-06-07", True, creds=("TOKEN", "42"))
    assert [c[0] for c in calls] == ["sendMessage", "sendPhoto", "sendDocument"]
    assert all(c[1] == "42" for c in calls)


def test_sent_days_are_remembered(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, "SENT_FILE", tmp_path / "sent.txt")
    assert not notify.already_sent("2026-06-07")
    notify.mark_sent("2026-06-07")
    assert notify.already_sent("2026-06-07")


def test_result_report_scores_against_actual_prices():
    f = sample()
    actual = [x + 4 for x in f.forecast]
    s = notify.accuracy(f, actual)
    assert round(s["mae"], 6) == 4 and s["inside_range"] == 24
    text = notify.result_summary(f, actual, "2026-06-07", early=True)
    assert "قیمت واقعی" in text and "زودهنگام" in text and "۲۴" in text
    assert "Forecast for 2026-06-07 vs actual" in text and "24 of 24" in text
    assert notify.result_chart(f, actual, "2026-06-07")[:8] == b"\x89PNG\r\n\x1a\n"


def test_report_sent_once_after_prices_are_known(monkeypatch, tmp_path):
    from pricefc import cli, config, data
    f = sample()
    early_dir = tmp_path / "early"
    early_dir.mkdir()
    f.to_csv(early_dir / "2026-06-07.csv", index=False)
    monkeypatch.setattr(config, "EARLY_DIR", early_dir)
    monkeypatch.setattr(config, "FORECAST_DIR", tmp_path)
    monkeypatch.setattr(notify, "SENT_FILE", tmp_path / "sent.txt")
    monkeypatch.setattr(notify, "RESULTS_SENT_FILE", tmp_path / "results.txt")
    notify.mark_sent("2026-06-07")
    idx = pd.to_datetime(f.time, utc=True)
    hist = pd.DataFrame({"price": list(f.forecast + 3)}, index=idx)
    monkeypatch.setattr(data, "load_history", lambda: hist)
    monkeypatch.setattr(notify, "credentials", lambda: ("T", "1"))
    sent = []
    monkeypatch.setattr(notify, "send_result", lambda path, a, day, early, risk=None: sent.append((day, early)) or True)
    charts = []
    monkeypatch.setattr(notify, "send_rmse_days", lambda days: charts.append(len(days)) or True)
    cli._report_results()
    cli._report_results()
    assert sent == [("2026-06-07", True)]
    assert len(charts) == 1  # the RMSE chart of the last days goes out with the new report


def test_no_report_before_auction_result(monkeypatch, tmp_path):
    from pricefc import cli, config, data
    f = sample()
    monkeypatch.setattr(config, "EARLY_DIR", tmp_path / "none")
    monkeypatch.setattr(config, "FORECAST_DIR", tmp_path)
    f.to_csv(tmp_path / "2026-06-07.csv", index=False)
    monkeypatch.setattr(notify, "SENT_FILE", tmp_path / "sent.txt")
    monkeypatch.setattr(notify, "RESULTS_SENT_FILE", tmp_path / "results.txt")
    notify.mark_sent("2026-06-07")
    idx = pd.to_datetime(f.time, utc=True)[:10]
    monkeypatch.setattr(data, "load_history", lambda: pd.DataFrame({"price": 1.0}, index=idx))
    monkeypatch.setattr(notify, "credentials", lambda: ("T", "1"))
    sent = []
    monkeypatch.setattr(notify, "send_result", lambda *a: sent.append(a) or True)
    cli._report_results()
    assert sent == []


def test_long_report_is_sent_as_message_plus_photo(monkeypatch, tmp_path):
    calls = []

    class R:
        ok = True

        def json(self):
            return {"ok": True}

    monkeypatch.setattr(notify.requests, "post",
                        lambda url, data=None, files=None, timeout=None: calls.append((url.rsplit("/", 1)[1], data)) or R())
    path = tmp_path / "2026-06-07.csv"
    f = sample()
    f.to_csv(path, index=False)
    assert notify.send_result(path, [x + 4 for x in f.forecast], "2026-06-07", True, creds=("T", "1"))
    assert all(len(d.get("caption", "")) <= 1024 for _, d in calls)
    assert "English" not in str(calls) and any("vs actual" in str(d) for _, d in calls)


def test_accuracy_reports_rmse():
    import pandas as pd
    from pricefc import notify
    f = pd.DataFrame({"forecast": [10.0, 20.0, 30.0, 40.0], "baseline": [0.0] * 4,
                      "time": ["2026-11-30 00:00+0100"] * 4})
    s = notify.accuracy(f, [10.0, 20.0, 30.0, 0.0])
    assert abs(s["rmse"] - 20.0) < 1e-9          # sqrt(40**2 / 4)
    assert abs(s["rmse_pct_median"] - 100 * 20 / 15) < 1e-9


def test_summary_and_report_show_three_price_states():
    f = sample()
    f["p_zero"] = [0.3 if h == 8 else 0.01 for h in range(24)]
    f["p_negative"] = [0.4 if h == 8 else p for h, p in enumerate(f.p_negative)]
    f["p_positive"] = 1 - f.p_negative - f.p_zero
    text = notify.summary(f, "2026-06-07", early=False)
    assert "دقیقاً صفر" in text and "ساعت ۰۸:۰۰ (۳۰٪)" in text
    assert "قیمت صفر یا منفی محتمل (≥ ۵۰٪) در ۸ ساعت: ۰۸:۰۰ تا ۱۵:۰۰" in text
    assert "Highest chance of exactly 0: 08:00 (30%)" in text
    assert "Zero or negative price likely (≥ 50%) in 8 hours: 08:00 to 15:00" in text
    assert notify.chart(f, "2026-06-07")[:8] == b"\x89PNG\r\n\x1a\n"
    actual = list(f.forecast)
    actual[8] = 0.0
    s = notify.accuracy(f, actual)
    assert s["zero_hours"] == 1 and s["zero_in_flagged"] == 1
    assert "Exactly-zero hours: 1, of which flagged zero-or-negative: 1" in \
        notify.result_summary(f, actual, "2026-06-07", early=False)
