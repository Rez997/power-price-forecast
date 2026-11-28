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
