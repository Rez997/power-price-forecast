import datetime as dt
import importlib.util
from pathlib import Path

import pytest
import requests

from pricefc import notify

spec = importlib.util.spec_from_file_location("watchdog", Path(__file__).parent.parent / "tools" / "watchdog.py")
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


@pytest.fixture
def files(monkeypatch, tmp_path):
    sent, results, alerts = tmp_path / "sent.txt", tmp_path / "results.txt", tmp_path / "alerts.txt"
    monkeypatch.setattr(watchdog, "SENT", sent)
    monkeypatch.setattr(watchdog, "RESULTS_SENT", results)
    monkeypatch.setattr(watchdog, "ALERTS", alerts)
    monkeypatch.setitem(watchdog.KINDS, "forecast", (sent,) + watchdog.KINDS["forecast"][1:])
    monkeypatch.setitem(watchdog.KINDS, "results", (results,) + watchdog.KINDS["results"][1:])
    texts = []
    monkeypatch.setattr(watchdog, "send", lambda text: texts.append(text) or True)
    return sent, results, alerts, texts


def at(hour, minute=0):
    return dt.datetime(2026, 12, 5, hour, minute, tzinfo=watchdog.TZ)


def test_nothing_due_in_the_morning(files):
    sent, results, alerts, texts = files
    sent.write_text("2026-12-05\n")
    results.write_text("2026-12-05\n")
    assert watchdog.main(at(9)) == 0
    assert texts == []


def test_missing_forecast_alerts_once_then_reports_fixed(files):
    sent, results, alerts, texts = files
    sent.write_text("2026-12-05\n")
    results.write_text("2026-12-05\n")
    assert watchdog.main(at(12, 45)) == 1
    assert len(texts) == 1 and "2026-12-06" in texts[0]
    assert watchdog.main(at(13)) == 1          # still missing: no second alert
    assert len(texts) == 1
    sent.write_text("2026-12-05\n2026-12-06\n")
    assert watchdog.main(at(13, 30)) == 0
    assert len(texts) == 2 and "✅" in texts[1]
    assert watchdog.main(at(14)) == 0          # "fixed" only once
    assert len(texts) == 2


def test_results_due_in_the_afternoon(files):
    sent, results, alerts, texts = files
    sent.write_text("2026-12-05\n2026-12-06\n")
    results.write_text("2026-12-05\n")
    assert watchdog.main(at(15)) == 0
    assert watchdog.main(at(15, 45)) == 1
    assert "2026-12-06" in texts[0]


def test_a_missed_yesterday_is_caught_today(files):
    sent, results, alerts, texts = files
    sent.write_text("2026-12-04\n")
    results.write_text("2026-12-04\n")
    assert watchdog.main(at(1)) == 1
    assert "2026-12-05" in texts[0]


def test_telegram_call_retries_server_errors(monkeypatch):
    replies = [503, 200]

    class R:
        def __init__(self, code):
            self.status_code, self.ok, self.text = code, code == 200, ""

        def json(self):
            return {"ok": True}

    monkeypatch.setattr(notify.requests, "post", lambda *a, **k: R(replies.pop(0)))
    assert notify._call("T", "sendMessage", {"chat_id": 1}, wait=(0,)) == {"ok": True}


def test_telegram_call_retries_network_errors_then_gives_up(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(notify.requests, "post", boom)
    with pytest.raises(RuntimeError):
        notify._call("T", "sendMessage", {"chat_id": 1}, wait=(0, 0))
    assert len(calls) == 3


def test_telegram_call_does_not_retry_a_bad_token(monkeypatch):
    calls = []

    class R:
        status_code, ok, text = 401, False, "Unauthorized"

    monkeypatch.setattr(notify.requests, "post", lambda *a, **k: calls.append(1) or R())
    with pytest.raises(RuntimeError):
        notify._call("T", "sendMessage", {"chat_id": 1}, wait=(0, 0))
    assert len(calls) == 1
