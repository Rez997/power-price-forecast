"""Delivery watchdog: alert on Telegram only when a daily message really did not go out.

Run at the end of every Daily forecast job, after the pipeline has had its own try:

    python tools/watchdog.py

It reads forecasts/telegram_sent.txt and forecasts/telegram_results_sent.txt and checks,
for today and tomorrow (Europe/Berlin), that

  * the forecast for day D went out by D-1 FORECAST_DEADLINE, and
  * the accuracy report for day D went out by D-1 RESULTS_DEADLINE.

Anything overdue gets one alert (listed in forecasts/telegram_alerts.txt so it is not
repeated), and the step fails so the run shows red. When an alerted item is sent later
by a following run, one short "fixed" message follows. Standard library only, so it
still works when the pipeline's own dependencies failed to install.
"""

import datetime as dt
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = ROOT / "forecasts"
SENT = FORECASTS / "telegram_sent.txt"
RESULTS_SENT = FORECASTS / "telegram_results_sent.txt"
ALERTS = FORECASTS / "telegram_alerts.txt"
TZ = ZoneInfo("Europe/Berlin")

# On D-1, Berlin time. The forecast goes out in the late morning (before the 12:00
# auction); the auction result is out ~12:45 and is reported by the next run after that.
FORECAST_DEADLINE = dt.time(12, 30)
RESULTS_DEADLINE = dt.time(15, 30)

KINDS = {
    "forecast": (SENT, FORECAST_DEADLINE, "پیش‌بینی", "forecast"),
    "results": (RESULTS_SENT, RESULTS_DEADLINE, "گزارش دقت (مقایسه با قیمت واقعی)", "accuracy report"),
}


def _days(path: Path) -> set:
    return set(path.read_text().split()) if path.exists() else set()


def _alerts() -> set:
    return {line.strip() for line in ALERTS.read_text().splitlines() if line.strip()} if ALERTS.exists() else set()


def overdue(now: dt.datetime) -> list:
    """(day, kind) pairs past their deadline and not sent, for today and tomorrow."""
    out = []
    today = now.date()
    for day in (today, today + dt.timedelta(days=1)):
        for kind, (file, deadline, _, _) in KINDS.items():
            due = dt.datetime.combine(day - dt.timedelta(days=1), deadline, TZ)
            if now >= due and day.isoformat() not in _days(file):
                out.append((day.isoformat(), kind))
    return out


def recovered() -> list:
    """Alerted items that have been sent since and not yet reported as fixed."""
    alerts = _alerts()
    out = []
    for line in alerts:
        parts = line.split()
        if len(parts) == 2 and f"{line} fixed" not in alerts:
            day, kind = parts
            if kind in KINDS and day in _days(KINDS[kind][0]):
                out.append((day, kind))
    return sorted(out)


def run_url() -> str:
    server, repo, run = (os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    if server and repo and run:
        return f"{server}/{repo}/actions/runs/{run}"
    return ""


def alert_text(items: list) -> str:
    fa = "\n".join(f"• {KINDS[k][2]} برای {d}" for d, k in items)
    en = "\n".join(f"• {KINDS[k][3]} for {d}" for d, k in items)
    url = run_url()
    workflow = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', 'Rez997/power-price-forecast')}" \
               "/actions/workflows/daily-forecast.yml"
    return (
        "⚠️ هشدار سیستم پیش‌بینی\n"
        f"این پیام(ها) تا مهلت ارسال نشد، با اینکه اجرای خودکار دوباره امتحان کرد:\n{fa}\n"
        "اجراهای بعدی خودشان دوباره تلاش می‌کنند. اگر عجله داری: Run workflow در لینک زیر.\n\n"
        f"⚠️ Forecast system alert — not sent by the deadline:\n{en}\n"
        + (f"\nThis run: {url}" if url else "")
        + f"\nRe-run: {workflow}"
    )


def fixed_text(items: list) -> str:
    fa = "، ".join(f"{KINDS[k][2]} {d}" for d, k in items)
    return f"✅ مشکل حل شد: {fa} ارسال شد.\n✅ Fixed: sent now."


def send(text: str, wait=(5, 20, 60)) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        print("watchdog: Telegram secrets not set, cannot alert")
        return False
    body = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    for attempt in range(len(wait) + 1):
        try:
            with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", body, timeout=60) as r:
                if json.load(r).get("ok"):
                    return True
        except Exception as e:  # network error or HTTP error
            print(f"watchdog: Telegram failed: {type(e).__name__}: {e}")
        if attempt < len(wait):
            time.sleep(wait[attempt])
    return False


def main(now: dt.datetime = None) -> int:
    now = now or dt.datetime.now(TZ)
    late = overdue(now)
    for day, kind in late:
        print(f"watchdog: OVERDUE {kind} for {day}")
    alerted = _alerts()
    new = [(d, k) for d, k in late if f"{d} {k}" not in alerted]
    marks = []
    if new and send(alert_text(new)):
        marks += [f"{d} {k}" for d, k in new]
    fixed = recovered()
    if fixed and send(fixed_text(fixed)):
        marks += [f"{d} {k} fixed" for d, k in fixed]
    if marks:
        ALERTS.parent.mkdir(parents=True, exist_ok=True)
        with ALERTS.open("a") as f:
            f.write("\n".join(marks) + "\n")
    if not late:
        print("watchdog: all daily messages delivered on time")
    return 1 if late else 0


if __name__ == "__main__":
    sys.exit(main())
