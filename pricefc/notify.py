"""Send the daily forecast to Telegram: a short summary, a chart and the CSV.

Needs the environment variables TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (GitHub repo
secrets in the workflow). Without them nothing is sent and nothing fails.
Each day is sent once; sent days are listed in forecasts/telegram_sent.txt.
"""

import io
import os

import pandas as pd
import requests

from . import config

SENT_FILE = config.FORECAST_DIR / "telegram_sent.txt"
API = "https://api.telegram.org/bot{token}/{method}"
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def credentials():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return (token, chat) if token and chat else None


def already_sent(day: str) -> bool:
    return SENT_FILE.exists() and day in SENT_FILE.read_text().split()


def mark_sent(day: str) -> None:
    SENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SENT_FILE.open("a") as f:
        f.write(day + "\n")


def _fa(x, digits=1) -> str:
    return f"{x:,.{digits}f}".translate(FA_DIGITS)


def _hour(t: str) -> str:
    return t[11:16].translate(FA_DIGITS)


def summary(f: pd.DataFrame, day: str, early: bool) -> str:
    kind = "زودهنگام (قبل از حراج)" if early else "مرجع (بعد از حراج)"
    lines = [f"⚡ پیش‌بینی قیمت برق آلمان برای {day.translate(FA_DIGITS)}", f"نسخه: {kind}", "",
             f"میانگین: {_fa(f.forecast.mean())} €/MWh",
             f"کمترین: {_fa(f.forecast.min())} (ساعت {_hour(f.time[f.forecast.idxmin()])})",
             f"بیشترین: {_fa(f.forecast.max())} (ساعت {_hour(f.time[f.forecast.idxmax()])})"]
    if "p_negative" in f:
        risky = f[f.p_negative >= 0.5]
        if len(risky):
            lines += ["", f"🔻 خطر قیمت منفی در {str(len(risky)).translate(FA_DIGITS)} ساعت: "
                      f"{_hour(risky.time.iloc[0])} تا {_hour(risky.time.iloc[-1])}",
                      f"بدترین حالت محتمل (p10): {_fa(risky.price_p10.min())} €/MWh"]
        else:
            lines += ["", "✅ خطر قیمت منفی: هیچ ساعتی بالای ۵۰٪ نیست"]
    if "residual_load_mw" in f:
        i = f.residual_load_mw.idxmax()
        j = f.residual_load_mw.idxmin()
        lines += ["", f"بیشترین مصرف باقیمانده: {_fa(f.residual_load_mw[i] / 1000)} گیگاوات (ساعت {_hour(f.time[i])})",
                  f"کمترین مصرف باقیمانده: {_fa(f.residual_load_mw[j] / 1000)} گیگاوات (ساعت {_hour(f.time[j])})"]
    if early and "load_from_last_week" in f and bool(f.load_from_last_week.iloc[0]):
        lines += ["", "ℹ️ پیش‌بینی مصرف SMARD هنوز منتشر نشده بود؛ از مصرف هفته قبل استفاده شد."]
    return "\n".join(lines)


def chart(f: pd.DataFrame, day: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hours = [t[11:16] for t in f.time]
    x = range(len(f))
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    if {"price_p10", "price_p90"} <= set(f.columns):
        ax.fill_between(x, f.price_p10, f.price_p90, color="#0B7A84", alpha=0.15, label="p10–p90 range")
    ax.plot(x, f.baseline, color="#C27A22", lw=1.5, ls="--", label="yesterday (baseline)")
    ax.plot(x, f.forecast, color="#0B7A84", lw=2.5, marker="o", ms=3.5, label="forecast")
    ax.axhline(0, color="#888", lw=0.8)
    if "p_negative" in f:
        for k, i in enumerate(i for i, p in enumerate(f.p_negative) if p >= 0.5):
            ax.axvspan(i - 0.5, i + 0.5, color="#5B47A8", alpha=0.10, lw=0,
                       label="negative-price risk ≥ 50%" if k == 0 else None)
    ax.set_xticks(list(x)[::2], hours[::2], rotation=0, fontsize=8)
    ax.set_ylabel("€/MWh")
    ax.set_title(f"German day-ahead price forecast · {day}", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#ddd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _call(token, method, data, files=None):
    r = requests.post(API.format(token=token, method=method), data=data, files=files, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Telegram {method} failed: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


def send_forecast(path, day: str, early: bool, creds=None) -> bool:
    creds = creds or credentials()
    if not creds:
        print("Telegram: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set, skipping")
        return False
    token, chat = creds
    f = pd.read_csv(path)
    _call(token, "sendMessage", {"chat_id": chat, "text": summary(f, day, early)})
    _call(token, "sendPhoto", {"chat_id": chat}, files={"photo": (f"{day}.png", chart(f, day), "image/png")})
    with open(path, "rb") as fh:
        _call(token, "sendDocument", {"chat_id": chat}, files={"document": (f"forecast_{day}.csv", fh, "text/csv")})
    print(f"Telegram: sent forecast for {day}")
    return True


def send_test(creds=None) -> None:
    creds = creds or credentials()
    if not creds:
        raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set")
    token, chat = creds
    _call(token, "sendMessage", {"chat_id": chat,
                                 "text": "✅ اتصال ربات پیش‌بینی قیمت برق برقرار است. از فردا هر روز پیش‌بینی ارسال می‌شود."})
    print("Telegram: test message sent")
