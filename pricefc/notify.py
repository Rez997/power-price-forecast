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
RESULTS_SENT_FILE = config.FORECAST_DIR / "telegram_results_sent.txt"
API = "https://api.telegram.org/bot{token}/{method}"
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
# Exact-zero hours cannot be pinned down hour by hour (docs/zero_price.md: precision stays
# below ~15 % at any threshold), so there is no zero "alert"; the highest p_zero of the day
# is shown when it reaches ZERO_SHOW, and zero/negative hours are flagged together.
ZERO_SHOW = 0.05


def credentials():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return (token, chat) if token and chat else None


def already_sent(day: str, file=None) -> bool:
    file = file or SENT_FILE
    return file.exists() and day in file.read_text().split()


def mark_sent(day: str, file=None) -> None:
    file = file or SENT_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a") as f:
        f.write(day + "\n")


def sent_days() -> list:
    return SENT_FILE.read_text().split() if SENT_FILE.exists() else []


def _fa(x, digits=1) -> str:
    return f"{x:,.{digits}f}".translate(FA_DIGITS)


def _hour(t: str) -> str:
    return t[11:16].translate(FA_DIGITS)


def _states_fa(f: pd.DataFrame) -> list:
    pct = lambda x: _fa(100 * x, 0) + "٪"
    lines = ["", f"⚖️ سه حالت قیمت (میانگین روز): منفی {pct(f.p_negative.mean())} | "
             f"دقیقاً صفر {pct(f.p_zero.mean())} | مثبت {pct(f.p_positive.mean())}"]
    i = f.p_zero.idxmax()
    if f.p_zero[i] >= ZERO_SHOW:
        lines.append(f"بیشترین احتمال قیمت دقیقاً صفر: ساعت {_hour(f.time[i])} ({pct(f.p_zero[i])})")
    le0 = f[f.p_negative + f.p_zero >= 0.5]
    if len(le0):
        lines.append(f"قیمت صفر یا منفی محتمل (≥ ۵۰٪) در {str(len(le0)).translate(FA_DIGITS)} ساعت: "
                     f"{_hour(le0.time.iloc[0])} تا {_hour(le0.time.iloc[-1])}")
    return lines


def _states_en(f: pd.DataFrame) -> list:
    pct = lambda x: f"{100 * x:.0f}%"
    lines = ["", f"⚖️ Price states (day average): negative {pct(f.p_negative.mean())} | "
             f"exactly zero {pct(f.p_zero.mean())} | positive {pct(f.p_positive.mean())}"]
    i = f.p_zero.idxmax()
    if f.p_zero[i] >= ZERO_SHOW:
        lines.append(f"Highest chance of exactly 0: {f.time[i][11:16]} ({pct(f.p_zero[i])})")
    le0 = f[f.p_negative + f.p_zero >= 0.5]
    if len(le0):
        lines.append(f"Zero or negative price likely (≥ 50%) in {len(le0)} hours: "
                     f"{le0.time.iloc[0][11:16]} to {le0.time.iloc[-1][11:16]}")
    return lines


def summary_fa(f: pd.DataFrame, day: str, early: bool) -> str:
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
    if "p_zero" in f:
        lines += _states_fa(f)
    if "residual_load_mw" in f:
        i = f.residual_load_mw.idxmax()
        j = f.residual_load_mw.idxmin()
        lines += ["", f"بیشترین مصرف باقیمانده: {_fa(f.residual_load_mw[i] / 1000)} گیگاوات (ساعت {_hour(f.time[i])})",
                  f"کمترین مصرف باقیمانده: {_fa(f.residual_load_mw[j] / 1000)} گیگاوات (ساعت {_hour(f.time[j])})"]
    if early and "load_from_last_week" in f and bool(f.load_from_last_week.iloc[0]):
        lines += ["", "ℹ️ پیش‌بینی مصرف SMARD هنوز منتشر نشده بود؛ از مصرف آخرین روز مشابه استفاده شد."]
    return "\n".join(lines)


def summary_en(f: pd.DataFrame, day: str, early: bool) -> str:
    kind = "early (before the auction)" if early else "reference (after the auction)"
    h = lambda t: t[11:16]
    lines = [f"⚡ German power price forecast for {day}", f"Version: {kind}", "",
             f"Average: {f.forecast.mean():,.1f} €/MWh",
             f"Lowest: {f.forecast.min():,.1f} (at {h(f.time[f.forecast.idxmin()])})",
             f"Highest: {f.forecast.max():,.1f} (at {h(f.time[f.forecast.idxmax()])})"]
    if "p_negative" in f:
        risky = f[f.p_negative >= 0.5]
        if len(risky):
            lines += ["", f"🔻 Negative-price risk in {len(risky)} hours: "
                      f"{h(risky.time.iloc[0])} to {h(risky.time.iloc[-1])}",
                      f"Plausible worst case (p10): {risky.price_p10.min():,.1f} €/MWh"]
        else:
            lines += ["", "✅ Negative-price risk: no hour above 50%"]
    if "p_zero" in f:
        lines += _states_en(f)
    if "residual_load_mw" in f:
        i, j = f.residual_load_mw.idxmax(), f.residual_load_mw.idxmin()
        lines += ["", f"Peak residual load: {f.residual_load_mw[i] / 1000:,.1f} GW (at {h(f.time[i])})",
                  f"Lowest residual load: {f.residual_load_mw[j] / 1000:,.1f} GW (at {h(f.time[j])})"]
    if early and "load_from_last_week" in f and bool(f.load_from_last_week.iloc[0]):
        lines += ["", "ℹ️ SMARD's load forecast was not published yet; the load of the last similar day was used."]
    return "\n".join(lines)


SEPARATOR = "\n\n— — — — —\n\n"


def _risk_level(pct: float):
    if pct <= 10:
        return "🟢 روز آرام", "🟢 calm day"
    if pct <= 20:
        return "🟡 روز عادی", "🟡 normal day"
    return "🔴 روز پرریسک", "🔴 risky day"


def _risk_eur(f: pd.DataFrame, risk: dict) -> float:
    """The expected RMSE in EUR/MWh, from the median of the forecast."""
    from .rmse_risk import _scale
    return risk["expected"] / 100 * _scale(f.forecast)


def risk_fa(risk: dict, eur: float) -> list:
    """Expected RMSE of the forecast (pricefc/rmse_risk.py)."""
    return ["", f"🎯 خطای مورد انتظار این پیش‌بینی (RMSE): حدود {_fa(eur, 0)} €/MWh، یعنی {_fa(risk['expected'], 0)}٪ میانهٔ قیمت، "
                f"بازهٔ محتمل {_fa(risk['low'], 0)} تا {_fa(risk['high'], 0)}٪ (هدف: زیر ۱۰٪) | "
                f"{_risk_level(risk['expected'])[0]}"]


def risk_en(risk: dict, eur: float) -> list:
    return ["", f"🎯 Expected error of this forecast (RMSE): about {eur:.0f} €/MWh, {risk['expected']:.0f}% of the median price, "
                f"likely range {risk['low']:.0f}–{risk['high']:.0f}% (target: below 10%) | "
                f"{_risk_level(risk['expected'])[1]}"]


def summary(f: pd.DataFrame, day: str, early: bool, risk: dict = None) -> str:
    """Persian first, then English."""
    fa, en = summary_fa(f, day, early), summary_en(f, day, early)
    if risk:
        fa += "\n" + "\n".join(risk_fa(risk, _risk_eur(f, risk)))
        en += "\n" + "\n".join(risk_en(risk, _risk_eur(f, risk)))
    return fa + SEPARATOR + en


def chart(f: pd.DataFrame, day: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hours = [t[11:16] for t in f.time]
    x = range(len(f))
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    if {"price_p10", "price_p90"} <= set(f.columns):
        ax.fill_between(x, f.price_p10, f.price_p90, color="#0B7A84", alpha=0.15, label="p10–p90 range")
    if {"price_p25", "price_p75"} <= set(f.columns):
        ax.fill_between(x, f.price_p25, f.price_p75, color="#0B7A84", alpha=0.22, label="p25–p75 range")
    ax.plot(x, f.baseline, color="#C27A22", lw=1.5, ls="--", label="yesterday (baseline)")
    ax.plot(x, f.forecast, color="#0B7A84", lw=2.5, marker="o", ms=3.5, label="forecast")
    ax.axhline(0, color="#888", lw=0.8)
    if "p_negative" in f:
        for k, i in enumerate(i for i, p in enumerate(f.p_negative) if p >= 0.5):
            ax.axvspan(i - 0.5, i + 0.5, color="#5B47A8", alpha=0.10, lw=0,
                       label="negative-price risk ≥ 50%" if k == 0 else None)
    if "p_zero" in f:
        zi = [i for i, p in enumerate(f.p_zero) if p >= ZERO_SHOW]
        if zi:
            ax.scatter(zi, [0] * len(zi), marker="D", s=30, color="#C27A22", zorder=5,
                       label=f"chance of exactly 0 ≥ {100 * ZERO_SHOW:.0f}%")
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


def accuracy(f: pd.DataFrame, actual) -> dict:
    """Scores of a forecast against the actual prices (same order as f)."""
    a = pd.Series(list(actual), index=f.index, dtype=float)
    err = f.forecast - a
    level = a.abs().mean()
    out = {
        "mae": float(err.abs().mean()),
        "mae_baseline": float((f.baseline - a).abs().mean()),
        "mae_pct": float(100 * err.abs().mean() / level) if level else float("nan"),
        "rmse": float((err ** 2).mean() ** 0.5),
        "rmse_baseline": float(((f.baseline - a) ** 2).mean() ** 0.5),
        # RMSE as a share of the day's median price (target: below 10 %)
        "rmse_pct_median": float(100 * (err ** 2).mean() ** 0.5 / abs(a.median()))
        if a.median() else float("nan"),
        "median_actual": float(a.median()),
        "mean_fc": float(f.forecast.mean()), "mean_actual": float(a.mean()),
        "within_10pct": int((err.abs() <= 0.1 * a.abs().clip(lower=10)).sum()),
        "hours": len(f),
        "worst_i": int(err.abs().idxmax()),
        "min_i": int(a.idxmin()), "max_i": int(a.idxmax()),
    }
    out["mean_diff_pct"] = 100 * (out["mean_fc"] - out["mean_actual"]) / abs(out["mean_actual"]) \
        if out["mean_actual"] else float("nan")
    if {"price_p10", "price_p90"} <= set(f.columns):
        out["inside_range"] = int(((a >= f.price_p10) & (a <= f.price_p90)).sum())
    if {"price_p25", "price_p75"} <= set(f.columns):
        out["inside_mid"] = int(((a >= f.price_p25) & (a <= f.price_p75)).sum())
    if "p_negative" in f:
        neg, flag = a < 0, f.p_negative >= 0.5
        out["negative_hours"], out["negative_caught"] = int(neg.sum()), int((neg & flag).sum())
        out["false_alarms"] = int((flag & ~neg).sum())
    if "p_zero" in f:
        zero, le0, flag = a == 0, a <= 0, f.p_negative + f.p_zero >= 0.5
        out["zero_hours"], out["zero_in_flagged"] = int(zero.sum()), int((zero & flag).sum())
        out["le0_hours"], out["le0_caught"] = int(le0.sum()), int((le0 & flag).sum())
    return out


def _signed(x, digits=1) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + _fa(abs(x), digits)


def _low_price_note(s: dict) -> tuple:
    """(fa, en) note for days with a median price near zero, where a % of it means little."""
    from .rmse_risk import MEDIAN_FLOOR
    if abs(s["median_actual"]) >= MEDIAN_FLOOR:
        return ()
    return (f"ℹ️ میانهٔ قیمت این روز فقط {_fa(s['median_actual'])} €/MWh بود؛ درصدها بزرگ‌نمایی می‌کنند، یورو را ببینید",
            f"ℹ️ The median price was only {s['median_actual']:.1f} €/MWh, so percentages exaggerate; read the € values")


def _grade(pct: float) -> str:
    if pct <= 7:
        return "🟢 خیلی دقیق"
    if pct <= 15:
        return "🟢 دقیق"
    if pct <= 25:
        return "🟡 قابل قبول"
    return "🔴 ضعیف"


def result_summary_fa(f: pd.DataFrame, actual, day: str, early: bool) -> str:
    s = accuracy(f, actual)
    a = list(actual)
    kind = "زودهنگام (قبل از حراج)" if early else "مرجع"
    n = lambda k: str(k).translate(FA_DIGITS)
    better = 100 * (1 - s["mae"] / s["mae_baseline"]) if s["mae_baseline"] else float("nan")
    w = s["worst_i"]
    lines = [f"📊 نتیجهٔ پیش‌بینی {day.translate(FA_DIGITS)} در برابر قیمت واقعی بازار",
             f"نسخه: {kind}", "",
             f"{_grade(s['mae_pct'])}: اختلاف متوسط هر ساعت {_fa(s['mae'])} €/MWh "
             f"({_fa(s['mae_pct'])}٪ قیمت متوسط)",
             f"RMSE (خطاهای بزرگ را بیشتر جریمه می‌کند): {_fa(s['rmse'])} €/MWh، "
             f"{_fa(s['rmse_pct_median'])}٪ میانهٔ قیمت (هدف: زیر ۱۰٪)",
             *_low_price_note(s)[:1],
             f"میانگین روز: پیش‌بینی {_fa(s['mean_fc'])} | واقعی {_fa(s['mean_actual'])} "
             f"({_signed(s['mean_diff_pct'])}٪)",
             f"کمترین واقعی: {_fa(a[s['min_i']])} (ساعت {_hour(f.time[s['min_i']])}) | "
             f"بیشترین واقعی: {_fa(a[s['max_i']])} (ساعت {_hour(f.time[s['max_i']])})",
             f"ساعت‌های با اختلاف کمتر از ۱۰٪: {n(s['within_10pct'])} از {n(s['hours'])}",
             f"بزرگ‌ترین اختلاف: ساعت {_hour(f.time[w])}، پیش‌بینی {_fa(f.forecast[w])} و واقعی {_fa(a[w])}"]
    if "inside_range" in s:
        lines.append(f"قیمت واقعی داخل بازهٔ p10–p90: {n(s['inside_range'])} از {n(s['hours'])} ساعت")
    if "inside_mid" in s:
        lines.append(f"قیمت واقعی داخل بازهٔ p25–p75: {n(s['inside_mid'])} از {n(s['hours'])} ساعت")
    if s.get("negative_hours") or s.get("false_alarms"):
        lines.append(f"ساعت‌های منفی: {n(s['negative_hours'])}، پیش‌بینی‌شده: {n(s['negative_caught'])}، "
                     f"هشدار اشتباه: {n(s['false_alarms'])}")
    if s.get("zero_hours"):
        lines.append(f"ساعت‌های با قیمت دقیقاً صفر: {n(s['zero_hours'])}، از این‌ها با هشدار «صفر یا منفی»: "
                     f"{n(s['zero_in_flagged'])}")
    lines += ["", f"در برابر «قیمت دیروز» ({_fa(s['mae_baseline'])} €/MWh): "
              + (f"{_fa(better, 0)}٪ دقیق‌تر" if better >= 0 else f"{_fa(-better, 0)}٪ ضعیف‌تر")]
    return "\n".join(lines)


def _grade_en(pct: float) -> str:
    if pct <= 7:
        return "🟢 Very accurate"
    if pct <= 15:
        return "🟢 Accurate"
    if pct <= 25:
        return "🟡 Acceptable"
    return "🔴 Poor"


def result_summary_en(f: pd.DataFrame, actual, day: str, early: bool) -> str:
    s = accuracy(f, actual)
    a = list(actual)
    h = lambda t: t[11:16]
    kind = "early (before the auction)" if early else "reference"
    better = 100 * (1 - s["mae"] / s["mae_baseline"]) if s["mae_baseline"] else float("nan")
    w = s["worst_i"]
    lines = [f"📊 Forecast for {day} vs actual market price", f"Version: {kind}", "",
             f"{_grade_en(s['mae_pct'])}: average hourly error {s['mae']:.1f} €/MWh "
             f"({s['mae_pct']:.1f}% of the average price)",
             f"RMSE: {s['rmse']:.1f} €/MWh, {s['rmse_pct_median']:.1f}% of the median price (target: below 10%)",
             *_low_price_note(s)[1:],
             f"Daily average: forecast {s['mean_fc']:.1f} | actual {s['mean_actual']:.1f} "
             f"({s['mean_diff_pct']:+.1f}%)",
             f"Actual low: {a[s['min_i']]:.1f} (at {h(f.time[s['min_i']])}) | "
             f"actual high: {a[s['max_i']]:.1f} (at {h(f.time[s['max_i']])})",
             f"Hours within 10%: {s['within_10pct']} of {s['hours']}",
             f"Biggest miss: {h(f.time[w])}, forecast {f.forecast[w]:.1f} vs actual {a[w]:.1f}"]
    if "inside_range" in s:
        lines.append(f"Actual inside the p10–p90 range: {s['inside_range']} of {s['hours']} hours")
    if "inside_mid" in s:
        lines.append(f"Actual inside the p25–p75 range: {s['inside_mid']} of {s['hours']} hours")
    if s.get("negative_hours") or s.get("false_alarms"):
        lines.append(f"Negative hours: {s['negative_hours']}, predicted: {s['negative_caught']}, "
                     f"false alarms: {s['false_alarms']}")
    if s.get("zero_hours"):
        lines.append(f"Exactly-zero hours: {s['zero_hours']}, of which flagged zero-or-negative: "
                     f"{s['zero_in_flagged']}")
    lines += ["", f"vs yesterday's price ({s['mae_baseline']:.1f} €/MWh): "
              + (f"{better:.0f}% more accurate" if better >= 0 else f"{-better:.0f}% less accurate")]
    return "\n".join(lines)


def risk_check(f: pd.DataFrame, actual, risk: dict) -> tuple:
    """One line (fa, en): the expected RMSE sent with the forecast vs the actual one."""
    from .rmse_risk import rmse_pct
    r = rmse_pct(f.forecast, list(actual))
    inside = risk["low"] <= r <= risk["high"]
    fa = (f"🎯 خطای مورد انتظار: {_fa(risk['expected'], 0)}٪ (بازه {_fa(risk['low'], 0)} تا "
          f"{_fa(risk['high'], 0)}٪) | واقعی: {_fa(r)}٪ " + ("✅ داخل بازه" if inside else
          ("⬆️ بیشتر از بازه" if r > risk["high"] else "⬇️ کمتر از بازه")))
    en = (f"🎯 Expected error: {risk['expected']:.0f}% (range {risk['low']:.0f}–{risk['high']:.0f}%) | "
          f"actual: {r:.1f}% " + ("✅ inside the range" if inside else
                                  ("⬆️ above the range" if r > risk["high"] else "⬇️ below the range")))
    return fa, en


def result_summary(f: pd.DataFrame, actual, day: str, early: bool, risk: dict = None) -> str:
    """Persian first, then English."""
    fa, en = result_summary_fa(f, actual, day, early), result_summary_en(f, actual, day, early)
    if risk:
        rf, re_ = risk_check(f, actual, risk)
        fa, en = fa + "\n" + rf, en + "\n" + re_
    return fa + SEPARATOR + en


def result_chart(f: pd.DataFrame, actual, day: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = accuracy(f, actual)
    x = range(len(f))
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    if {"price_p10", "price_p90"} <= set(f.columns):
        ax.fill_between(x, f.price_p10, f.price_p90, color="#0B7A84", alpha=0.13, label="forecast p10–p90")
    if {"price_p25", "price_p75"} <= set(f.columns):
        ax.fill_between(x, f.price_p25, f.price_p75, color="#0B7A84", alpha=0.2, label="forecast p25–p75")
    ax.plot(x, f.baseline, color="#C27A22", lw=1.5, ls="--", label=f"yesterday (baseline)  MAE {s['mae_baseline']:.1f}")
    ax.plot(x, f.forecast, color="#0B7A84", lw=2.3, marker="o", ms=3, label=f"forecast  MAE {s['mae']:.1f}")
    ax.plot(x, list(actual), color="#13222B", lw=2.3, label="actual day-ahead price")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(list(x)[::2], [t[11:16] for t in f.time][::2], fontsize=8)
    ax.set_ylabel("€/MWh")
    ax.set_title(f"{day} · forecast vs actual (DE-LU day-ahead)", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#ddd", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def send_result(path, actual, day: str, early: bool, creds=None, risk: dict = None) -> bool:
    creds = creds or credentials()
    if not creds:
        return False
    token, chat = creds
    f = pd.read_csv(path)
    text = result_summary(f, actual, day, early, risk)
    photo = {"photo": (f"{day}_result.png", result_chart(f, actual, day), "image/png")}
    if len(text) <= 1000:  # Telegram captions are limited to 1024 characters
        _call(token, "sendPhoto", {"chat_id": chat, "caption": text}, files=photo)
    else:
        _call(token, "sendMessage", {"chat_id": chat, "text": text})
        _call(token, "sendPhoto", {"chat_id": chat}, files=photo)
    print(f"Telegram: sent accuracy report for {day}")
    return True


def rmse_days_caption(days: pd.DataFrame) -> str:
    v, e = days.rmse_pct, days.rmse_eur
    n, under = len(v), int((v <= 10).sum())
    nf = lambda k: str(k).translate(FA_DIGITS)
    fa = (f"📉 RMSE روزانهٔ پیش‌بینی‌های ارسال‌شده، {nf(n)} روز اخیر: میانگین {_fa(e.mean())} €/MWh ({_fa(v.mean())}٪)، "
          f"میانه {_fa(e.median())} €/MWh ({_fa(v.median())}٪)؛ {nf(under)} روز از {nf(n)} زیر هدف ۱۰٪")
    en = (f"📉 Daily RMSE of the forecasts sent, last {n} days: mean {e.mean():.1f} €/MWh ({v.mean():.1f}%), "
          f"median {e.median():.1f} €/MWh ({v.median():.1f}%); {under} of {n} days below the 10% target")
    return fa + SEPARATOR + en


def send_rmse_days(days: pd.DataFrame, creds=None) -> bool:
    """Chart of the daily RMSE % of the last days (pricefc/rmse_risk.last_days)."""
    from .rmse_risk import chart
    creds = creds or credentials()
    if not creds or not len(days):
        return False
    token, chat = creds
    _call(token, "sendPhoto", {"chat_id": chat, "caption": rmse_days_caption(days)},
          files={"photo": ("rmse_last_days.png", chart(days), "image/png")})
    print(f"Telegram: sent RMSE chart of the last {len(days)} days")
    return True


RETRY_WAIT = (5, 20, 60)  # seconds between tries: a short Telegram or network hiccup must not lose the day


def _call(token, method, data, files=None, wait=RETRY_WAIT):
    """POST to the Bot API; retries network errors, 429 and 5xx, not other 4xx (bad token, chat)."""
    import time
    for attempt in range(len(wait) + 1):
        for part in (files or {}).values():  # rewind file handles sent by an earlier try
            if hasattr(part[1], "seek"):
                part[1].seek(0)
        try:
            r = requests.post(API.format(token=token, method=method), data=data, files=files, timeout=60)
        except requests.RequestException as e:
            err, retry = f"{type(e).__name__}: {e}", True
        else:
            if r.ok:
                return r.json()
            err = f"HTTP {r.status_code} {r.text[:200]}"
            retry = r.status_code == 429 or r.status_code >= 500
        if not retry or attempt == len(wait):
            raise RuntimeError(f"Telegram {method} failed: {err}")
        print(f"Telegram {method}: {err}; retrying in {wait[attempt]} s")
        time.sleep(wait[attempt])


def send_forecast(path, day: str, early: bool, creds=None, risk: dict = None) -> bool:
    creds = creds or credentials()
    if not creds:
        print("Telegram: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set, skipping")
        return False
    token, chat = creds
    f = pd.read_csv(path)
    _call(token, "sendMessage", {"chat_id": chat, "text": summary(f, day, early, risk)})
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
