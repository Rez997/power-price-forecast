"""Walk-forward backtest of the negative-price risk model.

    python tools/backtest_negative.py --start 2025-11-01 --end 2026-11-01 --retrain-every 7
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import config, data, model, negative  # noqa: E402
from pricefc.features import build  # noqa: E402


def run(start, end, retrain_every):
    feats = build(data.load_history())
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, models = [], None
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if models is None or i % retrain_every == 0:
            models = negative.train(feats, s)
        idx = feats.index[(feats.index >= s) & (feats.index < e)]
        p = negative.predict(models, feats, idx)
        p["price"] = feats.price.reindex(idx)
        out.append(p)
    return pd.concat(out).dropna(subset=["price"])


def report(p: pd.DataFrame) -> str:
    y = (p.price < 0).astype(int)
    lines = [f"hours: {len(p)}, actual negative hours: {y.sum()} ({100 * y.mean():.1f} %)",
             f"ROC AUC: {roc_auc_score(y, p.p_negative):.3f}",
             f"Brier score: {brier_score_loss(y, p.p_negative):.4f} "
             f"(always-climatology: {brier_score_loss(y, np.full(len(y), y.mean())):.4f})", "",
             "| threshold | flagged hours | caught (recall) | flagged that were negative (precision) |",
             "|---|---|---|---|"]
    for t in [0.3, 0.5, 0.7]:
        flag = p.p_negative >= t
        tp = (flag & (y == 1)).sum()
        lines.append(f"| p ≥ {t} | {flag.sum()} | {tp}/{y.sum()} ({100 * tp / max(y.sum(), 1):.0f} %) | "
                     f"{100 * tp / max(flag.sum(), 1):.0f} % |")
    # Calibration
    lines += ["", "| predicted p | hours | actual negative share |", "|---|---|---|"]
    bins = pd.cut(p.p_negative, [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True)
    for b, g in p.groupby(bins, observed=True):
        lines.append(f"| {b} | {len(g)} | {100 * (g.price < 0).mean():.0f} % |")
    # Range
    inside = ((p.price >= p.price_p10) & (p.price <= p.price_p90)).mean()
    neg = p[p.price < 0]
    lines += ["", f"p10–p90 range contains the actual price: {100 * inside:.0f} % of hours (target 80 %)",
              f"actual below p10: {100 * (p.price < p.price_p10).mean():.0f} % (target 10 %)",
              f"on actual negative hours: mean price {neg.price.mean():.1f}, median {neg.price.median():.1f}, "
              f"mean p10 {neg.price_p10.mean():.1f}, below p10 {100 * (neg.price < neg.price_p10).mean():.0f} %"]
    month = p.index.tz_convert(config.TZ).strftime("%Y-%m")
    by = p.assign(m=month, y=y, hit=(p.p_negative >= 0.5) & (y == 1), flag=p.p_negative >= 0.5) \
        .groupby("m")[["y", "flag", "hit"]].sum().astype(int)
    by.columns = ["negative hours", "flagged (p≥0.5)", "caught"]
    lines += ["", by.to_string()]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-11-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--retrain-every", type=int, default=7)
    a = ap.parse_args()
    print(report(run(a.start, a.end, a.retrain_every)))
