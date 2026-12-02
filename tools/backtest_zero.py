"""Walk-forward backtest of the three price states (negative / exactly zero / positive).

Uses the production code path: pricefc.negative for p_negative and pricefc.zero_price
for p_zero and p_positive. Zero means exactly 0.00 €/MWh; -0.01 counts as negative.

    python tools/backtest_zero.py --start 2025-11-01 --end 2026-12-02 --retrain-every 7
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import config, data, model, negative, zero_price  # noqa: E402
from pricefc.features import build  # noqa: E402


def run(start, end, retrain_every):
    feats = build(data.load_history())
    days = pd.date_range(start, end, freq="D", inclusive="left")
    out, fitted = [], None
    for i, day in enumerate(days):
        s, e = model.day_bounds(day.date())
        if fitted is None or i % retrain_every == 0:
            fitted = negative.train(feats, s), zero_price.train(feats, s)
        idx = feats.index[(feats.index >= s) & (feats.index < e)]
        r = negative.predict(fitted[0], feats, idx)[["p_negative"]]
        r = r.join(zero_price.predict(fitted[1], feats, idx, r.p_negative))
        r["price"] = feats.price.reindex(idx)
        out.append(r)
    return pd.concat(out).dropna(subset=["price"])


def flagged(p, y, t):
    flag = p >= t
    tp = int((flag & y).sum())
    return f"| p ≥ {t} | {int(flag.sum())} | {tp}/{int(y.sum())} ({100 * tp / max(y.sum(), 1):.0f} %) | " \
           f"{100 * tp / max(flag.sum(), 1):.0f} % |"


def report(p: pd.DataFrame) -> str:
    neg, zero, pos = p.price < 0, p.price == 0, p.price > 0
    le0 = p.p_negative + p.p_zero
    L = [f"hours: {len(p)}; negative {int(neg.sum())} ({100 * neg.mean():.1f} %), "
         f"exactly zero {int(zero.sum())} ({100 * zero.mean():.2f} %), positive {int(pos.sum())}",
         f"probabilities sum to 1: max deviation {np.abs(le0 + p.p_positive - 1).max():.1e}", "",
         f"Zero class: ROC AUC {roc_auc_score(zero, p.p_zero):.3f}, "
         f"PR AUC {average_precision_score(zero, p.p_zero):.3f} (base rate {zero.mean():.3f})", "",
         "| threshold on p_zero | flagged hours | zero hours caught (recall) | precision |", "|---|---|---|---|"]
    L += [flagged(p.p_zero, zero, t) for t in [0.1, 0.2, 0.3, 0.5]]
    L += ["", "Price at or below zero, p_negative + p_zero:", "",
          "| threshold | flagged hours | hours ≤ 0 caught (recall) | precision |", "|---|---|---|---|"]
    L += [flagged(le0, neg | zero, t) for t in [0.3, 0.5, 0.7]]
    L += ["", f"exactly-zero hours inside a flagged ≤ 0 hour (p ≥ 0.5): "
          f"{int(((le0 >= 0.5) & zero).sum())}/{int(zero.sum())}",
          f"negative recall / precision at p_negative ≥ 0.5: "
          f"{100 * ((p.p_negative >= .5) & neg).sum() / neg.sum():.0f} % / "
          f"{100 * ((p.p_negative >= .5) & neg).sum() / max((p.p_negative >= .5).sum(), 1):.0f} %"]
    L += ["", "| predicted p_zero | hours | actual zero share |", "|---|---|---|"]
    bins = pd.cut(p.p_zero, [0, .05, .1, .2, .3, 1.0], include_lowest=True)
    for b, g in p.groupby(bins, observed=True):
        L.append(f"| {b} | {len(g)} | {100 * (g.price == 0).mean():.1f} % |")
    # Mean predicted vs actual share of each state (calibration of the totals)
    L += ["", "| state | mean predicted | actual share |", "|---|---|---|",
          f"| negative | {100 * p.p_negative.mean():.2f} % | {100 * neg.mean():.2f} % |",
          f"| zero | {100 * p.p_zero.mean():.2f} % | {100 * zero.mean():.2f} % |",
          f"| positive | {100 * p.p_positive.mean():.2f} % | {100 * pos.mean():.2f} % |"]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-11-01")
    ap.add_argument("--end", default="2026-12-02")
    ap.add_argument("--retrain-every", type=int, default=7)
    a = ap.parse_args()
    print(report(run(a.start, a.end, a.retrain_every)))
