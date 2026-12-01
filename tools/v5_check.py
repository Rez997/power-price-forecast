"""Production check of v5 (runs in Actions): v4 vs v5 with the daily job's exact settings.

Retrains every day on all stored history (data/history.csv + data/market.csv +
data/fuel_daily.csv, after `python -m pricefc update`), 1 Aug 2026 – last price day.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pricefc import backtest, config, data, features, model  # noqa: E402

V4 = features.FEATURES[:features.FEATURES.index("gas")]
hist = data.load_history()
end = (hist.price.last_valid_index().tz_convert(config.TZ).normalize() + pd.Timedelta(days=1)).date()
start = sys.argv[1] if len(sys.argv) > 1 else "2026-08-01"
res = {}
for name, feats, objectives in [("v4 (current)", V4, ["huber"]),
                                ("v5 (neighbours, flows, gas/CO2, huber+L2)", features.FEATURES,
                                 ["huber", "regression"])]:
    model.FEATURES = feats
    config.ENSEMBLE_OBJECTIVES = objectives
    p = backtest.walk_forward(hist, start, str(end), retrain_every=1).dropna(subset=["actual"])
    res[name] = p
    e = p.forecast - p.actual
    med = p.actual.median()
    print(f"{name}: {len(p)} hours, RMSE {np.sqrt((e ** 2).mean()):.2f} "
          f"({100 * np.sqrt((e ** 2).mean()) / med:.1f}% of median {med:.0f}), MAE {e.abs().mean():.2f}, "
          f"baseline RMSE {np.sqrt(((p.baseline - p.actual) ** 2).mean()):.2f}", flush=True)
print("\nPer month RMSE:")
rows = {}
for name, p in res.items():
    m = p.index.tz_convert(config.TZ).strftime("%Y-%m")
    rows[name] = ((p.forecast - p.actual) ** 2).groupby(m).mean() ** 0.5
rows["median price"] = p.actual.groupby(m).median()
print(pd.DataFrame(rows).round(1).to_string())
