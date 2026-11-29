"""A/B test of feature sets on the 10-year history (used to decide which features ship).

    python tools/feature_ab.py year 2019    # prints MAE per feature set for that year
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import backtest_long as bl  # noqa: E402
from pricefc import config, features, holidays_de, model  # noqa: E402

CAL = ["holiday", "holiday_prev", "day_type", "day_type_prev"]
SETS = {
    "base": features.BASE_FEATURES,
    "calendar": features.BASE_FEATURES + CAL,
    "all": features.FEATURES,
}


def main(year: int):
    hist = bl.load_long()
    feats = features.build(hist)
    last = str(hist.price.last_valid_index().tz_convert(config.TZ).date())
    start, end = f"{year}-01-01", min(f"{year + 1}-01-01", last)
    for name, cols in SETS.items():
        model.FEATURES = cols
        p = bl.walk(feats, start, end, with_risk=False)
        local = p.index.tz_convert(config.TZ)
        dates = pd.Series(local.date, index=p.index)
        special = (dates.map(holidays_de.score) > 0) | ((dates - pd.Timedelta(days=1)).map(holidays_de.score) > 0)
        err = (p.forecast - p.actual).abs()
        print(f"RESULT {year} {name} hours={len(p)} mae={err.mean():.3f} "
              f"holiday_mae={err[special.to_numpy()].mean():.3f} holiday_hours={int(special.sum())} "
              f"baseline={(p.baseline - p.actual).abs().mean():.3f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[2]))
