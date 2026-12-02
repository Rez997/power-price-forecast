"""Three price states per hour: P(price < 0), P(price == 0), P(price > 0).

Exact-zero prices are their own market state: subsidised renewables (EEG §51) and many
direct marketers curtail at prices below 0, so when supply is just enough to cover demand,
the auction often clears at exactly 0.00 €/MWh instead of going negative.

Built on top of the existing negative-price classifier, so p_negative is unchanged:
    p_zero     = (1 - p_negative) * P(zero | not negative)
    p_positive = 1 - p_negative - p_zero
P(zero | not negative) comes from a LightGBM classifier trained on the non-negative hours.
"zero" means exactly 0.00 (the price is published with two decimals); -0.01 counts as
negative, as it does for p_negative. See docs/zero_price.md for the backtest.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from . import config
from .model import recency_weights
from .negative import RISK_FEATURES, add_risk_features

# Extra features (zero hours in the last 24 h, neighbours' prices near 0) did not help in
# the backtest, so the zero model uses the same inputs as the negative-price model.
ZERO_FEATURES = RISK_FEATURES
# Zero hours are rare (~0.5 %), so the trees are kept small to avoid overconfident p_zero.
PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=7,
              min_child_samples=100, verbose=-1)


def train(feats: pd.DataFrame, until: pd.Timestamp, half_life_days=config.RISK_HALF_LIFE_DAYS):
    """P(price == 0 | price >= 0); None if no zero hour is in the training data."""
    f = add_risk_features(feats)
    d = f[(f.index < until)].dropna(subset=RISK_FEATURES + ["price"])
    d = d[d.price >= 0]
    y = (d.price == 0).astype(int)
    if y.nunique() < 2:
        return None
    w = recency_weights(d.index, until, half_life_days)
    return LGBMClassifier(**PARAMS).fit(d[ZERO_FEATURES], y, sample_weight=w)


def predict(clf, feats: pd.DataFrame, index: pd.DatetimeIndex, p_negative) -> pd.DataFrame:
    p_negative = np.clip(np.asarray(p_negative, dtype=float), 0, 1)
    if clf is None:
        p_zero_given_nonneg = np.zeros(len(index))
    else:
        X = add_risk_features(feats).reindex(index)[ZERO_FEATURES]
        p_zero_given_nonneg = clf.predict_proba(X)[:, 1]
    p_zero = (1 - p_negative) * p_zero_given_nonneg
    return pd.DataFrame({"p_zero": p_zero, "p_positive": 1 - p_negative - p_zero}, index=index)
