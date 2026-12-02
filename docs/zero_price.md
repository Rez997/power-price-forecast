# Exactly-zero prices: a third price state

Each forecast hour now carries three probabilities that add up to 1:

| column | meaning |
|---|---|
| `p_negative` | P(price < 0), the existing negative-price classifier (unchanged) |
| `p_zero` | P(price = 0.00 €/MWh exactly) |
| `p_positive` | P(price > 0) |

`p_zero = (1 − p_negative) × P(zero | price ≥ 0)`, where the second factor is a small
LightGBM classifier trained on the non-negative hours with the same inputs as the
negative-price model (`pricefc/zero_price.py`). This keeps `p_negative` and its validated
scores exactly as before.

## How often is the price exactly zero?

`data/history.csv`, Nov 2024 – Dec 2026 (18,264 hours):

| price | hours |
|---|---|
| below −0.01 | 1,054 |
| exactly −0.01 | 117 |
| exactly 0.00 | 127 (0.7 %) |
| exactly +0.01 | 15 |

Zero hours cluster from April to October, around midday, on the edge of negative-price
episodes (October 2026 alone had 14). Since October 2025 the hourly price is the mean of four
15-minute prices, yet exact zeros still occur.

**Definition used:** zero means exactly 0.00. A price of −0.01 stays negative, as it is for
`p_negative`. A ±0.01 band was also tested (below): it doubles the number of "zero" hours and
is a bit easier to predict, but it would change what `p_negative` means.

## Walk-forward backtest

`python tools/backtest_zero.py --start 2025-11-01 --end 2026-12-02` (daily forecasts,
retrain weekly, training on everything before each day): 9,480 hours, 462 negative,
**42 exactly zero (0.44 %)**.

| | result |
|---|---|
| zero class ROC AUC | 0.935 |
| zero class PR AUC | 0.046 (base rate 0.004) |
| p_zero ≥ 0.1: precision / recall | 3 % / 10 % (131 hours flagged) |
| p_zero ≥ 0.3: precision / recall | 8 % / 5 % (25 hours flagged) |
| hours with p_zero > 0.05 | 217, of which 14 were exactly zero (6.5 %, 15× the base rate) |
| mean p_zero vs actual zero share | 0.49 % vs 0.44 % |
| negative class at p ≥ 0.5 (unchanged) | recall 84 %, precision 76 % |
| **price ≤ 0** (`p_negative + p_zero ≥ 0.5`) | **recall 86 %, precision 79 %** (432 of 504 hours) |
| exactly-zero hours inside a flagged "≤ 0" hour | 26 of 42 |

**What this means.** The model knows *when* zero prices are possible (low residual load,
sunny midday, after other zero/negative hours: AUC 0.93), and the overall share is
well calibrated. But whether such an hour clears at exactly 0.00, at −0.01 or at +2 is close
to a coin toss: no threshold gives a precision above ~15 %, so there is no "zero alert".
Combined with the negative class, "price at or below zero" is predicted well (86 % / 79 %).

### Variants compared (research run, same period)

| variant | zero def. | zero ROC AUC | zero PR AUC | neg recall / precision |
|---|---|---|---|---|
| hierarchical (shipped) | exact 0 | 0.926–0.935 | 0.040–0.046 | 84 % / 76 % |
| hierarchical + zero-history & neighbour features | exact 0 | 0.931 | 0.040 | 84 % / 76 % |
| one multiclass model | exact 0 | 0.950 | 0.058 | 84 % / 73 % |
| multiclass + extra features | exact 0 | 0.947 | 0.051 | 86 % / 72 % |
| hierarchical | ±0.01 | 0.952 | 0.107 | 82 % / 73 % |
| multiclass + extra features | ±0.01 | 0.955 | 0.132 | 86 % / 69 % |

The multiclass model is slightly better on zero hours but makes the negative-price alerts
less precise (73 % vs 76 %). With only 42 zero hours in the test, these differences are
within noise, so the version that leaves `p_negative` untouched was kept. Extra features
(zero hours in the previous 24 h, neighbours' prices near zero) did not help. Smaller trees
(7 leaves, 100 samples per leaf) gave better-calibrated `p_zero` than the negative model's
settings (ROC AUC 0.935 vs 0.926).

## Where it shows up

- Daily CSV (`forecasts/*.csv`, `forecasts/early/*.csv`): columns `p_zero`, `p_positive`.
- Telegram forecast: the day's average of the three states, the hour with the highest
  chance of exactly 0 (if ≥ 5 %), and the hours where zero-or-negative is likely (≥ 50 %).
  The chart marks hours with p_zero ≥ 5 % on the zero line.
- Telegram accuracy report and `scores.csv`: how many hours were exactly zero, and how many
  of them were inside a flagged zero-or-negative hour.
