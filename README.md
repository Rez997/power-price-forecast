# ⚡ German Day-Ahead Power Price Forecast

Hourly forecast of tomorrow's **day-ahead electricity price for the Germany/Luxembourg bidding zone (EPEX Spot)**, made **before the 12:00 auction**, using only free public data.

The pipeline runs by itself every day: it pulls new data, retrains the model, forecasts the next 24 hours, scores yesterday's forecast against the real auction result, and sends the forecast to a Telegram channel.

![System architecture](images/architecture.png)

---

## 📊 Results at a glance

| Test | Model | Baseline (yesterday's price) | Improvement |
|---|---|---|---|
| **10-year walk-forward backtest, 2016 – 2026** (95,544 hours) | **MAE 11.2 €/MWh** | MAE 22.1 €/MWh | **49 % lower error**, 41 – 58 % better in every single year, incl. the 2022 gas crisis |
| Walk-forward, 1 Aug – 1 Dec 2026 | RMSE 13.6 % of the median price | – | down from 17.5 % (v3) through v5 → v6 → long history |
| Negative-price hours, Nov 2025 – Oct 2026 (p ≥ 0.5) | 84 % caught, 76 % precision | – | ROC AUC 0.99 |
| Live forecasts since 29 Nov 2026 (`forecasts/scores.csv`) | MAE 24.0 €/MWh | MAE 74.5 €/MWh | includes the Dec 2026 low-wind scarcity days (prices up to 937 €/MWh) |

*Walk-forward = every day/week is forecast by a model trained only on data from before that day, exactly as it would have run live.*

Full tables: [10-year backtest](docs/backtest_10y.md) · [pre-auction forecast](docs/backtest_early.md) · [v5 research](docs/rmse_research.md) · [v6 research](docs/v6_research.md) · [training window](docs/window_research.md) · [uncertainty band](docs/quantile_research.md) · [zero prices](docs/zero_price.md)

---

## 🧠 How it works

**1. The key idea: predict the change, not the price.**
Yesterday's price for the same hour is already a strong forecast. The model starts from it and learns **how much tomorrow will differ**:

```
price(D, h) = price(D-1, h) + model_correction(D, h)
```

The most important inputs are the **day-over-day changes** in forecast wind, solar, load and **residual load** (load − wind − solar). Residual load is what gas and coal plants must cover, so it sets the price through the merit order (correlation with price: 0.75).
*Example: tomorrow has 10 GW more wind than today → residual load falls → price falls.*

**2. Inputs (all known before the auction at 12:00 on D-1)**

| Source | What |
|---|---|
| SMARD (Bundesnetzagentur) | day-ahead prices, TSO forecasts of load, wind, solar |
| Open-Meteo | weather forecasts, mapped to wind/solar output by a second model, so the forecast can be made **before** the TSOs publish theirs |
| Energy-Charts (Fraunhofer ISE) | prices of 11 neighbouring zones, cross-border flows |
| ENTSO-E | neighbours' load and wind/solar forecasts |
| Fuel markets | TTF gas and EU carbon closes |

**3. Models (LightGBM)**
- Price model: Huber + squared-error LightGBM averaged, retrained **every day** on all data since 2019, recent days weighted more (half-life 365 days).
- Uncertainty band: P10 / P90 from quantile regression, conformally calibrated (≈ 80 % of hours inside).
- Negative / zero / positive price probability for every hour.
- Expected-error model: how accurate tomorrow's forecast is likely to be.
- Weekly self-tuning: 30 candidate settings are replayed over the last 6 months; new settings are used only if they are ≥ 2 % better overall *and* in both halves.

**4. Outputs**
Two forecasts per day: an **early, tradable forecast** before the auction (`forecasts/early/`) and a **reference forecast** with the official TSO data after it (`forecasts/`). Each file has, per hour: price, P10–P90, P(negative/zero/positive), load, wind, solar and residual load. A Telegram bot sends the forecast and, after the auction, an accuracy report.

---

## ✅ No look-ahead bias

The model only uses what a trader knows when the auction closes at **12:00 on D-1**: yesterday's prices, **forecasts** (not actual values) of wind, solar and load, neighbour prices of D-1, flows and fuel prices of D-2. Train and test are always split **by time**, never randomly.

---

## 🔍 How the model got here

| Version | Idea | Result |
|---|---|---|
| v1 | LightGBM predicting the price directly | worse than baseline: overfit, could not follow the higher 2026 price level (trees cannot extrapolate) |
| v2 | Predict deviation from the 7-day average | better, still worse than baseline |
| **v3** | **Predict the change vs. yesterday** | **33 % better than baseline** (Aug – Oct 2026, trained once) |
| v3 + daily retraining | walk-forward, recency weighting | 50 % better than baseline over a full year |
| v5 | + neighbour prices, flows, gas, CO₂ | RMSE 17.5 % → 15.9 % of median |
| v6 | + neighbours' load and renewables forecasts | RMSE 16.3 % → 14.4 % of median |
| Long history | all data since 2019, slower decay, larger model | 14.4 % → 13.6 % of median |

Ideas that were tested and **did not** help (and were not shipped): German holiday features, plant outages, cross-border capacity (NTC), a separate model for spike hours. The exploration behind v1 – v3 is in [`explore.ipynb`](explore.ipynb).

---

## 🗂️ Repository

```
power-price-forecast/
├── pricefc/            # the pipeline: data clients, features, models, backtest, CLI
├── data/               # hourly data store (+ frozen archive since 2019)
├── forecasts/          # daily forecasts and scores vs. actual prices
├── model/              # active model settings + self-tuning log
├── docs/               # backtest and research results
├── tools/              # backtest and research scripts
├── tests/
├── .github/workflows/  # daily forecast, weekly tuning, CI, research runs
└── explore.ipynb       # first exploration (v1 – v3)
```

## 🚀 How to run

```bash
pip install -r requirements.txt

python -m pricefc daily       # update data, score past forecasts, forecast tomorrow
python -m pricefc early       # only the pre-auction forecast
python -m pricefc backtest --start 2025-11-01 --end 2026-11-01
python -m pytest -q tests
```

Automation: `.github/workflows/daily-forecast.yml` runs every 2 hours and commits the results; `tune.yml` runs the tuning on Sundays. Telegram delivery needs the repository secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (optional); ENTSO-E data needs `ENTSOE_API_KEY` (optional, falls back to v5).

---

## ⚠️ Limitations and next steps

- **Scarcity days** (very low wind, prices far above normal) are still the largest source of error.
- How *deep* a negative price goes is harder to predict than *whether* it goes negative.
- The EPEX order book (bid/ask curves) is not public, so "supply and demand" here means the physical forecasts.
- Next: 15-minute products, solar capture price, battery dispatch optimisation, intraday market.

---

## 🛠️ Tech stack

Python · pandas · LightGBM · scikit-learn · matplotlib · GitHub Actions · Telegram Bot API · free public data only

## 👤 Author

**Reza Barakati**
M.Sc. Digital Technologies (Ostfalia University of Applied Sciences)
Interested in energy trading, data analysis and forecasting.
