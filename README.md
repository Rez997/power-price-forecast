# ⚡ German Day-Ahead Power Price Forecast

Forecasting hourly **day-ahead electricity prices for the Germany/Luxembourg bidding zone** using only free public data from [SMARD.de](https://www.smard.de) (Bundesnetzagentur).

The goal of this project is not just a model, but to understand **what drives German power prices** and to build a forecast that beats a strong naive benchmark, using only information a trader actually has before the day-ahead auction closes.

---

## 📊 Results

Test period: **August 2026 – October 2026** (≈3 months, hourly, out-of-sample)

| Model | Approach | MAE (€/MWh) |
|---|---|---|
| Baseline | Price of the same hour yesterday | 40.32 |
| v1 | LightGBM predicting the price directly | 53.82 ❌ |
| v2 | LightGBM predicting deviation from 7-day average | 46.45 ❌ |
| **v3** | **LightGBM predicting the change vs. yesterday** | **26.98 ✅** |

➡️ **v3 reduces the error by ~33 % compared to the naive baseline.**

![Day-Ahead Price Forecast – Germany: Actual vs. Model v3 vs. Baseline (first two weeks of the test period)](images/forecast_v3.png)

*Actual price vs. Model v3 vs. Baseline, first two weeks of the test period (August 2026).*

---

## 🔍 The Story: Why v1 and v2 Failed

**v1 – Overfitting and price-level shift**
- Train MAE was only 7.6 €/MWh, but test MAE was 53.8 €/MWh, which means the model clearly overfit.
- Plotting predictions vs. actuals showed the model captured the daily *shape* correctly but was **systematically too low**.
- Reason: the overall price level in 2026 was higher than in the training period (driven by fuel and CO₂ costs, which are not in the data). Tree-based models cannot extrapolate beyond the value range they were trained on. The `month` feature also anchored the model to last year's price levels.

**v2 – Removing the level**
- Predicting the deviation from a rolling 7-day average and simplifying the model helped (53.8 → 46.5), but it still did not beat the baseline.

**v3 – Learning the *correction* to yesterday's price**
- In power markets, yesterday's price is a very strong predictor. Instead of predicting the price from scratch, v3 starts from yesterday's price and learns **how much it should change**.
- Key features are the **day-over-day changes** in forecasted wind, solar, load and **residual load** (load minus wind and solar).
- Intuition: *"Tomorrow there is 10 GW more wind than today → residual load drops → price drops."*

---

## 🔁 Automation & Continuous Learning

The notebook trained the model **once** on data before August 2026. The `pricefc` package turns this into a daily, self-updating pipeline:

1. **Update** – pulls the newest prices and day-ahead forecasts from the public SMARD API into `data/history.csv`.
2. **Retrain** – every day the model is refit on all data known before the target day. Recent hours get more weight (exponential decay, half-life 90 days), so the model follows the market's current regime instead of last year's.
3. **Forecast** – predicts the 24 hours of tomorrow (Europe/Berlin) and writes `forecasts/YYYY-MM-DD.csv` and `forecasts/latest.csv`.
4. **Evaluate** – once the auction result is published, each forecast is scored against the actual price and the naive baseline in `forecasts/scores.csv`.

5. **Self-tune (weekly)** – `python -m pricefc tune` replays the last 6 months walk-forward with the active settings and with 30 candidate settings (recency half-life, training window, tree size, learning rate, Huber threshold). A candidate replaces the active settings in `model/active.json` only if its RMSE is at least 2 % lower overall *and* in both halves of the period, without making MAE worse by more than 1 %; every round is logged in `model/tuning_log.csv`.

A GitHub Actions workflow (`.github/workflows/daily-forecast.yml`) runs this every two hours and commits the results; `.github/workflows/tune.yml` runs the tuning round on Sundays.

### v5: neighbouring markets, gas and carbon (Dec 2026)

Besides SMARD, `python -m pricefc update` now stores day-ahead prices of 11 neighbouring zones and German cross-border flows (Energy-Charts, `data/market.csv`) and TTF gas / EU carbon closes (Yahoo, `data/fuel_daily.csv`). For day D the model only uses what is known before the 12:00 auction on D-1: neighbour prices of D-1, flows of D-2, gas/carbon settlement of D-2. Each retrain fits a Huber and a squared-error LightGBM and averages them. RMSE 1 Aug – 1 Dec 2026: **30.0 → 27.3 €/MWh (17.5 % → 15.9 % of the median price)**. Details and the 10-year test: [docs/rmse_research.md](docs/rmse_research.md).

### v6: neighbours' load and wind/solar forecasts (Dec 2026)

With the `ENTSOE_API_KEY` secret, `python -m pricefc update` also stores the day-ahead load and wind+solar forecasts of 11 neighbouring zones from ENTSO-E (`data/entsoe.csv`). A forecast uses them (column `model` = `v6`) only when all of them are published for the day; otherwise it runs as v5. Walk-forward 2022–2026: RMSE **25.99 → 24.82 €/MWh**; 1 Aug – 1 Dec 2026: **16.3 % → 14.4 % of the median price**. Plant outages and NTC were tested too and did not help. Details: [docs/v6_research.md](docs/v6_research.md). The early forecast is tested in [docs/backtest_early.md](docs/backtest_early.md).

### Long history and the P10/P90 band (Dec 2026)

The model now trains on everything since 2019 (frozen archive in `data/archive/`, plus the live files) with a recency half-life of 365 days and larger trees: 5-year walk-forward RMSE 24.0 % → 23.4 % of the median price ([docs/window_research.md](docs/window_research.md)). The P10/P90 band comes from quantile regression on the same inputs, conformally calibrated on the last 60 days: 80 % of hours inside instead of 73 % ([docs/quantile_research.md](docs/quantile_research.md)).

### Two forecasts per day

| Forecast | Wind/solar input | Made | Folder |
|---|---|---|---|
| **Early (tradable)** | Open-Meteo weather forecasts mapped to generation | before the 12:00 auction on D-1 | `forecasts/early/` |
| Late (reference) | official TSO day-ahead forecasts from SMARD | after the auction, when SMARD publishes them | `forecasts/` |

Why two: SMARD (and Energy-Charts, which carries the same TSO data) publishes tomorrow's wind/solar forecasts only **after** the auction. Open-Meteo has the weather for tomorrow at any time. A model learns the mapping weather → wind/solar generation from the past, and its output feeds the same v3 price model. If SMARD's load forecast for tomorrow is not out yet, last week's load is used and the file says so (`load_from_last_week`).

### Data source comparison (live check, 28 Nov 2026, `tools/compare_sources.py`)

| | SMARD | Energy-Charts | aWATTar | Open-Meteo |
|---|---|---|---|---|
| Day-ahead prices | ✅ | identical to SMARD | identical to SMARD | – |
| Wind/solar/load forecast | ✅ TSO | identical to SMARD | – | weather only |
| Tomorrow's wind/solar at 16:00 D-1 | ❌ | ❌ | – | ✅ (D+1 and D+2) |
| Key needed | no | no | no | no |

Walk-forward backtest 1 Aug – 28 Nov 2026: **MAE 21.5** with SMARD TSO forecasts (after auction) vs. **25.7** with Open-Meteo (before auction), baseline 40.8.

### Walk-forward backtest

Replaying the daily job over the past (each day trained only on data before that day):

| Setup | Aug–Oct 2026 MAE | Nov 2025–Oct 2026 MAE |
|---|---|---|
| Baseline (yesterday's price) | 40.67 | 31.26 |
| v3, trained once (notebook) | 26.91 | 19.54 |
| v3, retrained daily | 23.29 | 16.15 |
| **v3, retrained daily + recency weighting (half-life 90 d)** | **20.88** | **15.49** |

Daily retraining with recency weighting cuts the error by **~22 %** vs. the one-off model and **~50 %** vs. the baseline over a full year.

```bash
python -m pricefc backtest --start 2025-11-01 --end 2026-11-01
```

---

## 📲 Telegram

Once a day, as soon as the pre-auction forecast is ready, the job sends a Telegram message: average, minimum and maximum price, the hours at risk of a negative price, and peak residual load, plus a chart and the CSV. Add two repository secrets (Settings → Secrets and variables → Actions): `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. Without them the step is skipped. To test: Actions → *Telegram test* → Run workflow.

After the auction result is published, the next run sends a short accuracy report for that day, once: hourly error (€/MWh and % of the average price), forecast vs actual daily average, hours within 10%, the biggest miss, p10–p90 coverage and the comparison with yesterday's price, plus a chart of forecast vs actual. Both messages are written in Persian and then English. Reported days are listed in `forecasts/telegram_results_sent.txt`.

**Self-healing delivery.** Telegram calls retry network errors and server errors. The Daily forecast workflow runs at many extra odd-minute times, and every run sends only what has not gone out yet, so a dropped or failed run is made up by the next one. At the end of every run `tools/watchdog.py` checks the deadlines (forecast for D by 12:30 Berlin on D-1, accuracy report by 15:30). Only if something is still missing does it send one ⚠️ alert to Telegram, and a ✅ message once it has gone out (`forecasts/telegram_alerts.txt`). No alert means everything arrived.

---

## 📅 10-Year Backtest (2016 – 2026)

Walk-forward, retrained weekly on the previous 3 years. Over 95,544 hours: **MAE 11.2 €/MWh vs. 22.1 for the baseline (49 % better)**, between 41 % and 58 % better in every single year, including the 2022 gas crisis. The pre-auction Open-Meteo version (2023 – 2026, limited by the weather-forecast archive) is 35 – 46 % better than the baseline. Full per-year table: [`docs/backtest_10y.md`](docs/backtest_10y.md).

---

## ⚡ Supply, Demand & Negative-Price Risk

Every forecast file also contains, for each hour of the next day:

| Column | Meaning |
|---|---|
| `load_mw` | forecast demand (grid load) |
| `wind_on_mw`, `wind_off_mw`, `solar_mw`, `renewables_mw` | forecast renewable supply |
| `residual_load_mw` | demand − wind − solar = what conventional plants must cover (negative = renewable surplus) |
| `p_negative` | probability that the hour clears below 0 €/MWh |
| `p_zero`, `p_positive` | probability of exactly 0.00 €/MWh and of a positive price; the three add up to 1 (see [docs/zero_price.md](docs/zero_price.md)) |
| `price_p10`, `price_p90` | 10 % / 90 % price quantiles. For risky hours `price_p10` shows how deep the price could go |

In `forecasts/early/` supply comes from Open-Meteo weather (pre-auction); in `forecasts/` from the TSO forecasts.

**Limit:** the EPEX order book (bid/ask curves) is not public, so "supply and demand" here are the physical forecasts, not the auction curves. How *deep* a negative price goes is harder to predict than *whether* it goes negative, because extreme dips (e.g. −499 €/MWh) are rare.

### Backtest (walk-forward, Nov 2025 – Oct 2026, retrained weekly)

462 of 8,760 hours were negative (5.3 %).

| Threshold | Flagged hours | Negative hours caught | Flagged hours that were negative |
|---|---|---|---|
| p ≥ 0.3 | 584 | 88 % | 70 % |
| **p ≥ 0.5** | **511** | **84 %** | **76 %** |
| p ≥ 0.7 | 445 | 79 % | 82 % |

ROC AUC 0.99. The price range contains the actual price in 72 % of hours (target 80 %); the actual price is below `price_p10` in 11 % of hours (target 10 %).

Example – Sunday 7 June 2026 (10 negative hours): 9 hours flagged with p ≥ 0.5, all 9 negative; lowest actual −44.7, lowest `price_p10` −60.0.

```bash
python tools/backtest_negative.py --start 2025-11-01 --end 2026-11-01
```

---

## 🧠 Key Insight: Residual Load

**Residual load = grid load − wind − solar**

It describes how much demand must be covered by conventional (mostly gas and coal) power plants, which set the marginal price according to the **merit order**.
In this dataset, the correlation between residual load and price is **0.75**.

---

## ✅ No Look-Ahead Bias

The German day-ahead auction (EPEX Spot) closes at **12:00 on D-1**. At that time, a trader knows:
- day-ahead prices for day D-1 (set in the previous auction)
- day-ahead **forecasts** of wind, solar and load for day D

The model uses **only forecasted** generation and consumption (not actual values) plus lagged prices. Train/test are split **by time**, not randomly.

---

## 🗂️ Data

Source: SMARD.de – Download center, hourly resolution, 01.11.2024 – 01.11.2026 (~17,500 hours)

| File | Used columns |
|---|---|
| Day-ahead prices | Germany/Luxembourg [€/MWh] |
| Forecasted generation (day-ahead) | Wind onshore, Wind offshore, Photovoltaics [MWh] |
| Forecasted consumption | Grid load, Residual load [MWh] |

---

## ⚙️ Features (v3)

| Feature | Description |
|---|---|
| `d_wind_on`, `d_wind_off`, `d_solar` | Change in forecasted generation vs. same hour yesterday |
| `d_load`, `d_residual_load` | Change in forecasted load / residual load vs. yesterday |
| `residual_load` | Absolute residual load level |
| `hour`, `weekday` | Calendar effects |
| `price_lag_24` | Price of the same hour yesterday |

Target: `price − price_lag_24` → prediction = `price_lag_24 + model output`

---

## 🚀 How to Run

```bash
pip install -r requirements.txt

python -m pricefc daily       # update data + score past forecasts + both forecasts for tomorrow
python -m pricefc early       # only the pre-auction forecast (Open-Meteo wind/solar)
python -m pricefc update      # only pull new data from SMARD
python -m pricefc forecast --day 2026-11-01   # forecast a specific day
python -m pytest -q tests     # tests
```

The exploration and the story behind v1–v3 are in `explore.ipynb` (uses the SMARD CSV exports in `data/`).

```
power-price-forecast/
├── pricefc/              # pipeline: SMARD client, features, model, backtest, CLI
├── data/
│   ├── history.csv       # hourly store, updated daily
│   └── *.csv             # original SMARD exports (seed data)
├── forecasts/            # daily forecasts + scores.csv
├── tests/
├── .github/workflows/    # daily forecast + CI
├── explore.ipynb
└── README.md
```

---

## ⚠️ Limitations & Next Steps

- ~~Single test window~~ → walk-forward backtest over a full year (done).
- **No fuel prices.** Adding TTF gas and EU ETS CO₂ prices should explain the price level shift seen in v1.
- **No cross-border flows** or neighbouring market prices.
- **Negative prices:** occurrence is well predicted (see above); depth and extreme spikes remain hard.
- **15-minute products:** the day-ahead market moved to 15-minute resolution, and the model could be extended accordingly.
- Hyperparameters were not tuned.
- ~~Automation~~ → daily GitHub Actions pipeline (done).

---

## 🛠️ Tech Stack

Python · pandas · LightGBM · scikit-learn · matplotlib · Jupyter

---

## 👤 Author

**Reza Barakati**
M.Sc. Digital Technologies (Ostfalia University of Applied Sciences)
Interested in energy trading, data analysis and forecasting.
