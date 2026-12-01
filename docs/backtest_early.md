# Early (pre-auction) forecast, walk-forward test of v5

Retrained every 7 days on the 3 years before (recency half-life 90 days), v5 features, Huber+L2 ensemble. Weather -> wind/solar mapping refitted weekly on archive weather before the week. See tools/backtest_early.py for what each variant may use.
RMSE and MAE in EUR/MWh; '% of median' = RMSE / median price of the same hours. Solar-weighted MAE weights each hour by Germany's solar generation forecast.
- reference: 43080 hours, 2021-12-31 – 2026-12-02
- early_archive: 43080 hours, 2021-12-31 – 2026-12-02
- early_d1: 23976 hours, 2024-03-06 – 2026-12-02
- early_d2: 23952 hours, 2024-03-07 – 2026-12-02
- early_d2_lastweek_load: 23952 hours, 2024-03-07 – 2026-12-02

## Reference vs early (archive weather), all years

| period | variant | hours | RMSE | % of median | MAE | RMSE baseline | solar-weighted MAE | neg caught | neg precision | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | reference | 43080 | 25.99 | 25.3% | 15.54 | 54.36 | 17.38 | 73% | 76% | 73% |
| all | early_archive | 43080 | 28.56 | 27.8% | 17.73 | 54.36 | 20.57 | 60% | 78% | 70% |


### Per year

| period | variant | hours | RMSE | % of median | MAE | RMSE baseline | solar-weighted MAE | neg caught | neg precision | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | reference | 8760 | 36.89 | 17.7% | 26.21 | 82.65 | 29.82 | 55% | 63% | 70% |
| 2022 | early_archive | 8760 | 40.69 | 19.5% | 29.42 | 82.65 | 33.76 | 49% | 49% | 66% |
| 2023 | reference | 8760 | 18.81 | 19.2% | 12.19 | 40.30 | 13.42 | 64% | 75% | 74% |
| 2023 | early_archive | 8760 | 20.85 | 21.3% | 13.73 | 40.30 | 14.99 | 59% | 73% | 72% |
| 2024 | reference | 8784 | 23.34 | 29.3% | 11.74 | 44.30 | 12.06 | 67% | 74% | 74% |
| 2024 | early_archive | 8784 | 24.64 | 31.0% | 13.56 | 44.30 | 14.62 | 50% | 84% | 70% |
| 2025 | reference | 8760 | 19.60 | 21.2% | 11.91 | 40.45 | 13.27 | 78% | 79% | 76% |
| 2025 | early_archive | 8760 | 22.48 | 24.3% | 13.94 | 40.45 | 16.38 | 60% | 80% | 73% |
| 2026 | reference | 8016 | 27.18 | 22.3% | 15.64 | 51.99 | 19.48 | 83% | 75% | 69% |
| 2026 | early_archive | 8016 | 29.71 | 24.4% | 18.08 | 51.99 | 22.56 | 72% | 81% | 69% |


## All variants on the hours they share (2024-03-07 – 2026-12-02)

| period | variant | hours | RMSE | % of median | MAE | RMSE baseline | solar-weighted MAE | neg caught | neg precision | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | reference | 23952 | 24.05 | 25.0% | 13.31 | 46.85 | 15.39 | 77% | 77% | 73% |
| all | early_archive | 23952 | 26.32 | 27.3% | 15.50 | 46.85 | 18.34 | 60% | 82% | 70% |
| all | early_d1 | 23952 | 26.20 | 27.2% | 15.38 | 46.85 | 18.17 | 62% | 81% | 71% |
| all | early_d2 | 23952 | 27.32 | 28.4% | 16.19 | 46.85 | 18.89 | 62% | 80% | 69% |
| all | early_d2_lastweek_load | 23952 | 28.74 | 29.8% | 17.47 | 46.85 | 20.72 | 59% | 77% | 67% |


### Per year

| period | variant | hours | RMSE | % of median | MAE | RMSE baseline | solar-weighted MAE | neg caught | neg precision | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2024 | reference | 7176 | 25.23 | 30.6% | 12.42 | 48.08 | 12.37 | 68% | 75% | 74% |
| 2024 | early_archive | 7176 | 26.63 | 32.3% | 14.52 | 48.08 | 15.13 | 49% | 85% | 70% |
| 2024 | early_d1 | 7176 | 26.42 | 32.0% | 14.46 | 48.08 | 15.20 | 52% | 83% | 70% |
| 2024 | early_d2 | 7176 | 27.49 | 33.3% | 15.21 | 48.08 | 15.32 | 57% | 87% | 68% |
| 2024 | early_d2_lastweek_load | 7176 | 28.76 | 34.9% | 16.49 | 48.08 | 17.27 | 54% | 84% | 65% |
| 2025 | reference | 8760 | 19.60 | 21.2% | 11.91 | 40.45 | 13.27 | 78% | 79% | 76% |
| 2025 | early_archive | 8760 | 22.48 | 24.3% | 13.94 | 40.45 | 16.38 | 60% | 80% | 73% |
| 2025 | early_d1 | 8760 | 22.13 | 23.9% | 13.69 | 40.45 | 16.04 | 62% | 81% | 73% |
| 2025 | early_d2 | 8760 | 22.96 | 24.8% | 14.14 | 40.45 | 16.56 | 59% | 77% | 72% |
| 2025 | early_d2_lastweek_load | 8760 | 24.69 | 26.7% | 15.60 | 40.45 | 18.40 | 57% | 72% | 69% |
| 2026 | reference | 8016 | 27.18 | 22.3% | 15.64 | 51.99 | 19.48 | 83% | 75% | 69% |
| 2026 | early_archive | 8016 | 29.71 | 24.4% | 18.08 | 51.99 | 22.56 | 72% | 81% | 69% |
| 2026 | early_d1 | 8016 | 29.87 | 24.5% | 18.04 | 51.99 | 22.38 | 69% | 80% | 68% |
| 2026 | early_d2 | 8016 | 31.26 | 25.7% | 19.30 | 51.99 | 23.82 | 69% | 79% | 67% |
| 2026 | early_d2_lastweek_load | 8016 | 32.58 | 26.8% | 20.39 | 51.99 | 25.54 | 66% | 76% | 65% |


## 1 Aug 2026 – end (the period of the 15.9 % figure)

| period | variant | hours | RMSE | % of median | MAE | RMSE baseline | solar-weighted MAE | neg caught | neg precision | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | reference | 2929 | 28.04 | 16.3% | 19.05 | 59.87 | 20.67 | 91% | 63% | 65% |
| all | early_archive | 2929 | 31.74 | 18.4% | 22.27 | 59.87 | 25.43 | 80% | 69% | 65% |
| all | early_d1 | 2929 | 31.68 | 18.4% | 22.09 | 59.87 | 24.86 | 79% | 66% | 65% |
| all | early_d2 | 2929 | 33.64 | 19.5% | 23.96 | 59.87 | 27.68 | 74% | 65% | 64% |
| all | early_d2_lastweek_load | 2929 | 34.21 | 19.9% | 24.42 | 59.87 | 27.99 | 76% | 62% | 63% |

## Reading (2026-12-01)

- What the daily job does today is closest to **early_d2_lastweek_load**: the early forecast is made in the first run of the day (often ~02:30 Berlin), before SMARD has D's load forecast. Aug–Dec 2026: RMSE 34.2 (19.9 % of median) vs 28.0 (16.3 %) for the post-auction reference.
- Making the early forecast late morning instead (D's load published, newer weather, ≈ early_d1) gives 31.7 (18.4 %): about 7 % lower RMSE than today's practice, with nothing known after the auction.
- The old 10-year report's early numbers used the archive weather (forecasts only hours ahead). That turned out close to early_d1, so they were not much too optimistic.
- Previous-run weather exists only from March 2024, so the early_d1/d2 rows start there.
- Run: GitHub Actions "Early backtest" 46706796276.
