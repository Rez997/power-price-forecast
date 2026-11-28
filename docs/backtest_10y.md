# 10-year walk-forward backtest

Retrained every 7 days on the previous 3 years (recency half-life 90 days). Prices before 2018-10-01 are DE-AT-LU (from Energy-Charts), after that DE-LU (SMARD).

SMARD fetched in 314s: 104424 hours, first price 2018-09-30 22:00:00+00:00, first wind 2014-12-31 23:00:00+00:00
Energy-Charts DE-AT-LU prices: 32854 hours (2015-01-01 00:00:00+00:00 – 2018-09-30 21:00:00+00:00)
History: 2014-12-31 23:00:00+00:00 – 2026-11-29 22:00:00+00:00, missing share per column: price 0.0%, wind_on 0.0%, wind_off 0.0%, solar 0.0%, load 0.0%

## Main model (TSO forecasts) and negative-price risk, per year

| year | hours | mean price | MAE model | MAE baseline | better than baseline | neg hours | caught (p≥0.5) | precision | AUC | inside p10–p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 8784 | 29.0 | 3.3 | 6.5 | 50% | 97 | 39% | 79% | 0.990 | 75% |
| 2017 | 8760 | 34.2 | 4.2 | 9.9 | 58% | 146 | 49% | 70% | 0.992 | 74% |
| 2018 | 8760 | 44.5 | 4.7 | 10.1 | 54% | 134 | 59% | 68% | 0.993 | 71% |
| 2019 | 8760 | 37.7 | 4.3 | 9.5 | 55% | 211 | 60% | 65% | 0.990 | 75% |
| 2020 | 8736 | 30.6 | 4.6 | 10.0 | 54% | 289 | 75% | 77% | 0.993 | 71% |
| 2021 | 8760 | 96.8 | 13.1 | 25.3 | 48% | 139 | 68% | 79% | 0.995 | 63% |
| 2022 | 8760 | 235.4 | 30.5 | 58.2 | 48% | 69 | 55% | 63% | 0.996 | 70% |
| 2023 | 8760 | 95.2 | 16.1 | 27.2 | 41% | 301 | 64% | 75% | 0.988 | 74% |
| 2024 | 8784 | 78.5 | 13.3 | 27.8 | 52% | 457 | 67% | 74% | 0.982 | 74% |
| 2025 | 8760 | 89.3 | 12.5 | 26.0 | 52% | 573 | 78% | 79% | 0.989 | 76% |
| 2026 | 7920 | 124.1 | 17.4 | 33.6 | 48% | 462 | 83% | 75% | 0.990 | 69% |

**All years (95544 hours):** MAE model 11.2, baseline 22.1 (49% better).

Open-Meteo archive: 48192 hours from 2021-06-01 00:00:00+00:00 (1280s)

## Early version (Open-Meteo wind/solar, pre-auction), per year

| year | hours | mean price | MAE model | MAE baseline | better than baseline |
|---|---|---|---|---|---|
| 2023 | 8760 | 95.2 | 17.8 | 27.2 | 35% |
| 2024 | 8784 | 78.5 | 15.1 | 27.8 | 46% |
| 2025 | 8760 | 89.3 | 14.5 | 26.0 | 44% |
| 2026 | 7920 | 124.1 | 19.8 | 33.6 | 41% |

Source: GitHub Actions run 46161683941 (`.github/workflows/backtest-long.yml`). Early version uses SMARD's load forecast for D; whether it is published before the auction is still being checked.
