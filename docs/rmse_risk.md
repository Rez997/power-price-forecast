# Expected RMSE: how well does it rank risky days?

Walk-forward test of `pricefc/rmse_risk.py`. Days: a replay of the forecast (point + P10/P90
band, production settings, v5 inputs, retrained every 14 days) from 2022-01-01
(`tools/rmse_risk_backtest.py`). RMSE % = daily RMSE / the day's median price (floored at
20 EUR/MWh). Each month from 2023 on is predicted by an error model fitted
only on the days before it.

How to read it: *rank corr.* (Spearman) 0 = no skill, 1 = perfect order. *Top-20 % hit*: of
the 20 % of days the model calls riskiest, the share that were really among the 20 % worst
(0.20 = guessing). *Days > 20 % caught*: share of days with RMSE above 20 % that were in the
flagged 20 %. *Typical miss*: median factor between expected and actual (1.5 = off by 50 %).

## Model vs simple rules

|                                |   days |   rank corr. |   top-20 % hit |   actual RMSE % on flagged-riskiest 20 % |   on calmest 20 % |   all days |   days > 20 % caught |   inside 80 % range |   typical miss (×) |
|:-------------------------------|-------:|-------------:|---------------:|-----------------------------------------:|------------------:|-----------:|---------------------:|--------------------:|-------------------:|
| model (production)             |   1432 |         0.74 |           0.66 |                                    49.65 |              8.74 |      20.76 |                 0.6  |                0.79 |               1.32 |
| + yesterday's RMSE             |   1432 |         0.74 |           0.67 |                                    49.66 |              8.51 |      20.76 |                 0.61 |                0.79 |               1.32 |
| band width only                |   1432 |         0.7  |           0.66 |                                    49.01 |              9.43 |      20.76 |                 0.59 |              nan    |             nan    |
| yesterday's volatility only    |   1432 |         0.42 |           0.38 |                                    31.17 |             12.75 |      20.76 |                 0.37 |              nan    |             nan    |
| yesterday's RMSE (persistence) |   1432 |         0.42 |           0.43 |                                    33.43 |             11.82 |      20.76 |                 0.4  |              nan    |               1.59 |
| same for every day (median)    |   1432 |       nan    |         nan    |                                   nan    |            nan    |      20.76 |                 0    |              nan    |             nan    |

## Model by year

|      |   days |   rank corr. |   top-20 % hit |   actual RMSE % on flagged-riskiest 20 % |   on calmest 20 % |   all days |   days > 20 % caught |   inside 80 % range |   typical miss (×) |
|-----:|-------:|-------------:|---------------:|-----------------------------------------:|------------------:|-----------:|---------------------:|--------------------:|-------------------:|
| 2023 |    365 |         0.75 |           0.71 |                                    62.48 |              7.97 |      22.21 |                 0.69 |                0.78 |               1.33 |
| 2024 |    366 |         0.73 |           0.59 |                                    50.95 |              9.82 |      22.98 |                 0.51 |                0.8  |               1.32 |
| 2025 |    365 |         0.75 |           0.67 |                                    41.85 |              8.36 |      19.54 |                 0.6  |                0.82 |               1.3  |
| 2026 |    336 |         0.68 |           0.62 |                                    39.67 |              8.08 |      18.09 |                 0.63 |                0.77 |               1.34 |

## What drives it (share of gain)

|                 |   gain |
|:----------------|-------:|
| band_rel        |  0.465 |
| band_max_rel    |  0.185 |
| fc_spread_rel   |  0.133 |
| level           |  0.058 |
| evening_rel     |  0.043 |
| rl_max_gw       |  0.032 |
| change_rel      |  0.029 |
| solar_share     |  0.018 |
| yday_spread_rel |  0.013 |
| wind_share      |  0.013 |
| wind_min_gw     |  0.01  |
