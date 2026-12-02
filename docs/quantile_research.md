# Quantile regression vs today's band

Walk-forward from 2022-01-01, retrained every 7 days, window 730 days, half-life 90 days, v6 inputs (reference). Ideal P10–P90 coverage: 80 %.

## Point forecast: RMSE (% of median)

| period | hours | median | mean (production) | P50 | blend (mean+P50)/2 |
|---|---|---|---|---|---|
| all (2022-01-01 – 2026-12-02) | 43080 | 102.7 | 24.64 (24.0%) | 26.26 (25.6%) | 25.07 (24.4%) |
| 2022 | 8760 | 208.3 | 35.00 (16.8%) | 36.37 (17.5%) | 35.31 (17.0%) |
| 2023 | 8760 | 98.0 | 17.71 (18.1%) | 18.27 (18.6%) | 17.75 (18.1%) |
| 2024 | 8784 | 79.6 | 22.21 (27.9%) | 25.20 (31.7%) | 23.39 (29.4%) |
| 2025 | 8760 | 92.4 | 19.23 (20.8%) | 20.34 (22.0%) | 19.32 (20.9%) |
| 2026 | 8016 | 121.7 | 25.25 (20.7%) | 27.35 (22.5%) | 25.77 (21.2%) |
| Aug–Dec 2026 | 2929 | 172.2 | 24.74 (14.4%) | 27.44 (15.9%) | 25.27 (14.7%) |

## Band: coverage, misses, width, pinball loss

| period | band | inside P10–P90 | below P10 | above P90 | mean width | pinball 0.1 | pinball 0.9 |
|---|---|---|---|---|---|---|---|
| all (2022-01-01 – 2026-12-02) | today (12 features) | 73% | 13% | 14% | 47.4 | 4.01 | 4.74 |
| all (2022-01-01 – 2026-12-02) | quantile on v6 | 62% | 18% | 19% | 34.3 | 3.88 | 4.15 |
| all (2022-01-01 – 2026-12-02) | quantile on v6 + conformal | 80% | 10% | 10% | 47.8 | 3.62 | 3.89 |
| 2022 | today (12 features) | 70% | 13% | 17% | 75.6 | 6.81 | 8.46 |
| 2022 | quantile on v6 | 60% | 19% | 21% | 54.8 | 6.75 | 7.05 |
| 2022 | quantile on v6 + conformal | 79% | 10% | 11% | 82.5 | 6.15 | 6.53 |
| 2023 | today (12 features) | 74% | 15% | 11% | 42.6 | 3.18 | 3.67 |
| 2023 | quantile on v6 | 62% | 18% | 20% | 27.1 | 3.03 | 2.97 |
| 2023 | quantile on v6 + conformal | 81% | 10% | 10% | 37.8 | 2.84 | 2.76 |
| 2024 | today (12 features) | 74% | 14% | 12% | 35.0 | 3.18 | 3.40 |
| 2024 | quantile on v6 | 64% | 18% | 18% | 26.5 | 2.93 | 3.20 |
| 2024 | quantile on v6 + conformal | 79% | 11% | 10% | 35.0 | 2.76 | 3.05 |
| 2025 | today (12 features) | 76% | 11% | 12% | 38.3 | 2.75 | 3.27 |
| 2025 | quantile on v6 | 64% | 18% | 18% | 28.8 | 2.82 | 3.24 |
| 2025 | quantile on v6 + conformal | 81% | 9% | 10% | 38.0 | 2.68 | 3.08 |
| 2026 | today (12 features) | 70% | 11% | 19% | 45.2 | 4.17 | 4.89 |
| 2026 | quantile on v6 | 62% | 19% | 20% | 34.1 | 3.90 | 4.32 |
| 2026 | quantile on v6 + conformal | 79% | 10% | 11% | 45.6 | 3.70 | 4.05 |
| Aug–Dec 2026 | today (12 features) | 66% | 12% | 22% | 56.9 | 5.10 | 6.17 |
| Aug–Dec 2026 | quantile on v6 | 60% | 19% | 21% | 41.3 | 4.46 | 5.05 |
| Aug–Dec 2026 | quantile on v6 + conformal | 78% | 10% | 12% | 56.9 | 4.16 | 4.62 |


## Conclusion

- **RMSE:** the quantile median (P50) and the blend do *not* lower RMSE; the Huber+L2 mean stays the point forecast. P50 minimises absolute error, not squared error, so this is expected.
- **Band:** quantile regression on all v6 inputs is sharper but too narrow (62 % inside). With split-conformal calibration it lands at 79–81 % in every year (target 80 %), at the same average width as today's band, and with lower pinball loss in every year. The daily job now uses it (`model.train_band`): the correction is fitted on the last 60 days before the forecast day, so it uses no future data.

Source: GitHub Actions run 46889233813 (`tools/quantile_research.py`, `.github/workflows/quantile-research.yml`).
