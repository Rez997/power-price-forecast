# Multi-model weather in the early forecast: production model check

Walk-forward from 2024-03-08, retrained every 7 days; weather for D from the model run the day before (what a late-morning forecast on D-1 sees). Production price model (all history, half-life 365, Huber + L2, v5 + scarcity inputs). RMSE in EUR/MWh, % = RMSE / median price.

| period | hours | baseline | single model | multi-model | change |
|---|---|---|---|---|---|
| all (2024-03-08 – 2026-12-13) | 24216 | 49.67 (51.3%) | 26.83 (27.7%) | 25.76 (26.6%) | -4.0% |
| 2024 | 7176 | 48.08 (58.3%) | 27.51 (33.4%) | 26.88 (32.6%) | -2.3% |
| 2025 | 8760 | 40.45 (43.8%) | 21.59 (23.4%) | 20.19 (21.8%) | -6.5% |
| 2026 | 8280 | 58.99 (47.5%) | 30.94 (24.9%) | 29.73 (23.9%) | -3.9% |
| Aug–Dec 2026 | 3193 | 74.35 (42.1%) | 36.35 (20.6%) | 34.31 (19.4%) | -5.6% |

Wind/solar from weather vs the TSO forecast (MAE, MW):

| target | single model | multi-model |
|---|---|---|
| wind_on | 1916 | 1223 |
| wind_off | 547 | 446 |
| solar | 1948 | 812 |

## Conclusion

Lower RMSE in every year (2024 -2.3 %, 2025 -6.5 %, 2026 -3.9 %; Aug–Dec 2026 -5.6 %), and the wind/solar mapping error vs the TSO forecasts drops by 36 % (onshore), 18 % (offshore) and 58 % (solar). Shipped: the early forecast uses the multi-model weather (pricefc/weather_multi.py) whenever it covers the whole day, otherwise the single-model weather as before.

Source: GitHub Actions run 49792765716 (`tools/build_weather_multi.py`, `.github/workflows/weather-multi.yml`). Earlier research with more variants: docs/weather_research.md on branch claude/project-thread-h4ge2d (run 48987393424).
