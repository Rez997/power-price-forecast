# Hard days (little wind and sun): separate model or not?

Walk-forward from 2022-01-01, retrained every 7 days; production model and inputs (reference setting). A day is hard when its day-ahead wind + solar share of load is in the lowest 20 % of the past 365 days (known before the auction). Hard days: 18 % of hours. RMSE in EUR/MWh, % = RMSE / median price of the same hours.

6 months with least wind+sun: 2022-08, 2025-02, 2022-03, 2022-09, 2022-12, 2022-06

| period | baseline | main | dayfeat | sep_0.5 | sep_1 | weight_3 |
|---|---|---|---|---|---|---|
| all (2022-01-01 – 2026-12-16) (43416 h) | 55.69 (54.0%) | **24.39 (23.7%)** | 24.40 (23.7%) | 24.58 (23.8%) | 25.23 (24.5%) | 24.42 (23.7%) |
| 2022 (8760 h) | 82.65 (39.7%) | 34.41 (16.5%) | 34.53 (16.6%) | 34.48 (16.6%) | 35.18 (16.9%) | **34.33 (16.5%)** |
| 2023 (8760 h) | 40.30 (41.1%) | 16.70 (17.0%) | 16.68 (17.0%) | **16.64 (17.0%)** | 16.84 (17.2%) | 16.70 (17.0%) |
| 2024 (8784 h) | 44.30 (55.7%) | **21.24 (26.7%)** | 21.40 (26.9%) | 21.93 (27.6%) | 22.89 (28.8%) | 21.59 (27.1%) |
| 2025 (8760 h) | 40.45 (43.8%) | 18.90 (20.5%) | **18.46 (20.0%)** | 18.81 (20.3%) | 19.08 (20.6%) | 18.60 (20.1%) |
| 2026 (8352 h) | 58.92 (47.1%) | **26.62 (21.3%)** | 26.72 (21.4%) | 26.96 (21.6%) | 27.93 (22.3%) | 26.79 (21.4%) |
| Aug–Dec 2026 (3265 h) | 73.89 (41.9%) | **30.82 (17.5%)** | 31.23 (17.7%) | 31.41 (17.8%) | 33.15 (18.8%) | 31.07 (17.6%) |
| hard days only (7680 h) | 62.68 (46.2%) | 33.53 (24.7%) | **33.49 (24.7%)** | 34.32 (25.3%) | 36.89 (27.2%) | 33.67 (24.8%) |
| other days (35736 h) | 54.06 (55.4%) | **21.93 (22.5%)** | 21.96 (22.5%) | **21.93 (22.5%)** | **21.93 (22.5%)** | **21.93 (22.5%)** |
| hard days 2022 (1488 h) | 69.56 (23.6%) | 31.91 (10.8%) | 31.49 (10.7%) | 32.38 (11.0%) | 36.53 (12.4%) | **31.42 (10.7%)** |
| hard days 2023 (1152 h) | 33.01 (24.8%) | 14.30 (10.7%) | 14.63 (11.0%) | **13.76 (10.3%)** | 15.57 (11.7%) | 14.36 (10.8%) |
| hard days 2024 (2040 h) | 59.77 (60.0%) | **37.12 (37.3%)** | 37.55 (37.7%) | 38.81 (39.0%) | 41.14 (41.3%) | 37.99 (38.1%) |
| hard days 2025 (1512 h) | 49.75 (40.1%) | 32.69 (26.3%) | **30.95 (24.9%)** | 32.37 (26.1%) | 33.27 (26.8%) | 31.66 (25.5%) |
| hard days 2026 (1488 h) | 84.74 (49.3%) | **40.65 (23.6%)** | 41.54 (24.2%) | 41.90 (24.4%) | 45.33 (26.4%) | 41.30 (24.0%) |
| 6 months with least wind+sun (4343 h) | 82.99 (32.4%) | 38.60 (15.1%) | 38.82 (15.2%) | 38.73 (15.1%) | 39.77 (15.5%) | **38.45 (15.0%)** |

Variants: `main` = production; `dayfeat` = main + day-level renewable share, its rank in the past year and the hard-day flag; `sep_x` = separate model trained only on hard days, blended with weight x on hard days; `weight_3` = dayfeat model with hard days weighted x3, used on hard days.

## Conclusion

- A separate model for hard days does **not** help: on hard days RMSE goes 33.53 → 34.32 (x 0.5) and 36.89 (x 1); over 5 years 24.39 → 24.58 / 25.23. It learns from only ~18 % of the data, so it sees fewer examples than the main model, which already learns these days together with all others.
- Day-level inputs (`dayfeat`) and up-weighting hard days (`weight_3`) are better in some years (2025 hard days 26.3 % → 24.9 %) and worse in others (2024, 2026): not steady, not shipped.
- Same result as the hour-level tight-hour model (docs/spike_research.md). The error on hard days comes mostly from wrong wind/solar inputs and rare price levels, not from the model mixing hard and normal days. Fresher inputs (15-minute retrain and remake from 10:00, PR 25) and better weather inputs (several weather models, docs/weather_research.md on branch claude/project-thread-h4ge2d: -4 to -6 % RMSE) are the more promising direction.

Source: GitHub Actions run 49780454792 (`tools/hard_days_research.py`, `.github/workflows/hard-days-research.yml`).
