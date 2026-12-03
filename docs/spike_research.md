# Spike research: a separate model for tight hours

Walk-forward from 2022-01-01, retrained every 7 days on data before each week only; production settings (all data since 2019, half-life 365 days, larger trees). RMSE/MAE in EUR/MWh, % = RMSE / median price of the same hours.

## reference

| period | baseline | main | scarcity | spike_0.5 | spike_1 | stack_0.5 | stack_1 |
|---|---|---|---|---|---|---|---|
| all (2022-01-01 – 2026-12-03) (43104 h) | 55.12 (53.7%) | 24.68 (24.0%) | 24.50 (23.9%) | 24.57 (23.9%) | 24.83 (24.2%) | 24.49 (23.8%) | 25.12 (24.5%) |
| 2022 (8760 h) | 82.65 (39.7%) | 34.60 (16.6%) | 34.62 (16.6%) | 34.61 (16.6%) | 35.13 (16.9%) | 35.04 (16.8%) | 36.77 (17.6%) |
| 2023 (8760 h) | 40.30 (41.1%) | 16.87 (17.2%) | 16.82 (17.2%) | 16.81 (17.1%) | 16.88 (17.2%) | 16.79 (17.1%) | 17.10 (17.5%) |
| 2024 (8784 h) | 44.30 (55.7%) | 22.32 (28.0%) | 21.84 (27.4%) | 22.15 (27.8%) | 22.21 (27.9%) | 21.41 (26.9%) | 20.78 (26.1%) |
| 2025 (8760 h) | 40.45 (43.8%) | 18.85 (20.4%) | 18.84 (20.4%) | 18.49 (20.0%) | 18.72 (20.3%) | 19.16 (20.7%) | 20.50 (22.2%) |
| 2026 (8040 h) | 56.14 (46.1%) | 26.81 (22.0%) | 26.40 (21.7%) | 26.73 (21.9%) | 26.98 (22.1%) | 25.89 (21.2%) | 25.70 (21.1%) |
| Aug–Dec 2026 (2953 h) | 69.28 (40.1%) | 31.81 (18.4%) | 30.81 (17.8%) | 30.98 (17.9%) | 30.61 (17.7%) | 30.10 (17.4%) | 29.61 (17.1%) |
| tight hours only (6090 h) | 71.26 (45.1%) | 41.59 (26.3%) | 40.98 (25.9%) | 41.13 (26.0%) | 42.21 (26.7%) | 40.67 (25.7%) | 41.21 (26.1%) |
| other hours (37014 h) | 51.99 (53.6%) | 20.60 (21.2%) | 20.56 (21.2%) | 20.60 (21.2%) | 20.60 (21.2%) | 20.65 (21.3%) | 21.34 (22.0%) |
| last day (2026-12-03) (24 h) | 391.35 (64.2%) | 241.76 (39.6%) | 231.56 (38.0%) | 231.95 (38.0%) | 222.60 (36.5%) | 217.13 (35.6%) | 192.97 (31.6%) |

## early

| period | baseline | main | scarcity | spike_0.5 | spike_1 | stack_0.5 | stack_1 |
|---|---|---|---|---|---|---|---|
| all (2024-03-07 – 2026-12-02) (23976 h) | 46.83 (48.7%) | 25.82 (26.8%) | 25.66 (26.7%) | 25.80 (26.8%) | 26.17 (27.2%) | 25.58 (26.6%) | 26.05 (27.1%) |
| 2024 (7200 h) | 48.00 (58.2%) | 27.48 (33.3%) | 27.54 (33.4%) | 27.38 (33.2%) | 27.47 (33.3%) | 27.01 (32.8%) | 26.89 (32.6%) |
| 2025 (8760 h) | 40.45 (43.8%) | 21.90 (23.7%) | 21.50 (23.3%) | 22.01 (23.8%) | 22.74 (24.6%) | 21.97 (23.8%) | 23.01 (24.9%) |
| 2026 (8016 h) | 51.99 (42.7%) | 28.14 (23.1%) | 27.97 (23.0%) | 28.09 (23.1%) | 28.40 (23.3%) | 27.83 (22.9%) | 28.30 (23.2%) |
| Aug–Dec 2026 (2929 h) | 59.87 (34.8%) | 29.41 (17.1%) | 28.85 (16.7%) | 29.34 (17.0%) | 29.88 (17.3%) | 29.12 (16.9%) | 30.01 (17.4%) |
| tight hours only (3664 h) | 68.76 (48.4%) | 46.40 (32.6%) | 45.78 (32.2%) | 46.34 (32.6%) | 47.68 (33.5%) | 46.36 (32.6%) | 47.46 (33.4%) |
| other hours (20312 h) | 41.66 (46.3%) | 19.96 (22.2%) | 19.97 (22.2%) | 19.96 (22.2%) | 19.96 (22.2%) | 19.61 (21.8%) | 19.86 (22.1%) |
| last day (2026-12-02) (24 h) | 40.13 (17.3%) | 21.51 (9.3%) | 20.48 (8.8%) | 21.94 (9.5%) | 22.42 (9.7%) | 21.60 (9.3%) | 21.89 (9.4%) |

Variants: `main` = production model (PR 17); `scarcity` = main + 7 scarcity inputs; `spike_x` = separate squared-error model trained only on tight hours (residual load in the top ~20 % of the past year, or a windless evening hour), blended into main with weight x on those hours; `stack_x` = small model of the main model's own past out-of-sample errors, added with weight x.

## Conclusion

- None of the spike approaches moves RMSE much. The best and steadiest is **scarcity inputs**: 5-year RMSE 24.68 → 24.50 (24.0 % → 23.9 %), Aug–Dec 2026 18.4 % → 17.8 %, better or equal in every reference year; early 26.8 % → 26.7 %. Shipped (`features.SCARCITY_FEATURES`).
- A separate tight-hour model helps a little at weight 0.5 and hurts at weight 1: on tight hours it is not better than the main model, which already sees those hours.
- Stacking on past errors helps in 2024 and 2026 but hurts in 2022 and 2025: not steady enough to ship.
- One day dominates the recent numbers: 3 Dec 2026 (no wind, average 558 €/MWh, peak 937). Without it Aug–Dec was 13.6 %; with it 18.4 %. The best variant still misses that day by RMSE ~190–230. A single windless winter day with prices far above anything in the same season of the training data is beyond what these inputs can forecast.

Source: GitHub Actions run 47080956053 (`tools/spike_research.py`, `.github/workflows/spike-research.yml`).
