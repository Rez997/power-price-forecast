# v6 research: ENTSO-E outages, neighbours' forecasts, NTC

Reference setting (TSO wind/solar). Walk-forward, retrained every 7 days on the 3 years before, Huber+L2 ensemble, same hours for every variant (2021-12-31 – 2026-12-02). RMSE/MAE in EUR/MWh.

| period | variant | hours | RMSE | % of median | MAE | top-5% hours share of sq. error |
|---|---|---|---|---|---|---|
| all | v5 | 43080 | 25.99 | 25.3% | 15.54 | 64% |
| all | v5+neighbour_fc | 43080 | 24.82 | 24.2% | 14.60 | 65% |
| all | v5+ntc | 43080 | 25.94 | 25.3% | 15.55 | 64% |
| all | v6 (all) | 43080 | 24.91 | 24.3% | 14.68 | 65% |
| all | v5+outages | 43080 | 26.07 | 25.4% | 15.63 | 64% |
| 2022 | v5 | 8760 | 36.89 | 17.7% | 26.21 | 44% |
| 2022 | v5+neighbour_fc | 8760 | 35.18 | 16.9% | 24.94 | 45% |
| 2022 | v5+ntc | 8760 | 37.04 | 17.8% | 26.37 | 44% |
| 2022 | v6 (all) | 8760 | 35.25 | 16.9% | 25.04 | 44% |
| 2022 | v5+outages | 8760 | 37.02 | 17.8% | 26.45 | 43% |
| 2023 | v5+neighbour_fc | 8760 | 17.73 | 18.1% | 11.26 | 57% |
| 2023 | v5+ntc | 8760 | 18.84 | 19.2% | 12.24 | 55% |
| 2023 | v5+outages | 8760 | 18.91 | 19.3% | 12.28 | 55% |
| 2023 | v6 (all) | 8760 | 17.92 | 18.3% | 11.45 | 56% |
| 2023 | v5 | 8760 | 18.81 | 19.2% | 12.19 | 55% |
| 2024 | v5+neighbour_fc | 8784 | 22.35 | 28.1% | 11.03 | 78% |
| 2024 | v5+ntc | 8784 | 23.08 | 29.0% | 11.65 | 77% |
| 2024 | v6 (all) | 8784 | 22.32 | 28.0% | 11.03 | 78% |
| 2024 | v5 | 8784 | 23.34 | 29.3% | 11.74 | 77% |
| 2024 | v5+outages | 8784 | 23.30 | 29.3% | 11.68 | 77% |
| 2025 | v5+neighbour_fc | 8760 | 19.60 | 21.2% | 11.52 | 67% |
| 2025 | v5+outages | 8760 | 19.79 | 21.4% | 12.07 | 63% |
| 2025 | v6 (all) | 8760 | 19.92 | 21.5% | 11.64 | 68% |
| 2025 | v5+ntc | 8760 | 19.56 | 21.2% | 11.94 | 63% |
| 2025 | v5 | 8760 | 19.60 | 21.2% | 11.91 | 64% |
| 2026 | v5+outages | 8016 | 27.23 | 22.4% | 15.69 | 67% |
| 2026 | v5+neighbour_fc | 8016 | 25.44 | 20.9% | 14.23 | 70% |
| 2026 | v6 (all) | 8016 | 25.43 | 20.9% | 14.21 | 70% |
| 2026 | v5+ntc | 8016 | 26.97 | 22.2% | 15.56 | 67% |
| 2026 | v5 | 8016 | 27.18 | 22.3% | 15.64 | 67% |
| Aug–Dec 2026 | v6 (all) | 2929 | 24.38 | 14.2% | 16.44 | 52% |
| Aug–Dec 2026 | v5+neighbour_fc | 2929 | 24.82 | 14.4% | 16.55 | 53% |
| Aug–Dec 2026 | v5+outages | 2929 | 27.98 | 16.2% | 19.14 | 50% |
| Aug–Dec 2026 | v5+ntc | 2929 | 27.64 | 16.0% | 18.89 | 50% |
| Aug–Dec 2026 | v5 | 2929 | 28.04 | 16.3% | 19.05 | 51% |


# What the ENTSO-E data show around v5's big errors

v5 walk-forward errors, 2021-12-31 – 2026-12-02, 43080 hours. 'top 5 %' = the 5 % of hours with the largest squared error (64% of all squared error); in 50% of them the price came out higher than forecast.

## Coverage

| column | from | missing in test hours |
|---|---|---|
| AT_load_fc | 2018-12-31 | – |
| AT_res_fc | 2018-12-31 | – |
| BE_load_fc | 2018-12-31 | – |
| BE_res_fc | 2018-12-31 | – |
| CH_load_fc | 2018-12-31 | – |
| CH_res_fc | 2018-12-31 | – |
| CZ_load_fc | 2018-12-31 | – |
| CZ_res_fc | 2018-12-31 | – |
| DK_1_load_fc | 2018-12-31 | – |
| DK_1_res_fc | 2018-12-31 | – |
| DK_2_load_fc | 2018-12-31 | – |
| DK_2_res_fc | 2018-12-31 | – |
| FR_load_fc | 2018-12-31 | – |
| FR_res_fc | 2018-12-31 | – |
| NL_load_fc | 2018-12-31 | – |
| NL_res_fc | 2018-12-31 | – |
| NO_2_load_fc | 2018-12-31 | – |
| NO_2_res_fc | 2018-12-31 | – |
| PL_load_fc | 2018-12-31 | – |
| PL_res_fc | 2018-12-31 | – |
| SE_4_load_fc | 2018-12-31 | – |
| SE_4_res_fc | 2018-12-31 | – |
| ntc_exp_CH | 2018-12-31 | 0% |
| ntc_imp_CH | 2018-12-31 | 0% |
| ntc_exp_DK_1 | 2018-12-31 | 0% |
| ntc_imp_DK_1 | 2018-12-31 | 0% |
| ntc_exp_DK_2 | 2018-12-31 | 56% |
| ntc_imp_DK_2 | 2018-12-31 | 56% |
| de_out_total | 2018-12-31 | 0% |
| de_out_forced | 2018-12-31 | 0% |
| de_out_nuclear | 2018-12-31 | 0% |
| de_out_lignite | 2018-12-31 | 0% |
| de_out_coal | 2018-12-31 | 0% |
| de_out_gas | 2018-12-31 | 0% |
| fr_out_total | 2018-12-31 | 0% |
| fr_out_forced | 2018-12-31 | 0% |
| fr_out_nuclear | 2018-12-31 | 0% |
| fr_out_lignite | 2018-12-31 | 0% |
| fr_out_coal | 2018-12-31 | 0% |
| fr_out_gas | 2018-12-31 | 0% |


## Top-5 % error hours vs the rest, and correlation with the signed error

| feature | mean, top 5 % | mean, rest | corr with error | corr, top 5 % only |
|---|---|---|---|---|
| de_out_total | 3200 | 3617 | -0.01 | -0.12 |
| d_de_out_total | -57 | -1 | -0.02 | -0.16 |
| de_out_forced | 621 | 629 | -0.02 | -0.04 |
| d_de_out_forced | 6 | -1 | -0.01 | -0.10 |
| de_out_nuclear | 27 | 70 | -0.00 | -0.01 |
| d_de_out_nuclear | 3 | -1 | +0.01 | +0.02 |
| de_out_lignite | 214 | 253 | -0.02 | -0.14 |
| d_de_out_lignite | -8 | -1 | -0.01 | -0.04 |
| de_out_coal | 1259 | 1534 | +0.00 | +0.04 |
| d_de_out_coal | 4 | -1 | -0.03 | -0.11 |
| de_out_gas | 1299 | 1370 | -0.02 | -0.15 |
| d_de_out_gas | -57 | 2 | -0.02 | -0.15 |
| fr_out_total | 2902 | 2564 | +0.03 | +0.02 |
| d_fr_out_total | 28 | 7 | +0.00 | -0.02 |
| fr_out_forced | 675 | 724 | -0.01 | -0.03 |
| d_fr_out_forced | 2 | 0 | -0.00 | -0.04 |
| fr_out_nuclear | 956 | 670 | +0.01 | -0.02 |
| d_fr_out_nuclear | 25 | 5 | -0.03 | -0.12 |
| fr_out_lignite | 0 | 0 | +nan | +nan |
| d_fr_out_lignite | 0 | 0 | +nan | +nan |
| fr_out_coal | 696 | 728 | +0.00 | -0.00 |
| d_fr_out_coal | -5 | 1 | -0.00 | -0.04 |
| fr_out_gas | 72 | 79 | +0.01 | +0.02 |
| d_fr_out_gas | 0 | 0 | +0.01 | +0.04 |
| nb_load_fc | 124546 | 120669 | +0.02 | +0.10 |
| d_nb_load_fc | 1514 | -58 | +0.09 | +0.29 |
| nb_res_fc | 21993 | 24723 | -0.07 | -0.21 |
| d_nb_res_fc | -60 | 6 | -0.13 | -0.32 |
| nb_residual | 102553 | 95946 | +0.06 | +0.19 |
| d_nb_residual | 1574 | -64 | +0.15 | +0.39 |
| FR_resid_fc | 43165 | 40884 | +0.06 | +0.15 |
| d_FR_resid_fc | 614 | -26 | +0.14 | +0.34 |
| NL_resid_fc | 8001 | 8043 | +0.06 | +0.18 |
| d_NL_resid_fc | 35 | -1 | +0.10 | +0.27 |
| PL_resid_fc | 16711 | 14399 | +0.03 | +0.16 |
| d_PL_resid_fc | 410 | -17 | +0.08 | +0.30 |
| AT_resid_fc | 5848 | 5279 | +0.03 | +0.14 |
| d_AT_resid_fc | 120 | -6 | +0.07 | +0.27 |
| ntc_exp_CH | 1359 | 1141 | +0.02 | +0.18 |
| ntc_imp_CH | 3737 | 3674 | -0.00 | +0.00 |
| ntc_exp_DK_1 | 2307 | 2444 | -0.01 | -0.06 |
| ntc_imp_DK_1 | 2260 | 2333 | -0.00 | +0.03 |
| ntc_exp_DK_2 | 834 | 778 | +0.02 | +0.09 |
| ntc_imp_DK_2 | 513 | 449 | +0.02 | +0.08 |


## 15 worst days for v5 (daily means)

| day | RMSE | bias | max price | de_out_total | de_out_forced | fr_out_nuclear | d_de_out_total | d_nb_residual | d_FR_resid_fc |
|---|---|---|---|---|---|---|---|---|---|
| 2024-12-12 | 190 | 127 | 936 | 3992 | 666 | 0 | -12 | 3501 | 1911 |
| 2024-12-13 | 172 | -111 | 284 | 3992 | 666 | 1304 | 0 | -1044 | 2328 |
| 2024-11-06 | 158 | 75 | 820 | 3247 | 666 | 0 | -224 | 5547 | 457 |
| 2022-03-08 | 134 | 117 | 700 | 1199 | 370 | 160 | 27 | 1227 | 636 |
| 2026-05-01 | 131 | -53 | 173 | 4757 | 0 | 2114 | 345 | -9088 | -1086 |
| 2023-07-02 | 127 | -66 | 95 | 5564 | 508 | 27 | -32 | -14301 | -490 |
| 2022-08-28 | 122 | -98 | 701 | 4041 | 487 | 2070 | 419 | -6828 | -2749 |
| 2022-09-02 | 119 | -108 | 582 | 4619 | 982 | 54 | 612 | 1016 | -207 |
| 2026-05-02 | 113 | 61 | 195 | 4060 | 0 | 1565 | -696 | 1230 | 948 |
| 2026-09-14 | 109 | 66 | 697 | 3188 | 117 | 3352 | -1043 | 17507 | 6563 |
| 2022-08-17 | 108 | 105 | 748 | 1877 | 541 | 880 | -72 | 5364 | 923 |
| 2024-12-11 | 106 | 80 | 445 | 4004 | 666 | 0 | 8 | 10478 | 4600 |
| 2025-01-20 | 104 | 53 | 583 | 1164 | 46 | 0 | -2208 | 13499 | 5699 |
| 2026-04-27 | 102 | 42 | 188 | 4060 | 0 | 220 | -697 | 17675 | 4614 |
| 2022-03-03 | 102 | 101 | 410 | 1269 | 370 | 160 | -109 | -3620 | -253 |

## Reading (2026-12-01)

- **Neighbours' day-ahead load and wind/solar forecasts help**: RMSE 25.99 -> 24.82 over 2022–2026 (-4.5 %), better in 2022, 2023, 2024 and 2026, flat in 2025. Aug–Dec 2026: 16.3 % -> 14.4 % of median. The biggest single signal is the day-on-day change of neighbours' residual load (France above all): in v5's worst 5 % hours it correlates +0.39 with the error.
- **Outages did not help** as built here (all years 26.07 vs 25.99). ENTSO-E returns only the latest version of each notice; notices revised after 12:00 on D-1 are left out, which drops many long, often-updated outages (French nuclear in 2022 shows only ~2 GW on average). A version history (the API's per-mRID revisions) would be needed to use them without leakage.
- **NTC did not help** (25.94): the non-flow-based borders are small and stable.
- Neighbours' wind/solar forecasts come out by 18:00 on D-1, after the auction, like the German TSO forecasts the reference model uses. The early (pre-auction) forecast cannot use them.
- Runs: GitHub Actions "ENTSO-E research" 46742857606 (data: Early backtest 46706796276).
