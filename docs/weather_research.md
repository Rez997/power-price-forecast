# Better weather inputs for the early forecast (walk-forward)

Run 48987393424 (2026-12-12). Absolute levels are higher than production (this test uses v5 inputs, a 3-year window and no ENTSO-E data); compare the variants with each other. Conclusion: the multi-model, capacity-weighted inputs (variant multi) lower the price RMSE in every year (d1 weather 2024–2026: 29.13 -> 27.89, -4.3 %; Aug–Dec 2026 -6 %) and roughly halve the solar mapping error. The per-zone mapping adds nothing, and temperature + must-run inputs make it slightly worse.

See tools/weather_research.py for the variants. RMSE/MAE in EUR/MWh, '% of median' = RMSE / median price of the same hours. Each comparison uses only the hours every variant has.


## Price, archive weather (2021-12-31 – 2026-12-13)

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all | current | 43344 | 31.00 | 30.1% | 18.34 |
| all | multi | 43344 | 30.26 | 29.4% | 17.56 |
| all | zones | 43344 | 30.20 | 29.3% | 17.56 |
| all | zones_extra | 43344 | 30.30 | 29.4% | 17.56 |

### Per year

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| 2022 | current | 8760 | 44.09 | 21.2% | 31.29 |
| 2022 | multi | 8760 | 44.06 | 21.1% | 31.28 |
| 2022 | zones | 8760 | 43.90 | 21.1% | 31.21 |
| 2022 | zones_extra | 8760 | 43.89 | 21.1% | 31.15 |
| 2023 | current | 8760 | 20.69 | 21.1% | 13.34 |
| 2023 | multi | 8760 | 20.04 | 20.4% | 12.90 |
| 2023 | zones | 8760 | 19.94 | 20.3% | 12.78 |
| 2023 | zones_extra | 8760 | 19.95 | 20.4% | 12.80 |
| 2024 | current | 8784 | 26.55 | 33.4% | 14.16 |
| 2024 | multi | 8784 | 25.91 | 32.6% | 13.32 |
| 2024 | zones | 8784 | 25.95 | 32.6% | 13.24 |
| 2024 | zones_extra | 8784 | 25.99 | 32.7% | 13.28 |
| 2025 | current | 8760 | 22.47 | 24.3% | 13.77 |
| 2025 | multi | 8760 | 21.00 | 22.7% | 12.65 |
| 2025 | zones | 8760 | 21.14 | 22.9% | 12.83 |
| 2025 | zones_extra | 8760 | 21.10 | 22.8% | 12.84 |
| 2026 | current | 8280 | 35.19 | 28.3% | 19.19 |
| 2026 | multi | 8280 | 33.70 | 27.1% | 17.67 |
| 2026 | zones | 8280 | 33.58 | 27.0% | 17.74 |
| 2026 | zones_extra | 8280 | 34.06 | 27.4% | 17.73 |

### 1 Aug 2026 – end

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all | current | 3193 | 43.56 | 24.6% | 25.11 |
| all | multi | 3193 | 41.02 | 23.2% | 22.79 |
| all | zones | 3193 | 41.01 | 23.2% | 23.01 |
| all | zones_extra | 3193 | 42.46 | 24.0% | 23.33 |

## Wind/solar from weather vs TSO forecast and actual, archive weather

| variant | target | MAE vs TSO [MW] | % of TSO | MAE vs actual [MW] | % of actual | TSO's own % vs actual |
|---|---|---|---|---|---|---|
| current | wind_on | 1839 | 14.8% | 1933 | 15.5% | 9.2% |
| current | wind_off | 527 | 18.2% | 692 | 23.5% | 18.2% |
| current | solar | 1422 | 18.6% | 1475 | 19.3% | 7.3% |
| multi | wind_on | 1378 | 11.1% | 1487 | 11.9% | 9.2% |
| multi | wind_off | 465 | 16.0% | 636 | 21.6% | 18.2% |
| multi | solar | 762 | 10.0% | 860 | 11.2% | 7.3% |
| zones | wind_on | 1393 | 11.2% | 1502 | 12.0% | 9.2% |
| zones | wind_off | 470 | 16.2% | 641 | 21.8% | 18.2% |
| zones | solar | 755 | 9.9% | 857 | 11.2% | 7.3% |
| zones_extra | wind_on | 1393 | 11.2% | 1502 | 12.0% | 9.2% |
| zones_extra | wind_off | 470 | 16.2% | 641 | 21.8% | 18.2% |
| zones_extra | solar | 755 | 9.9% | 857 | 11.2% | 7.3% |

### 7–9 Dec 2026

| variant | target | forecast vs actual (energy) |
|---|---|---|
| current | wind_on | -9.7% |
| current | wind_off | -25.1% |
| current | solar | -6.1% |
| multi | wind_on | +9.9% |
| multi | wind_off | -16.3% |
| multi | solar | +4.9% |
| zones | wind_on | +13.4% |
| zones | wind_off | -16.0% |
| zones | solar | +1.7% |
| zones_extra | wind_on | +13.4% |
| zones_extra | wind_off | -16.0% |
| zones_extra | solar | +1.7% |

## Price, d1 weather (2024-03-06 – 2026-12-13)

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all | current | 24240 | 29.13 | 30.1% | 15.95 |
| all | multi | 24240 | 27.89 | 28.8% | 14.73 |
| all | zones | 24240 | 27.88 | 28.8% | 14.79 |
| all | zones_extra | 24240 | 28.15 | 29.1% | 14.88 |

### Per year

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| 2024 | current | 7200 | 28.77 | 34.9% | 15.19 |
| 2024 | multi | 7200 | 28.22 | 34.2% | 14.09 |
| 2024 | zones | 7200 | 28.07 | 34.1% | 14.06 |
| 2024 | zones_extra | 7200 | 28.25 | 34.3% | 14.23 |
| 2025 | current | 8760 | 22.26 | 24.1% | 13.52 |
| 2025 | multi | 8760 | 20.87 | 22.6% | 12.57 |
| 2025 | zones | 8760 | 20.96 | 22.7% | 12.69 |
| 2025 | zones_extra | 8760 | 21.01 | 22.7% | 12.76 |
| 2026 | current | 8280 | 35.21 | 28.3% | 19.19 |
| 2026 | multi | 8280 | 33.54 | 27.0% | 17.57 |
| 2026 | zones | 8280 | 33.55 | 27.0% | 17.64 |
| 2026 | zones_extra | 8280 | 34.04 | 27.4% | 17.67 |

### 1 Aug 2026 – end

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all | current | 3193 | 43.49 | 24.6% | 25.06 |
| all | multi | 3193 | 40.84 | 23.1% | 22.70 |
| all | zones | 3193 | 40.98 | 23.2% | 22.98 |
| all | zones_extra | 3193 | 42.47 | 24.0% | 23.33 |

## Wind/solar from weather vs TSO forecast and actual, d1 weather

| variant | target | MAE vs TSO [MW] | % of TSO | MAE vs actual [MW] | % of actual | TSO's own % vs actual |
|---|---|---|---|---|---|---|
| current | wind_on | 1910 | 15.9% | 2182 | 18.2% | 9.8% |
| current | wind_off | 546 | 18.5% | 821 | 27.3% | 18.3% |
| current | solar | 1949 | 21.9% | 2041 | 22.9% | 7.4% |
| multi | wind_on | 1220 | 10.2% | 1623 | 13.5% | 9.8% |
| multi | wind_off | 445 | 15.1% | 732 | 24.4% | 18.3% |
| multi | solar | 816 | 9.2% | 1057 | 11.8% | 7.4% |
| zones | wind_on | 1253 | 10.4% | 1651 | 13.7% | 9.8% |
| zones | wind_off | 450 | 15.3% | 735 | 24.5% | 18.3% |
| zones | solar | 823 | 9.2% | 1075 | 12.0% | 7.4% |
| zones_extra | wind_on | 1253 | 10.4% | 1651 | 13.7% | 9.8% |
| zones_extra | wind_off | 450 | 15.3% | 735 | 24.5% | 18.3% |
| zones_extra | solar | 823 | 9.2% | 1075 | 12.0% | 7.4% |

### 7–9 Dec 2026

| variant | target | forecast vs actual (energy) |
|---|---|---|
| current | wind_on | -1.2% |
| current | wind_off | -24.1% |
| current | solar | -12.2% |
| multi | wind_on | +11.7% |
| multi | wind_off | -13.4% |
| multi | solar | +9.8% |
| zones | wind_on | +14.8% |
| zones | wind_off | -13.6% |
| zones | solar | +8.5% |
| zones_extra | wind_on | +14.8% |
| zones_extra | wind_off | -13.6% |
| zones_extra | solar | +8.5% |
