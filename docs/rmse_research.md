# RMSE research (Dec 2026): neighbouring markets, gas/CO2, peak-focused training

**Question** (from a LinkedIn comment): can hourly RMSE get below 10 % of the period's median price?

**Short answer: not with day-ahead information.** The best variant lowers the 10-year RMSE by 6 %
(20.05 → 18.92 EUR/MWh) and the Aug–Nov 2026 RMSE by 9 % (31.0 → 28.2), but RMSE stays at
13–28 % of the median price depending on the year. No year reaches 10 %.

## What was tested

10-year walk-forward (2016 – 30 Nov 2026, 95 000 hours), retrained every 7 days on the 3 years
before each week, exactly the same days and settings for every variant. Inputs only from data known
before the 12:00 auction on D-1:

| group | inputs | known when |
|---|---|---|
| neighbour prices | day-ahead prices of FR, NL, AT, PL, CH, DK1, DK2, SE4, NO2, BE, CZ (same hour, spread to DE, day-over-day change) | D-1 (cleared in the D-2 auction). Day D's neighbour prices come out of the *same* coupled auction as Germany's, so they would be leakage. |
| cross-border flows | German physical flows and scheduled exchanges per border and net | D-2 |
| gas / CO2 | TTF front month (Yahoo `TTF=F`, from Oct 2017), EU carbon (WisdomTree Carbon `CO2.L`, from Oct 2021) | settlement of D-2 |
| peak focus | evening hours (17–21 h) weighted ×3; a separate evening model; squared-error (L2) loss; Huber+L2 average | – |

Code: `tools/rmse_research.py`, workflow `.github/workflows/rmse-research.yml`
(GitHub Actions run 46616919294).

## Result in one table (RMSE, share of median)

| period | median price | v4 (before) | v5: all inputs, Huber+L2 average | baseline (yesterday) |
|---|---|---|---|---|
| 2016–2026 | 53.1 | 20.05 | **18.92** (−6 %) | 40.02 |
| Aug–Nov 2026 | 171.0 | 31.0 (18 %) | **28.2 (17 %)** | 60.1 (35 %) |
| best year (2018) | 45.1 | 6.3 (14 %) | 6.0 (13 %) | 15.1 (33 %) |

v5 is better than v4 in 8 of 11 years, equal in 2016 and 2020, and 1 % worse in 2024. The biggest
gains are 2021–2023 (−7 to −10 %), when gas became the price-setter. Separately: gas/CO2 helps most (2021–2023), neighbour prices help in 2017–2019
and 2026, flows alone barely help. Peak weighting and a separate evening model did **not** beat the
plain average. L2 alone was best on all years together but worse than v4 in 2016 and 2020; the
Huber+L2 average is the steadier choice, so that is what ships.

## Why 10 % is out of reach for this kind of model

- In the best variant the worst 5 % of hours carry **72 % of the squared error**. These are scarcity
  spikes and sudden drops (evening peaks in dark, windless weeks; negative-price midday hours) whose
  size depends on things decided in the auction itself (bids, plant outages, neighbours' bids).
- 10 % of the median in 2026 would be RMSE ≈ 12 EUR/MWh. Even in quiet 2016–2019, when prices barely
  moved, the model stayed at 13–20 %.
- What could still help (not tested here, needs data we don't have for free): neighbours' own
  day-ahead load/wind/solar forecasts (ENTSO-E API key), unit outages (REMIT/ENTSO-E), and
  probabilistic forecasts judged by a spike-aware metric.

## Check with the daily job's exact settings

`tools/v5_check.py` (retrain every day on all stored history, as `python -m pricefc daily` does),
1 Aug – 1 Dec 2026, 2905 hours, median price 172:

| | RMSE | % of median | MAE |
|---|---|---|---|
| v4 (before) | 30.04 | 17.5 % | 20.41 |
| **v5 (this change)** | **27.32** | **15.9 %** | **18.44** |
| baseline (yesterday) | 60.01 | 34.9 % | – |

Per month: Aug 20.7 → 19.7, Sep 35.5 → 32.2, Oct 29.1 → 27.2, Nov 33.7 → 29.3.

## Full tables

## Per year

| year | hours | median price | base (current v4) | +gas/CO2 | +neighbour prices | +cross-border flows | +all | +all, L2 loss | +all, evening x3 weight | +all, huber+L2 ensemble | base, huber+L2 ensemble | +all, separate evening model | baseline (yesterday) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 8784 | 28.2 | 5.3 (19%) | 5.3 (19%) | 5.3 (19%) | 5.3 (19%) | 5.3 (19%) | 5.4 (19%) | 5.3 (19%) | 5.3 (19%) | 5.3 (19%) | 5.3 (19%) | 10.2 (36%) |
| 2017 | 8760 | 33.8 | 6.9 (20%) | 6.9 (20%) | 6.7 (20%) | 6.9 (20%) | 6.7 (20%) | 6.8 (20%) | 6.6 (20%) | 6.7 (20%) | 6.9 (20%) | 6.8 (20%) | 15.6 (46%) |
| 2018 | 8760 | 45.1 | 6.3 (14%) | 6.2 (14%) | 6.0 (13%) | 6.3 (14%) | 6.0 (13%) | 6.0 (13%) | 6.0 (13%) | 6.0 (13%) | 6.3 (14%) | 6.0 (13%) | 15.1 (33%) |
| 2019 | 8760 | 38.1 | 6.3 (17%) | 6.2 (16%) | 6.1 (16%) | 6.3 (17%) | 6.1 (16%) | 6.1 (16%) | 6.2 (16%) | 6.1 (16%) | 6.3 (17%) | 6.2 (16%) | 15.3 (40%) |
| 2020 | 8736 | 31.0 | 6.7 (22%) | 6.8 (22%) | 6.6 (21%) | 6.8 (22%) | 6.8 (22%) | 6.8 (22%) | 6.8 (22%) | 6.7 (22%) | 6.7 (22%) | 6.9 (22%) | 15.3 (49%) |
| 2021 | 8760 | 75.5 | 21.4 (28%) | 19.7 (26%) | 20.5 (27%) | 21.0 (28%) | 19.9 (26%) | 19.4 (26%) | 20.0 (27%) | 19.5 (26%) | 21.0 (28%) | 20.5 (27%) | 43.7 (58%) |
| 2022 | 8760 | 208.3 | 39.8 (19%) | 38.2 (18%) | 39.2 (19%) | 40.0 (19%) | 37.8 (18%) | 36.9 (18%) | 38.3 (18%) | 37.0 (18%) | 39.7 (19%) | 38.2 (18%) | 82.6 (40%) |
| 2023 | 8760 | 98.0 | 20.8 (21%) | 19.2 (20%) | 19.6 (20%) | 21.0 (21%) | 19.0 (19%) | 19.0 (19%) | 19.0 (19%) | 18.8 (19%) | 20.6 (21%) | 19.2 (20%) | 40.3 (41%) |
| 2024 | 8784 | 79.6 | 23.2 (29%) | 23.3 (29%) | 24.0 (30%) | 23.3 (29%) | 24.6 (31%) | 22.5 (28%) | 24.1 (30%) | 23.4 (29%) | 22.5 (28%) | 25.0 (31%) | 44.3 (56%) |
| 2025 | 8760 | 92.4 | 20.9 (23%) | 20.6 (22%) | 20.9 (23%) | 19.9 (22%) | 20.0 (22%) | 19.7 (21%) | 20.3 (22%) | 19.6 (21%) | 20.3 (22%) | 19.9 (22%) | 40.4 (44%) |
| 2026 | 7968 | 121.3 | 28.4 (23%) | 27.5 (23%) | 27.8 (23%) | 28.3 (23%) | 27.6 (23%) | 27.7 (23%) | 27.6 (23%) | 27.3 (23%) | 28.4 (23%) | 27.8 (23%) | 52.0 (43%) |

**All years:** base (current v4) 20.05, +gas/CO2 19.32, +neighbour prices 19.72, +cross-border flows 19.97, +all 19.33, +all, L2 loss 18.87, +all, evening x3 weight 19.40, +all, huber+L2 ensemble 18.92, base, huber+L2 ensemble 19.85, +all, separate evening model 19.54, baseline (yesterday) 40.02 (median price 53.1)

## 1 Aug 2026 – today (the period of the LinkedIn discussion)

| period | hours | median price | base (current v4) | +gas/CO2 | +neighbour prices | +cross-border flows | +all | +all, L2 loss | +all, evening x3 weight | +all, huber+L2 ensemble | base, huber+L2 ensemble | +all, separate evening model | baseline (yesterday) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aug–Nov 2026 | 2881 | 171.0 | 31.0 (18%) | 29.5 (17%) | 28.8 (17%) | 30.8 (18%) | 29.1 (17%) | 28.6 (17%) | 29.5 (17%) | 28.2 (17%) | 30.7 (18%) | 29.1 (17%) | 60.1 (35%) |

## Evening peak hours only (17–21 h), per year

| year | hours | median price | base (current v4) | +gas/CO2 | +neighbour prices | +cross-border flows | +all | +all, L2 loss | +all, evening x3 weight | +all, huber+L2 ensemble | base, huber+L2 ensemble | +all, separate evening model | baseline (yesterday) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 1830 | 33.3 | 4.7 (14%) | 4.7 (14%) | 4.6 (14%) | 4.7 (14%) | 4.6 (14%) | 4.6 (14%) | 4.6 (14%) | 4.6 (14%) | 4.7 (14%) | 4.7 (14%) | 8.6 (26%) |
| 2017 | 1825 | 39.7 | 6.1 (15%) | 6.1 (15%) | 6.1 (15%) | 6.0 (15%) | 6.0 (15%) | 6.1 (15%) | 5.9 (15%) | 6.0 (15%) | 6.1 (15%) | 6.4 (16%) | 14.1 (35%) |
| 2018 | 1825 | 51.7 | 5.9 (11%) | 5.8 (11%) | 5.6 (11%) | 5.8 (11%) | 5.6 (11%) | 5.5 (11%) | 5.5 (11%) | 5.5 (11%) | 5.9 (11%) | 5.6 (11%) | 12.6 (24%) |
| 2019 | 1825 | 45.1 | 5.7 (13%) | 5.7 (13%) | 5.7 (13%) | 5.8 (13%) | 5.7 (13%) | 5.7 (13%) | 5.7 (13%) | 5.7 (13%) | 5.8 (13%) | 6.4 (14%) | 13.3 (29%) |
| 2020 | 1820 | 38.5 | 8.6 (22%) | 8.6 (22%) | 8.5 (22%) | 8.6 (22%) | 8.6 (22%) | 8.6 (22%) | 8.8 (23%) | 8.5 (22%) | 8.6 (22%) | 9.0 (23%) | 14.7 (38%) |
| 2021 | 1825 | 88.6 | 22.9 (26%) | 20.7 (23%) | 21.8 (25%) | 22.2 (25%) | 20.7 (23%) | 20.4 (23%) | 21.5 (24%) | 20.4 (23%) | 22.5 (25%) | 23.5 (26%) | 42.0 (47%) |
| 2022 | 1825 | 249.1 | 42.3 (17%) | 39.7 (16%) | 41.0 (16%) | 42.0 (17%) | 38.9 (16%) | 38.6 (15%) | 39.5 (16%) | 38.4 (15%) | 42.6 (17%) | 40.6 (16%) | 77.5 (31%) |
| 2023 | 1825 | 122.0 | 23.2 (19%) | 21.3 (17%) | 21.9 (18%) | 23.4 (19%) | 21.1 (17%) | 21.2 (17%) | 21.1 (17%) | 21.0 (17%) | 23.0 (19%) | 21.9 (18%) | 40.0 (33%) |
| 2024 | 1830 | 101.5 | 35.8 (35%) | 36.2 (36%) | 36.1 (36%) | 35.8 (35%) | 37.0 (36%) | 33.9 (33%) | 35.1 (35%) | 35.3 (35%) | 34.5 (34%) | 38.3 (38%) | 56.9 (56%) |
| 2025 | 1825 | 115.9 | 29.0 (25%) | 28.8 (25%) | 29.1 (25%) | 27.7 (24%) | 28.1 (24%) | 27.5 (24%) | 28.8 (25%) | 27.4 (24%) | 27.6 (24%) | 28.0 (24%) | 49.4 (43%) |
| 2026 | 1660 | 151.5 | 37.9 (25%) | 37.2 (25%) | 36.8 (24%) | 38.1 (25%) | 37.7 (25%) | 36.7 (24%) | 37.9 (25%) | 36.7 (24%) | 37.4 (25%) | 38.2 (25%) | 62.8 (41%) |

## Per month, last 12 months

| month | hours | median price | base (current v4) | +gas/CO2 | +neighbour prices | +cross-border flows | +all | +all, L2 loss | +all, evening x3 weight | +all, huber+L2 ensemble | base, huber+L2 ensemble | +all, separate evening model | baseline (yesterday) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-11 | 24 | 82.0 | 5.2 (6%) | 4.9 (6%) | 4.0 (5%) | 5.7 (7%) | 4.3 (5%) | 4.5 (5%) | 4.7 (6%) | 4.4 (5%) | 5.0 (6%) | 4.5 (5%) | 13.0 (16%) |
| 2025-12 | 744 | 90.0 | 16.0 (18%) | 16.7 (19%) | 16.8 (19%) | 16.0 (18%) | 15.9 (18%) | 17.0 (19%) | 16.9 (19%) | 16.3 (18%) | 17.6 (20%) | 15.1 (17%) | 30.0 (33%) |
| 2026-01 | 744 | 104.9 | 16.7 (16%) | 16.3 (16%) | 17.4 (17%) | 16.8 (16%) | 17.1 (16%) | 18.4 (18%) | 16.8 (16%) | 17.3 (17%) | 16.3 (16%) | 17.3 (17%) | 38.2 (36%) |
| 2026-02 | 672 | 98.0 | 13.3 (14%) | 13.5 (14%) | 12.5 (13%) | 13.5 (14%) | 12.7 (13%) | 12.7 (13%) | 12.9 (13%) | 12.5 (13%) | 13.1 (13%) | 12.6 (13%) | 23.9 (24%) |
| 2026-03 | 743 | 107.0 | 20.3 (19%) | 18.6 (17%) | 19.8 (19%) | 20.7 (19%) | 19.1 (18%) | 19.0 (18%) | 19.6 (18%) | 18.9 (18%) | 20.2 (19%) | 19.7 (18%) | 50.8 (47%) |
| 2026-04 | 720 | 101.2 | 31.7 (31%) | 33.0 (33%) | 32.5 (32%) | 31.9 (32%) | 32.7 (32%) | 32.9 (33%) | 32.6 (32%) | 32.8 (32%) | 31.7 (31%) | 32.9 (33%) | 54.6 (54%) |
| 2026-05 | 744 | 116.5 | 37.0 (32%) | 34.7 (30%) | 38.1 (33%) | 36.3 (31%) | 35.3 (30%) | 37.6 (32%) | 34.4 (30%) | 36.2 (31%) | 37.8 (32%) | 35.1 (30%) | 50.3 (43%) |
| 2026-06 | 720 | 113.1 | 36.4 (32%) | 35.5 (31%) | 36.2 (32%) | 36.4 (32%) | 37.0 (33%) | 36.2 (32%) | 37.0 (33%) | 36.5 (32%) | 35.3 (31%) | 36.9 (33%) | 59.6 (53%) |
| 2026-07 | 744 | 121.9 | 21.8 (18%) | 22.6 (19%) | 22.1 (18%) | 21.4 (18%) | 21.6 (18%) | 22.0 (18%) | 21.1 (17%) | 21.4 (18%) | 23.0 (19%) | 23.1 (19%) | 40.2 (33%) |
| 2026-08 | 744 | 145.7 | 21.0 (14%) | 20.1 (14%) | 19.9 (14%) | 20.8 (14%) | 19.7 (14%) | 21.5 (15%) | 20.2 (14%) | 20.4 (14%) | 21.6 (15%) | 20.3 (14%) | 40.6 (28%) |
| 2026-09 | 720 | 159.2 | 36.7 (23%) | 34.4 (22%) | 33.8 (21%) | 36.3 (23%) | 34.2 (22%) | 33.2 (21%) | 33.3 (21%) | 33.2 (21%) | 35.1 (22%) | 34.8 (22%) | 71.2 (45%) |
| 2026-10 | 745 | 174.1 | 31.0 (18%) | 30.1 (17%) | 28.8 (17%) | 31.2 (18%) | 30.2 (17%) | 30.2 (17%) | 32.6 (19%) | 29.6 (17%) | 32.3 (19%) | 30.9 (18%) | 61.3 (35%) |
| 2026-11 | 672 | 228.5 | 33.4 (15%) | 31.7 (14%) | 31.0 (14%) | 33.1 (14%) | 30.5 (13%) | 28.2 (12%) | 30.4 (13%) | 28.4 (12%) | 32.3 (14%) | 28.9 (13%) | 63.8 (28%) |

Best overall: **+all, L2 loss**. Its worst 5 % of hours carry 72% of the squared error.
