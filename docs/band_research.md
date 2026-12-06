# Narrower P10/P90 band at the same coverage, and P25/P50/P75

**Ask:** make the price band narrower while keeping, or raising, the share of hours that land inside it.

**Result (shipped):** the P10/P90 band now comes from quantile models at 0.2/0.8, widened by conformal calibration to an 82 % target. Hourly walk-forward 2022-01-01 to 2026-12-02, production training settings, v6 inputs:

| period | before: inside | before: width | after: inside | after: width | width change |
|---|---|---|---|---|---|
| 5 years (2022–2026) | 80.2% | 43.9 | 82.0% | 43.1 | -1.9% |
| Aug–Dec 2026 | 79.7% | 52.2 | 79.7% | 47.1 | -9.7% |
| 2026 | 79.5% | 41.0 | 80.7% | 37.8 | -7.7% |

Width = mean P90 − P10 in EUR/MWh. Interval (Winkler) score is lower too: 70.2 → 69.9 (5 years), 76.9 → 73.3 (Aug–Dec 2026).

Why it works: models fitted straight at 0.1/0.9 overfit the tails (only 58 % of hours inside before calibration), so a large constant correction had to be added to every hour. Models at 0.2/0.8 are fitted on more data per tail and need only the correction, which is the same in every hour; the spread between hours comes from the models, which know the situation better.

Caveat: the 82 % target was chosen on this same walk-forward (the narrowest setting that kept coverage in both periods). Among 4 target levels and 12 model × calibration pairs this is a small choice, but treat the Aug–Dec gain as an estimate.

**New output: P25/P50/P75** (a 50 % band and the median, like probabilistic vendors publish). Regularised quantile models at 0.25/0.5/0.75; P25/P75 stretched around P50 so that 50 % of hours land inside (calibrated on the last 60 days, like P10/P90). 5 years: 50.2 % inside, mean width 23.0 EUR/MWh; Aug–Dec 2026: 51.7 %, 29.7. Comparing with a vendor's P25–P75, compare it with this band, not with P10–P90.

**What did not help:** changing only the calibration step (22 variants: width-proportional, per side, per hour block, recent-error scaled, asymmetric tails, other windows). At equal coverage today's constant correction was already the narrowest. Regularised and bagged 0.1/0.9 models: lower interval score but not narrower.

Sources: GitHub Actions runs 47560603203 (`tools/band_research.py`) and 47560889032 (`tools/band_model_research.py`).

---

# Sharper quantile models: P10/P90 width at equal coverage

Walk-forward 2022-01-01 – 2026-12-02, retrained every 7 days, production training settings, v6 inputs. Width in EUR/MWh; Winkler = interval score (lower is better).

Selected: **inner + add calibration at level 0.82** — narrowest 5-year width with coverage at least today's in both the 5 years and Aug–Dec 2026.

## Today vs selected

| period | today: inside | today: width | today: Winkler | new: inside | new: width | new: Winkler | width change |
|---|---|---|---|---|---|---|---|
| 5y | 80.2% | 43.9 | 70.2 | 82.0% | 43.1 | 69.9 | -1.9% |
| Aug–Dec 2026 | 79.7% | 52.2 | 76.9 | 79.7% | 47.1 | 73.3 | -9.7% |
| 2022 | 80.2% | 81.7 | 125.0 | 81.1% | 81.0 | 124.3 | -0.8% |
| 2023 | 81.1% | 33.1 | 51.7 | 83.4% | 34.1 | 51.9 | +3.1% |
| 2024 | 79.7% | 31.7 | 54.5 | 81.8% | 30.9 | 56.0 | -2.5% |
| 2025 | 80.5% | 33.7 | 53.3 | 82.6% | 32.9 | 52.9 | -2.2% |
| 2026 | 79.5% | 41.0 | 68.5 | 80.7% | 37.8 | 66.5 | -7.7% |

## Every model × calibration at level 0.80

| model | calibration | inside 5y | width 5y | Winkler 5y | inside Aug–Dec | width Aug–Dec | Winkler Aug–Dec |
|---|---|---|---|---|---|---|---|
| base | add | 80.2% | 43.9 | 70.2 | 79.7% | 52.2 | 76.9 |
| base | scaled | 80.2% | 48.3 | 70.6 | 81.2% | 57.8 | 78.8 |
| base | mixed25 | 80.1% | 45.5 | 69.7 | 80.6% | 54.8 | 77.5 |
| base | raw | 58.0% | 28.6 | 77.9 | 66.1% | 42.1 | 80.1 |
| reg | add | 80.2% | 44.1 | 68.8 | 80.7% | 54.1 | 75.2 |
| reg | scaled | 80.1% | 48.0 | 69.8 | 82.2% | 59.3 | 77.3 |
| reg | mixed25 | 80.1% | 45.8 | 68.9 | 81.8% | 56.4 | 76.0 |
| reg | raw | 63.0% | 32.3 | 73.6 | 71.2% | 47.0 | 76.5 |
| inner | add | 80.1% | 41.0 | 69.8 | 77.8% | 45.2 | 73.5 |
| inner | scaled | 80.0% | 50.4 | 73.7 | 80.2% | 58.8 | 80.0 |
| inner | mixed25 | 80.0% | 43.0 | 69.5 | 79.3% | 49.0 | 74.1 |
| inner | raw | 38.1% | 16.4 | 91.3 | 44.3% | 24.6 | 90.4 |
| bag | add | 80.1% | 44.0 | 68.6 | 80.5% | 54.6 | 75.6 |
| bag | scaled | 80.0% | 47.8 | 69.4 | 81.9% | 59.6 | 77.5 |
| bag | mixed25 | 80.1% | 45.7 | 68.6 | 81.4% | 56.9 | 76.3 |
| bag | raw | 63.6% | 32.9 | 73.1 | 71.8% | 47.7 | 76.8 |

## Candidates holding today's coverage in both periods (narrowest first)

| model | calibration | level | inside 5y | width 5y | inside Aug–Dec | width Aug–Dec |
|---|---|---|---|---|---|---|
| inner | add | 0.82 | 82.0% | 43.1 | 79.7% | 47.1 |
| base | add | 0.80 | 80.2% | 43.9 | 79.7% | 52.2 |
| inner | mixed25 | 0.81 | 81.0% | 44.1 | 80.3% | 50.3 |
| inner | add | 0.83 | 82.9% | 44.3 | 80.7% | 48.1 |
| bag | add | 0.81 | 81.1% | 44.9 | 81.3% | 55.4 |
| base | add | 0.81 | 81.2% | 45.0 | 80.5% | 53.0 |
| reg | add | 0.81 | 81.1% | 45.0 | 81.6% | 54.9 |
| inner | mixed25 | 0.82 | 82.1% | 45.4 | 81.1% | 51.4 |
| bag | add | 0.82 | 82.1% | 45.9 | 82.0% | 56.3 |
| base | add | 0.82 | 82.1% | 46.0 | 81.2% | 54.0 |
| reg | add | 0.82 | 82.1% | 46.0 | 82.4% | 55.8 |
| inner | mixed25 | 0.83 | 83.1% | 46.6 | 82.2% | 52.6 |

## P25/P50/P75 (reg models, 50 % band calibrated around P50)

| period | inside P25–P75 | width | below P50 | P50 MAE | P25–P75 inside selected P10–P90 |
|---|---|---|---|---|---|
| 5y | 50.2% | 23.0 | 48.6% | 14.0 | 89.4% |
| Aug–Dec 2026 | 51.7% | 29.7 | 43.9% | 15.6 | 84.5% |
| 2022 | 50.3% | 44.0 | 47.0% | 25.8 | 81.9% |
| 2023 | 50.0% | 16.6 | 49.1% | 10.2 | 91.2% |
| 2024 | 49.6% | 15.6 | 52.5% | 10.9 | 93.1% |
| 2025 | 50.7% | 17.9 | 49.4% | 10.7 | 91.6% |
| 2026 | 50.6% | 21.7 | 44.7% | 13.1 | 88.8% |

Full table: band_model_research.csv

---

# Sharper P10/P90 band at the same coverage

Hourly walk-forward 2022-01-01 – 2026-12-02 (raw quantiles from run 46889233813), only the calibration step varies. Target coverage 80 %. Width in EUR/MWh.

Selected: **add at level 0.80** (narrowest 5-year mean width with coverage at least today's in both the 5 years and Aug–Dec 2026).

## Today vs selected, per period

| period | hours | today: inside | today: width | today: Winkler | new: inside | new: width | new: Winkler | width change |
|---|---|---|---|---|---|---|---|---|
| 5y | 42681 | 79.9% | 47.8 | 75.0 | 79.9% | 47.8 | 75.0 | +0.0% |
| aug_dec_2026 | 2929 | 78.1% | 56.9 | 87.8 | 78.1% | 56.9 | 87.8 | +0.0% |
| 2022 | 8361 | 80.0% | 84.3 | 128.4 | 80.0% | 84.3 | 128.4 | +0.0% |
| 2023 | 8760 | 80.6% | 37.8 | 56.0 | 80.6% | 37.8 | 56.0 | +0.0% |
| 2024 | 8784 | 79.4% | 35.0 | 58.1 | 79.4% | 35.0 | 58.1 | +0.0% |
| 2025 | 8760 | 80.5% | 38.0 | 57.6 | 80.5% | 38.0 | 57.6 | +0.0% |
| 2026 | 8016 | 78.8% | 45.6 | 77.5 | 78.8% | 45.6 | 77.5 | +0.0% |

## All methods at level 0.80 (5 years | Aug–Dec 2026)

| method | inside 5y | width 5y | Winkler 5y | inside Aug–Dec | width Aug–Dec | Winkler Aug–Dec |
|---|---|---|---|---|---|---|
| add | 79.9% | 47.8 | 75.0 | 78.1% | 56.9 | 87.8 |
| add_asym | 79.7% | 47.7 | 75.2 | 77.9% | 56.8 | 88.1 |
| scaled | 79.8% | 51.6 | 75.1 | 79.8% | 65.7 | 89.7 |
| scaled_side | 79.9% | 58.3 | 82.6 | 79.7% | 79.4 | 105.1 |
| mixed10 | 79.9% | 50.2 | 74.7 | 79.6% | 62.7 | 88.5 |
| mixed25 | 79.8% | 49.4 | 74.6 | 78.6% | 60.8 | 87.9 |
| add_hour | 79.5% | 48.0 | 75.1 | 77.5% | 57.5 | 87.0 |
| scaled_hour | 79.6% | 51.6 | 75.4 | 79.7% | 66.3 | 90.0 |
| split05 | 79.5% | 50.4 | 78.1 | 78.5% | 59.0 | 90.7 |
| scaled_split05 | 79.6% | 54.7 | 79.2 | 80.0% | 71.2 | 95.7 |
| split07 | 79.5% | 48.5 | 76.2 | 78.2% | 57.5 | 89.1 |
| scaled_split07 | 79.6% | 52.3 | 76.6 | 79.3% | 68.0 | 92.2 |
| split13 | 79.7% | 48.8 | 76.2 | 78.6% | 58.8 | 88.9 |
| scaled_split13 | 79.7% | 52.8 | 76.9 | 80.1% | 68.2 | 92.1 |
| split15 | 79.8% | 51.0 | 78.4 | 78.9% | 61.3 | 90.9 |
| scaled_split15 | 79.7% | 55.4 | 79.7 | 80.3% | 71.2 | 95.8 |
| scaled_vol | 80.0% | 50.0 | 75.2 | 80.4% | 62.0 | 88.8 |
| mixed_vol | 79.9% | 50.6 | 74.6 | 79.9% | 63.5 | 88.4 |
| add_w30 | 79.9% | 48.0 | 75.0 | 78.6% | 57.5 | 88.1 |
| scaled_w30 | 79.6% | 51.4 | 75.2 | 79.6% | 65.3 | 89.9 |
| add_w120 | 80.0% | 47.6 | 75.1 | 76.0% | 54.6 | 87.9 |
| scaled_w120 | 79.9% | 51.6 | 75.1 | 78.4% | 64.1 | 89.5 |

## Candidates holding today's coverage in both periods (narrowest first)

| method | level | inside 5y | width 5y | inside Aug–Dec | width Aug–Dec |
|---|---|---|---|---|---|
| add | 0.80 | 79.9% | 47.8 | 78.1% | 56.9 |
| add_asym | 0.81 | 80.6% | 48.8 | 79.0% | 57.9 |
| add | 0.81 | 80.9% | 48.8 | 78.9% | 58.0 |
| add_w30 | 0.81 | 80.8% | 49.1 | 79.6% | 58.6 |
| add_hour | 0.81 | 80.5% | 49.1 | 78.9% | 58.5 |
| split07 | 0.81 | 80.5% | 49.4 | 79.1% | 58.4 |
| add_asym | 0.82 | 81.6% | 49.9 | 79.9% | 59.1 |
| add | 0.82 | 81.9% | 49.9 | 79.8% | 59.0 |
| scaled_vol | 0.80 | 80.0% | 50.0 | 80.4% | 62.0 |
| add_w30 | 0.82 | 81.8% | 50.2 | 80.4% | 59.8 |
| add_hour | 0.82 | 81.6% | 50.3 | 80.0% | 59.6 |
| split07 | 0.82 | 81.6% | 50.3 | 80.1% | 59.2 |
| split13 | 0.81 | 80.7% | 50.5 | 79.9% | 60.7 |
| mixed25 | 0.81 | 80.9% | 50.6 | 80.2% | 62.0 |
| add_w120 | 0.83 | 82.9% | 50.9 | 78.8% | 57.8 |

## P25/P75 (50 % band)

| period | around q50: inside | width | around forecast: inside | width | inside selected P10–P90 |
|---|---|---|---|---|---|
| 5y | 50.0% | 25.2 | 50.0% | 27.0 | 100.0% |
| aug_dec_2026 | 50.4% | 32.2 | 52.5% | 36.3 | 100.0% |
| 2022 | 50.7% | 43.7 | 50.8% | 44.8 | 100.0% |
| 2023 | 49.6% | 19.5 | 49.5% | 21.3 | 100.0% |
| 2024 | 49.5% | 17.8 | 49.4% | 19.2 | 100.0% |
| 2025 | 49.9% | 20.3 | 49.7% | 22.5 | 100.0% |
| 2026 | 50.5% | 25.5 | 50.8% | 28.1 | 100.0% |

Full table: band_research.csv
