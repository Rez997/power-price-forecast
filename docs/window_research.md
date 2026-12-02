# Training on more history, weighted for RMSE

Walk-forward from 2022-01-01, retrained every 7 days on data before each week only. Same hours for every variant of a setting. RMSE/MAE in EUR/MWh.

## reference

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all (2022-01-01 – 2026-12-02) | 2y, hl90, Huber+L2 (production) | 43080 | 24.64 | 24.0% | 14.55 |
| all (2022-01-01 – 2026-12-02) | 3y, hl90, Huber+L2 | 43080 | 24.82 | 24.2% | 14.60 |
| all (2022-01-01 – 2026-12-02) | 5y, hl90, Huber+L2 | 43080 | 24.99 | 24.3% | 14.61 |
| all (2022-01-01 – 2026-12-02) | all, hl90, Huber+L2 | 43080 | 25.05 | 24.4% | 14.65 |
| all (2022-01-01 – 2026-12-02) | all, hl365, Huber+L2 | 43080 | 24.67 | 24.0% | 14.41 |
| all (2022-01-01 – 2026-12-02) | all, no decay, Huber+L2 | 43080 | 25.07 | 24.4% | 14.63 |
| all (2022-01-01 – 2026-12-02) | all, hl90, L2 | 43080 | 25.13 | 24.5% | 14.77 |
| all (2022-01-01 – 2026-12-02) | all, hl365, L2 | 43080 | 24.61 | 24.0% | 14.49 |
| all (2022-01-01 – 2026-12-02) | all, hl365, L2, big | 43080 | 23.99 | 23.4% | 13.96 |
| all (2022-01-01 – 2026-12-02) | all, hl365, Huber+L2, big | 43080 | 24.06 | 23.4% | 13.87 |
| 2022 | 2y, hl90, Huber+L2 (production) | 8760 | 35.00 | 16.8% | 24.76 |
| 2022 | 3y, hl90, Huber+L2 | 8760 | 35.18 | 16.9% | 24.94 |
| 2022 | 5y, hl90, Huber+L2 | 8760 | 35.36 | 17.0% | 25.01 |
| 2022 | all, hl90, Huber+L2 | 8760 | 35.36 | 17.0% | 25.01 |
| 2022 | all, hl365, Huber+L2 | 8760 | 35.26 | 16.9% | 24.90 |
| 2022 | all, no decay, Huber+L2 | 8760 | 34.90 | 16.8% | 24.56 |
| 2022 | all, hl90, L2 | 8760 | 35.21 | 16.9% | 25.05 |
| 2022 | all, hl365, L2 | 8760 | 35.07 | 16.8% | 24.93 |
| 2022 | all, hl365, L2, big | 8760 | 34.63 | 16.6% | 24.46 |
| 2022 | all, hl365, Huber+L2, big | 8760 | 34.79 | 16.7% | 24.46 |
| 2023 | 2y, hl90, Huber+L2 (production) | 8760 | 17.71 | 18.1% | 11.31 |
| 2023 | 3y, hl90, Huber+L2 | 8760 | 17.73 | 18.1% | 11.26 |
| 2023 | 5y, hl90, Huber+L2 | 8760 | 17.85 | 18.2% | 11.31 |
| 2023 | all, hl90, Huber+L2 | 8760 | 17.85 | 18.2% | 11.31 |
| 2023 | all, hl365, Huber+L2 | 8760 | 17.59 | 17.9% | 11.04 |
| 2023 | all, no decay, Huber+L2 | 8760 | 17.74 | 18.1% | 11.12 |
| 2023 | all, hl90, L2 | 8760 | 18.06 | 18.4% | 11.40 |
| 2023 | all, hl365, L2 | 8760 | 17.78 | 18.1% | 11.15 |
| 2023 | all, hl365, L2, big | 8760 | 17.05 | 17.4% | 10.58 |
| 2023 | all, hl365, Huber+L2, big | 8760 | 16.89 | 17.2% | 10.43 |
| 2024 | 2y, hl90, Huber+L2 (production) | 8784 | 22.21 | 27.9% | 10.95 |
| 2024 | 3y, hl90, Huber+L2 | 8784 | 22.35 | 28.1% | 11.03 |
| 2024 | 5y, hl90, Huber+L2 | 8784 | 22.79 | 28.6% | 11.03 |
| 2024 | all, hl90, Huber+L2 | 8784 | 23.02 | 28.9% | 11.12 |
| 2024 | all, hl365, Huber+L2 | 8784 | 22.89 | 28.8% | 11.17 |
| 2024 | all, no decay, Huber+L2 | 8784 | 24.36 | 30.6% | 11.57 |
| 2024 | all, hl90, L2 | 8784 | 22.68 | 28.5% | 11.18 |
| 2024 | all, hl365, L2 | 8784 | 22.27 | 28.0% | 11.17 |
| 2024 | all, hl365, L2, big | 8784 | 21.89 | 27.5% | 10.65 |
| 2024 | all, hl365, Huber+L2, big | 8784 | 22.23 | 27.9% | 10.59 |
| 2025 | 2y, hl90, Huber+L2 (production) | 8760 | 19.23 | 20.8% | 11.54 |
| 2025 | 3y, hl90, Huber+L2 | 8760 | 19.60 | 21.2% | 11.52 |
| 2025 | 5y, hl90, Huber+L2 | 8760 | 20.13 | 21.8% | 11.57 |
| 2025 | all, hl90, Huber+L2 | 8760 | 19.98 | 21.6% | 11.58 |
| 2025 | all, hl365, Huber+L2 | 8760 | 19.64 | 21.3% | 11.36 |
| 2025 | all, no decay, Huber+L2 | 8760 | 19.91 | 21.5% | 11.63 |
| 2025 | all, hl90, L2 | 8760 | 20.11 | 21.8% | 11.71 |
| 2025 | all, hl365, L2 | 8760 | 19.83 | 21.5% | 11.44 |
| 2025 | all, hl365, L2, big | 8760 | 18.60 | 20.1% | 10.81 |
| 2025 | all, hl365, Huber+L2, big | 8760 | 18.82 | 20.4% | 10.78 |
| 2026 | 2y, hl90, Huber+L2 (production) | 8016 | 25.25 | 20.7% | 14.18 |
| 2026 | 3y, hl90, Huber+L2 | 8016 | 25.44 | 20.9% | 14.23 |
| 2026 | 5y, hl90, Huber+L2 | 8016 | 25.11 | 20.6% | 14.10 |
| 2026 | all, hl90, Huber+L2 | 8016 | 25.34 | 20.8% | 14.19 |
| 2026 | all, hl365, Huber+L2 | 8016 | 24.05 | 19.8% | 13.53 |
| 2026 | all, no decay, Huber+L2 | 8016 | 24.86 | 20.4% | 14.26 |
| 2026 | all, hl90, L2 | 8016 | 26.04 | 21.4% | 14.51 |
| 2026 | all, hl365, L2 | 8016 | 24.30 | 20.0% | 13.70 |
| 2026 | all, hl365, L2, big | 8016 | 23.70 | 19.5% | 13.26 |
| 2026 | all, hl365, Huber+L2, big | 8016 | 23.40 | 19.2% | 13.05 |
| Aug–Dec 2026 | 2y, hl90, Huber+L2 (production) | 2929 | 24.74 | 14.4% | 16.49 |
| Aug–Dec 2026 | 3y, hl90, Huber+L2 | 2929 | 24.82 | 14.4% | 16.55 |
| Aug–Dec 2026 | 5y, hl90, Huber+L2 | 2929 | 24.24 | 14.1% | 16.22 |
| Aug–Dec 2026 | all, hl90, Huber+L2 | 2929 | 24.68 | 14.3% | 16.53 |
| Aug–Dec 2026 | all, hl365, Huber+L2 | 2929 | 23.59 | 13.7% | 15.90 |
| Aug–Dec 2026 | all, no decay, Huber+L2 | 2929 | 25.18 | 14.6% | 17.09 |
| Aug–Dec 2026 | all, hl90, L2 | 2929 | 25.58 | 14.8% | 17.00 |
| Aug–Dec 2026 | all, hl365, L2 | 2929 | 24.05 | 14.0% | 16.19 |
| Aug–Dec 2026 | all, hl365, L2, big | 2929 | 23.84 | 13.8% | 15.81 |
| Aug–Dec 2026 | all, hl365, Huber+L2, big | 2929 | 23.37 | 13.6% | 15.50 |

## early

| period | variant | hours | RMSE | % of median | MAE |
|---|---|---|---|---|---|
| all (2024-03-07 – 2026-12-02) | 2y, hl90, Huber+L2 (production) | 23976 | 26.14 | 27.2% | 15.45 |
| all (2024-03-07 – 2026-12-02) | 3y, hl90, Huber+L2 | 23976 | 26.19 | 27.2% | 15.36 |
| all (2024-03-07 – 2026-12-02) | 5y, hl90, Huber+L2 | 23976 | 26.37 | 27.4% | 15.40 |
| all (2024-03-07 – 2026-12-02) | all, hl90, Huber+L2 | 23976 | 26.42 | 27.4% | 15.44 |
| all (2024-03-07 – 2026-12-02) | all, hl365, Huber+L2 | 23976 | 26.32 | 27.3% | 15.22 |
| all (2024-03-07 – 2026-12-02) | all, no decay, Huber+L2 | 23976 | 26.87 | 27.9% | 15.55 |
| all (2024-03-07 – 2026-12-02) | all, hl90, L2 | 23976 | 26.41 | 27.4% | 15.49 |
| all (2024-03-07 – 2026-12-02) | all, hl365, L2 | 23976 | 26.47 | 27.5% | 15.39 |
| all (2024-03-07 – 2026-12-02) | all, hl365, L2, big | 23976 | 26.02 | 27.0% | 14.90 |
| all (2024-03-07 – 2026-12-02) | all, hl365, Huber+L2, big | 23976 | 25.87 | 26.9% | 14.76 |
| 2024 | 2y, hl90, Huber+L2 (production) | 7200 | 26.36 | 32.0% | 14.42 |
| 2024 | 3y, hl90, Huber+L2 | 7200 | 26.37 | 32.0% | 14.42 |
| 2024 | 5y, hl90, Huber+L2 | 7200 | 26.60 | 32.3% | 14.42 |
| 2024 | all, hl90, Huber+L2 | 7200 | 26.60 | 32.3% | 14.42 |
| 2024 | all, hl365, Huber+L2 | 7200 | 27.87 | 33.8% | 14.70 |
| 2024 | all, no decay, Huber+L2 | 7200 | 29.15 | 35.4% | 15.20 |
| 2024 | all, hl90, L2 | 7200 | 26.19 | 31.8% | 14.37 |
| 2024 | all, hl365, L2 | 7200 | 27.34 | 33.2% | 14.70 |
| 2024 | all, hl365, L2, big | 7200 | 27.33 | 33.2% | 14.43 |
| 2024 | all, hl365, Huber+L2, big | 7200 | 27.52 | 33.4% | 14.36 |
| 2025 | 2y, hl90, Huber+L2 (production) | 8760 | 22.10 | 23.9% | 13.88 |
| 2025 | 3y, hl90, Huber+L2 | 8760 | 22.13 | 23.9% | 13.69 |
| 2025 | 5y, hl90, Huber+L2 | 8760 | 22.33 | 24.2% | 13.71 |
| 2025 | all, hl90, Huber+L2 | 8760 | 22.33 | 24.2% | 13.71 |
| 2025 | all, hl365, Huber+L2 | 8760 | 22.49 | 24.3% | 13.77 |
| 2025 | all, no decay, Huber+L2 | 8760 | 22.42 | 24.3% | 13.93 |
| 2025 | all, hl90, L2 | 8760 | 22.33 | 24.2% | 13.79 |
| 2025 | all, hl365, L2 | 8760 | 23.17 | 25.1% | 14.00 |
| 2025 | all, hl365, L2, big | 8760 | 22.29 | 24.1% | 13.44 |
| 2025 | all, hl365, Huber+L2, big | 8760 | 22.05 | 23.9% | 13.34 |
| 2026 | 2y, hl90, Huber+L2 (production) | 8016 | 29.76 | 24.4% | 18.09 |
| 2026 | 3y, hl90, Huber+L2 | 8016 | 29.87 | 24.5% | 18.04 |
| 2026 | 5y, hl90, Huber+L2 | 8016 | 29.99 | 24.6% | 18.13 |
| 2026 | all, hl90, Huber+L2 | 8016 | 30.11 | 24.7% | 18.24 |
| 2026 | all, hl365, Huber+L2 | 8016 | 28.65 | 23.5% | 17.26 |
| 2026 | all, no decay, Huber+L2 | 8016 | 29.10 | 23.9% | 17.62 |
| 2026 | all, hl90, L2 | 8016 | 30.40 | 25.0% | 18.35 |
| 2026 | all, hl365, L2 | 8016 | 28.94 | 23.8% | 17.53 |
| 2026 | all, hl365, L2, big | 8016 | 28.49 | 23.4% | 16.91 |
| 2026 | all, hl365, Huber+L2, big | 8016 | 28.11 | 23.1% | 16.66 |
| Aug–Dec 2026 | 2y, hl90, Huber+L2 (production) | 2929 | 31.84 | 18.5% | 22.19 |
| Aug–Dec 2026 | 3y, hl90, Huber+L2 | 2929 | 31.68 | 18.4% | 22.09 |
| Aug–Dec 2026 | 5y, hl90, Huber+L2 | 2929 | 31.92 | 18.5% | 22.19 |
| Aug–Dec 2026 | all, hl90, Huber+L2 | 2929 | 32.10 | 18.6% | 22.43 |
| Aug–Dec 2026 | all, hl365, Huber+L2 | 2929 | 30.01 | 17.4% | 20.86 |
| Aug–Dec 2026 | all, no decay, Huber+L2 | 2929 | 30.53 | 17.7% | 21.15 |
| Aug–Dec 2026 | all, hl90, L2 | 2929 | 32.13 | 18.7% | 22.49 |
| Aug–Dec 2026 | all, hl365, L2 | 2929 | 30.62 | 17.8% | 21.41 |
| Aug–Dec 2026 | all, hl365, L2, big | 2929 | 29.67 | 17.2% | 20.58 |
| Aug–Dec 2026 | all, hl365, Huber+L2, big | 2929 | 29.28 | 17.0% | 20.19 |

## Conclusion

- More data alone does **not** help while recent hours dominate: with a 90-day half-life, 3 years, 5 years or all data are all slightly worse than 2 years.
- What helps is all data **plus** a slower decay (half-life 365 days) **plus** a larger model (800 trees, learning rate 0.03, 31 leaves): reference RMSE over 5 years 24.64 → **24.06** (24.0 % → **23.4 %** of median), Aug–Dec 2026 14.4 % → **13.6 %**; better or equal in every year. Early (10:30) forecast: 27.2 % → 26.9 % over 2024–2026, Aug–Dec 2026 18.5 % → 17.0 %; 2024 alone is worse (32.0 % → 33.4 %).
- A pure squared-error (L2) loss is about as good as the Huber+L2 average; the average stays.
- The daily job now trains like this: the frozen archive `data/archive/*.csv.gz` (2019 – Nov 2025) plus the live files.

Source: GitHub Actions run 46886015320 (`tools/window_research.py`, `.github/workflows/window-research.yml`).
