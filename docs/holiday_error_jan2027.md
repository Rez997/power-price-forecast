# High error, 24 December 2026 – 2 January 2027

Early forecast (the one sent to Telegram), MAE in €/MWh:

| Period | Model | Yesterday's price |
|---|---|---|
| 9–23 Dec 2026 | 19.0 | 33.2 |
| 24 Dec 2026 – 2 Jan 2027 | 25.6 | 49.3 |

## Changed

- **Load fallback** (`pricefc/load_fallback.py`). SMARD had no load forecast for 2 January before
  the auction, so Boxing Day's load was used for a normal Saturday. Now the stand-in is the latest
  day of the same kind. Load error 2021–2026: 1,918 → 1,521 MW on all days, 7,934 → 2,178 MW on the
  140 days whose kind differs from the same weekday a week earlier. Rerunning
  2 January: MAE 42.9 → 10.3 with this alone, 23.0 together with the neighbour prices below.
- **Neighbour prices** (`pricefc/market.py`). Energy-Charts has failed since the evening of
  29 December. SMARD publishes the same 11 prices and now fills the gaps. Flows have no backup.
  This was not the main cause: refilling the prices helped 31 December, not 1 or 2 January.
- **Telegram** shows €/MWh next to every RMSE percentage, and a note when the day's median price is
  below 20 €/MWh. On 1 January an RMSE of 32 €/MWh was reported as 392 % of a median of 8 €/MWh.

## Tested, not changed: wind level correction

The weather-to-wind mapping has been too low in every month since November 2025 (about 1.4 GW on
average). Scaling day D's wind by the ratio of SMARD's forecast to ours over the previous 30 days
lowered the wind error (2026: 1,978 → 1,489 MW), and looked good for prices on 20 Dec – 1 Jan
(MAE 19.9 → 16.4 with a 10-day ratio). Over 1,049 days (Feb 2024 – Dec 2026, model retrained every
28 days, mapping every 14) it did nothing for the price forecast:

| | MAE before | MAE after | RMSE before | RMSE after |
|---|---|---|---|---|
| 2024 (from 15 Feb) | 12.64 | 12.41 | 24.99 | 24.75 |
| 2025 | 12.03 | 12.04 | 20.54 | 20.46 |
| 2026 | 15.68 | 15.78 | 28.91 | 28.99 |
| all | 13.48 | 13.45 | 25.04 | 24.98 |

It was better on 51 % of days: mostly better in winter months, worse in summer.
