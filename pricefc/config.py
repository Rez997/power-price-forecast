"""Paths and constants shared by the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HISTORY_FILE = DATA_DIR / "history.csv"
FORECAST_DIR = ROOT / "forecasts"
SCORES_FILE = FORECAST_DIR / "scores.csv"
WEATHER_FILE = DATA_DIR / "weather.csv"
# Self-tuned model settings (model/active.json) and the log of tuning rounds
MODEL_DIR = ROOT / "model"
# Pre-auction forecasts (wind/solar from Open-Meteo weather), made before 12:00 on D-1
EARLY_DIR = FORECAST_DIR / "early"
AUCTION_CLOSE_HOUR = 12  # Europe/Berlin

TZ = "Europe/Berlin"

# SMARD chart_data filter ids (see https://github.com/bundesAPI/smard-api).
# column name -> (filter id, region, how to aggregate quarter hours into an hour)
SMARD_SERIES = {
    "price": (4169, "DE-LU", "mean"),     # day-ahead price DE/LU [EUR/MWh]
    "wind_on": (123, "DE", "sum"),        # day-ahead forecast wind onshore [MWh]
    "wind_off": (3791, "DE", "sum"),      # day-ahead forecast wind offshore [MWh]
    "solar": (125, "DE", "sum"),          # day-ahead forecast photovoltaics [MWh]
    "load": (411, "DE", "sum"),           # day-ahead forecast grid load [MWh]
}
COLUMNS = list(SMARD_SERIES)

# Model settings
# Recency weighting: an hour 365 days old counts half as much. With the long history in
# data/archive (2019 on) this beat 90 days over a 5-year walk-forward (docs/window_research.md).
HALF_LIFE_DAYS = 365
RISK_HALF_LIFE_DAYS = 90   # negative-price classifier: kept as tested
TRAIN_WINDOW_DAYS = None   # None = use all history (weighted); or an int for a rolling window
LGBM_PARAMS = dict(
    # Huber loss: squared error for normal hours, linear for extreme spikes, so a few
    # outliers do not drag the fit (lower RMSE and MAE in walk-forward tests).
    objective="huber",
    alpha=50,
    # More, slower-learning, larger trees: what 7 years of data can support.
    n_estimators=800,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    verbose=-1,
)
# v5: every retrain fits one model per loss and averages them (see model.Ensemble).
# "regression" = squared error, the loss RMSE measures.
ENSEMBLE_OBJECTIVES = ["huber", "regression"]
