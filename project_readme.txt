Solar Power Generation Forecasting Under Rapid Weather Changes
==============================================================

Machine Learning course project - Faculty of Computers and Information, Mansoura University.
Team: Mohamed Magdy, Youssef Mohamed

Overview
--------
Predicting residential rooftop solar power is straightforward on clear days, but passing clouds can drop generation sharply within a single hour. Most studies feed raw weather values into models and report one overall error metric, which hides how models behave during sudden weather shifts.

In this project, we benchmark five models on real hourly household PV and weather data to test:
1. How tree-based ensembles compare against Naive Persistence and Ridge Regression under strict time-series validation.
2. Whether short-term weather volatility features actually reduce forecasting error (via an ablation study).
3. How much model accuracy drops during rapid cloud transitions compared to stable weather.

Dataset & Preprocessing
-----------------------
We used the public Solar Energy Generation and Weather Data dataset from Kaggle (Aaron Canillas):
- fact_solar_hourly.csv (5,223 rows)
- fact_weather_hourly.csv (5,232 rows)

Main preprocessing steps:
- Converted timestamps to UTC and performed an inner merge on hour_ts (5,223 aligned rows, 0 duplicates).
- Excluded grid and battery columns (grid_feed_in_kwh, grid_purchase_kwh, charge_kwh, discharge_kwh) because they have 31%-80% missing values during normal nighttime/idle hours; dropping them globally would have removed 97.17% of the dataset.
- Kept high-generation noon peaks flagged by IQR since they represent valid clear-sky output (max 7.317 kWh).
- Created 1-hour-ahead target (generation_kwh shifted by -1) and dropped 4 edge rows with NaNs after lagging, leaving 5,219 clean hourly rows.

Features & Validation
---------------------
- Base Feature Set (18 features): generation_kwh + lags 1-3, cyclical time encodings (sin/cos for hour, month, day of year), and 8 raw weather variables.
- Volatility Features (4 features): 1-hour diff and 3-hour rolling standard deviation for temperature_2m and cloud_cover (22 features total).
- Validation: 5-fold expanding-window TimeSeriesSplit (random_state=42). Scaling, peak normalization, and the 75th-percentile threshold for splitting Stable vs. Rapid weather regimes are computed strictly inside each training fold to prevent data leakage. Predictions are clipped at 0.0 kWh.

Models & Results
----------------
5-fold CV results on the full 22-feature set:

Model              | MAE (kWh)        | RMSE (kWh)       | R2     | nRMSE (%)
-------------------|------------------|------------------|--------|----------
Naive Persistence  | 0.4971 +/- 0.0591| 0.8682 +/- 0.0817| 0.7817 | 12.98
Ridge Regression   | 0.4288 +/- 0.1051| 0.6619 +/- 0.0872| 0.8695 | 9.90
Random Forest      | 0.2895 +/- 0.0621| 0.5982 +/- 0.1112| 0.8881 | 8.89
XGBoost            | 0.3118 +/- 0.0375| 0.6312 +/- 0.0621| 0.8805 | 9.42
LightGBM           | 0.2992 +/- 0.0552| 0.5992 +/- 0.0954| 0.8896 | 8.92

Key takeaways:
- Overall: Random Forest achieved the lowest MAE and RMSE (41.8% MAE reduction vs. Naive Persistence). LightGBM was very close in RMSE with the highest R2, while XGBoost had the lowest variance across folds.
- Volatility Ablation: Volatility features consistently helped Ridge Regression (+1.46% overall RMSE, +1.92% rapid RMSE) and lowered XGBoost overall MAE (+2.75%), but gave little or slightly negative impact on tree ensembles during rapid cloud transitions due to noisy hourly cloud diffs.
- Stable vs. Rapid Regimes: All five models degraded during rapid cloud changes (MAE increased by 11.9% to 19.3%). Random Forest stayed the most robust (+4.2% RMSE increase vs. +7.3% for LightGBM and +10.5% for XGBoost).

Limitations
-----------
- Data covers ~7 months (5,219 hours) rather than a full 12-month cycle.
- Single residential rooftop setup (7.32 kWh peak), so error magnitudes do not directly scale to utility plants.
- 1-hour-ahead horizon using tabular weather only (no NWP forecasts or sky-camera data).

Environment
-----------
- Python 3.14.0
- pandas 3.0.3, numpy 2.5.1
- scikit-learn 1.9.0, xgboost 3.4.1, lightgbm 4.7.0
- matplotlib, seaborn