# Urban Air Pollution Forecasting (Zindi Challenge)

End-to-end spatiotemporal machine learning pipeline predicting daily ground-level **PM2.5 particulate concentration** across **179 unseen global cities** using Sentinel-5P satellite observations and NOAA Global Forecast System (GFS) weather data.

## Key Engineering Highlights
* **Spatial Generalization & Leak-Free Validation:** Because `Train.csv` (340 cities, 30,557 rows) and `Test.csv` (179 cities, 16,136 rows) cover completely disjoint locations over the same 3-month window (`2020-01-02` to `2020-04-04`), enforced **5-fold `GroupKFold` grouped strictly by `Place_ID`** to mirror unseen-city evaluation.
* **Domain & Spatiotemporal Feature Engineering (74 → 147 Features):**
  * **Meteorological Physics:** Engineered 10m wind speed magnitude, wind angle, hygroscopic haze interactions (`temp × relative_humidity`), and pollutant stagnation ratios (`CO / wind_speed`, `NO2 / wind_speed`).
  * **Atmospheric & Geographic Proxies:** Added near-surface-to-column ratios (`tropospheric_NO2 / total_NO2`), per-city climate baselines/anomalies, satellite geometry elevation/latitude proxies (`sensor_altitude`, `solar_zenith_angle`), and 5-nearest-neighbor regional pollution context.
  * **Temporal Dynamics:** Computed within-city 1-day lags/leads and 3-day/7-day centered rolling averages to capture multi-day smog accumulation and dispersion.
* **Multi-Family Gradient Boosting Ensemble:** Combined **LightGBM**, **XGBoost**, **HistGradientBoosting** (raw & `log1p`-transformed targets), and **ExtraTreesRegressor** across leak-free spatial folds—dropping a noisy `MLPRegressor` (40.23 OOF RMSE) to improve unseen test generalization.

## Validation & Leaderboard Progression (RMSE — Lower is Better)

| Iteration | Features & Modeling Strategy | 5-Fold `GroupKFold` OOF RMSE | Zindi Public LB RMSE |
| :--- | :--- | :---: | :---: |
| **01_Baseline** | 74 raw features (`HistGradientBoosting`) | `32.8406` | — |
| **02_Spatiotemporal** | 133 features (city stats, lags/leads, wind speed) | `29.5281` | — |
| **03_Ensemble_v2 (Best LB)** | **144 features (`LGBM` + `XGB` + `HGB` raw & log blend)** | **`28.6275`** | **`30.0730`** |
| **04_Hybrid_v2+v3 (Best CV)** | **147 features (`LGBM` + `XGB` + `HGB` + `ExtraTrees`)** | **`28.5039`** | **`30.0910`** |

## Data Source
* **Competition:** [Zindi Urban Air Pollution Challenge](https://zindi.world/competitions/zindiweekendz-learning-urban-air-pollution-challenge) (Sentinel-5P TROPOMI & NOAA GFS0P25).
