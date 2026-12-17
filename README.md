# VeloCast 🚲
# Strictly for educational purposes
# Algorithms and programming Languages - UFAR
# Made by David Kirakosyan
# professor Varazdat Avetisyan
**End-to-End Multi-City Bike-Share Demand Forecasting Pipeline**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-GBDT-red.svg)](https://xgboost.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPO-purple.svg)](https://optuna.org/)
[![Playwright](https://img.shields.io/badge/Playwright-ETL-green.svg)](https://playwright.dev/)

**VeloCast** is an end-to-end data engineering and machine learning pipeline that ingests live, JS-rendered public bike-share archives across **Washington, D.C.**, **Chicago**, and **Boston**, engineers gap-safe temporal features, benchmarks multiple model families, and deploys a **50/50 heterogeneous GBDT ensemble** (`XGBoost` + Optuna-tuned `HistGradientBoosting`) achieving **$R^2 = 0.9627$** and **MAE = 72.98 rides/hour** (~7.9% relative error) on a strict chronological holdout set.

---

## Key Highlights

* **Automated Multi-City ETL:** Uses headless Chromium via **Playwright** to scrape dynamically rendered S3 archive indices for Capital Bikeshare (D.C.), Divvy (Chicago), and Bluebikes (Boston), streaming and aggregating multi-million-row ZIP archives in memory.
* **Leak-Free & Gap-Safe Feature Engineering:** Filters corrupted/incomplete archive days (`< 50` rides/day) and reindexes each city onto a continuous hourly grid before computing lags—preventing missing months (e.g., Boston Sept 2026) from corrupting autoregressive features.
* **Timestamp-Aligned Chronological CV:** Hyperparameter optimization via **Optuna (TPE)** uses 3 expanding `TimeSeriesSplit` folds aligned on unique timestamps so no hour is split across training and validation folds, keeping the final 20% holdout set completely untouched.
* **Heterogeneous Ensembling:** Combines depth-wise **XGBoost** with Optuna-tuned leaf-wise **HistGradientBoosting** in a scikit-learn `VotingRegressor`, outperforming every solo model across MAE, RMSE, and $R^2$.

---

## Pipeline Architecture

```text
JS-Rendered S3 Archives (D.C., Chicago, Boston)
        │
        ▼  [scrape_multicity.py — Playwright + In-Memory ZIP ETL]
multicity_hourly_demand.csv (7,438 raw hourly rows)
        │
        ▼  [Data Cleaning & Gap-Safe Hourly Reindexing]
Feature Engineering (12 Features: Cyclical Time + Strict Past Lags + City OHE)
        │
        ▼  [Chronological 80/20 Split — Cutoff: 2026-10-15]
Model Benchmarking (Ridge → RandomForest → HistGradientBoosting → XGBoost)
        │
        ▼  [Optuna Bayesian HPO + Timestamp-Aligned TimeSeriesSplit CV]
Final 50/50 VotingRegressor Ensemble (XGBoost + Tuned HistGradientBoosting)
        │
        ▼
best_multicity_bikeshare_model.joblib + Diagnostics (ensemble_improvement.png)
```

---

## Dataset Summary

After removing 722 invalid/missing-archive rows and dropping initial lag warm-up rows, the unified modeling dataset contains **6,044 clean hourly observations** (split chronologically into **4,835 train** / **1,209 test** rows):

| City | System | Clean Hours | Mean Rides/Hr | Median Rides/Hr | Peak Rides/Hr |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Washington, D.C.** | Capital Bikeshare | 2,064 | 913.5 | 858.5 | 3,188 |
| **Chicago** | Divvy | 2,064 | 1,087.8 | 972.0 | 3,876 |
| **Boston** | Bluebikes | 1,916 | 760.1 | 738.0 | 2,691 |

### Engineered Features (12 Total)
* **Calendar & Cyclical:** `hour`, `day_of_week`, `is_weekend`, `hour_sin`, `hour_cos`
* **Autoregressive & Rolling (Strictly Past):** `lag_1h`, `lag_24h`, `lag_168h` (1 week), `rolling_mean_24h`
* **Spatial Context:** One-hot encoded city indicators (`city_boston`, `city_chicago`, `city_washington_dc`)

---

## Model Benchmarking & Tuning Results

All models were evaluated on the untouched chronological holdout set (`X_test`, 1,209 rows) with non-negative prediction clipping (`np.clip(preds, 0, None)`):

| Model | MAE (rides/hr) | RMSE (rides/hr) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **50/50 Ensemble (XGBoost + Tuned HGB)** 🏆 | **72.98** | **129.86** | **0.9627** |
| XGBoost (Baseline) | 73.91 | 130.31 | 0.9625 |
| HistGradientBoosting (Optuna-Tuned) | 75.49 | 132.73 | 0.9611 |
| HistGradientBoosting (Baseline) | 76.71 | 132.37 | 0.9613 |
| RandomForest | 82.51 | 146.75 | 0.9524 |
| Ridge (Linear Baseline) | 143.89 | 218.70 | 0.8943 |

### Per-City Generalization (Final Ensemble)

| City | MAE | Relative Error (MAE / Mean) | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Washington, D.C.** | 65.59 | **7.2%** | 107.01 | 0.9767 |
| **Chicago** | 89.05 | **8.2%** | 168.55 | 0.9456 |
| **Boston** | 64.28 | **8.5%** | 103.57 | 0.9662 |

### Key Takeaways
* **Strong Baseline & Feature Ceiling:** Optuna tuning improved `HistGradientBoosting` (`76.71 → 75.49` MAE), while the baseline `XGBoost` (`max_depth=6`, `lr=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `n_estimators=400`) was already near the feature ceiling for this 12-feature setup.
* **Complementary Tree Architectures:** Averaging depth-wise XGBoost with leaf-wise HistGradientBoosting reduced variance without test-set leakage, beating every individual model on all three metrics.
* **Error Analysis:** Chicago's relative error (`8.2%`) is on par with Boston (`8.5%`), but its higher RMSE (`168.55`) reflects occasional unmodeled exogenous shocks (e.g., sudden storms or special events) on peak hours reaching `3,876` rides/hr.

![Baseline XGBoost vs. Final Ensemble Improvement](ensemble_improvement.png)

---

## Repository Structure

```text
velocast/
├── AI_ML_Project_David_Kirakosyan.ipynb   # End-to-end EDA, training, tuning & visualization notebook
├── scrape_multicity.py                    # Standalone Playwright + Requests multi-city ETL scraper
├── multicity_hourly_demand.csv            # Aggregated hourly bike-share demand dataset
├── best_multicity_bikeshare_model.joblib  # Serialized final 50/50 VotingRegressor ensemble
├── ensemble_improvement.png               # Holdout MAE & hourly error comparison plot
└── README.md                              # Project documentation
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install playwright requests pandas numpy scikit-learn xgboost optuna joblib matplotlib
python -m playwright install chromium
```

### 2. Run the Multi-City Scraper (Optional)
If you want to refresh the dataset with the latest monthly archives:
```bash
python scrape_multicity.py
```

### 3. Train, Tune & Evaluate
Open `AI_ML_Project_David_Kirakosyan.ipynb` in Jupyter Notebook or VS Code and run the cells sequentially to reproduce the feature engineering, baseline benchmarks, Optuna hyperparameter tuning, ensemble export, and diagnostic plots.

### 4. Load the Saved Ensemble for Inference
```python
import joblib
import numpy as np

model = joblib.load("best_multicity_bikeshare_model.joblib")
predictions = np.clip(model.predict(X_new), 0, None)
```

---

## Future Improvements

* **Exogenous Weather Data:** Integrate city-specific hourly temperature, precipitation, and wind speed (e.g., via Open-Meteo API) to reduce Chicago's peak-hour RMSE.
* **Short-Term Momentum Features:** Add `lag_2h`, `lag_3h`, `lag_1h - lag_2h` velocity, and `rolling_std_24h` volatility.
* **Model Serving:** Expose the serialized `VotingRegressor` via a lightweight FastAPI inference endpoint with automated daily retraining.
