# 🚲 Multi-City Bike-Share Hourly Demand Forecasting

An **end-to-end machine learning pipeline** that automates multi-source data ingestion from dynamic cloud archives, performs **leakage-free, gap-safe time-series feature engineering**, and benchmarks **linear, bagging, and gradient-boosted ensemble models** to forecast hourly bike-share demand across three major U.S. metropolitan networks (**Washington, D.C.**, **Chicago**, and **Boston**).

---

## 🚀 Key Highlights

* **Automated Headless ETL Pipeline:** Uses **Playwright** (headless Chromium) to render JavaScript-populated AWS S3 bucket indices, dynamically discover the latest monthly `.zip` archives, extract CSVs in memory, and harmonize heterogeneous schemas (`started_at` vs. `starttime`).
* **Gap-Safe & Leakage-Free Feature Engineering:** Reindexes each city onto a continuous hourly grid before computing strictly causal **autoregressive lag features**, **rolling window statistics**, and **cyclical trigonometric encodings**—preventing data leakage and lag corruption across missing monthly archives.
* **Chronological Validation:** Evaluates all models using a strict **80/20 temporal train/test split** (preventing look-ahead bias) with non-negativity post-processing (`np.clip`).
* **Strong Cross-City Generalization:** A single unified **XGBoost** model cuts Mean Absolute Error (MAE) nearly in half compared to the L2-regularized linear baseline, achieving $R^2 > 0.94$ simultaneously across all three cities.
* **Production-Ready Serialization:** Automatically selects the top-performing regressor by MAE and serializes the artifact via `joblib` for downstream inference.

---

## 🏗️ Pipeline Architecture

```text
[AWS S3 JS Indices] ──▶ Playwright Scraper & In-Memory Zip Extraction (scrape_multicity.py)
                                      │
                                      ▼
                       [multicity_hourly_demand.csv] (7,438 raw hourly rows)
                                      │
                                      ▼
               Data Cleaning & Anomaly Filtering (Daily rides >= 50)
                                      │
                                      ▼
        Gap-Safe Feature Engineering (Cyclical + Causal Lags + One-Hot Encoding)
                                      │
                                      ▼
              Chronological 80/20 Split (4,835 Train / 1,209 Test)
                                      │
                                      ▼
       Model Benchmarking (Ridge vs. RandomForest vs. HistGBM vs. XGBoost)
                                      │
                                      ▼
     Model Serialization (best_multicity_bikeshare_model.joblib) & Evaluation Plots
```

---

## 📊 Dataset Overview

Data is dynamically ingested from the three most recent monthly trip archives for each city:

| City | Network | Clean Hourly Rows | Mean Rides/Hr | Median Rides/Hr | Peak Rides/Hr |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Washington, D.C.** | Capital Bikeshare | 2,064 | 913.5 | 858.5 | 3,188 |
| **Chicago** | Divvy | 2,064 | 1,087.8 | 972.0 | 3,876 |
| **Boston** | Bluebikes | 1,916 | 760.1 | 738.0 | 2,691 |

> **Data Hygiene:** 722 invalid/missing-archive rows (e.g., missing Boston September 2026 archive and partial boundary days with $< 50$ total daily rides) were filtered out prior to feature generation.

---

## 🛠️ Feature Engineering

To capture intraday periodicity, weekly seasonality, and short-term momentum without introducing target leakage, the following features are engineered per city:

* **Calendar Features:** `hour`, `day_of_week`, `is_weekend`
* **Cyclical Encoding:** `hour_sin` and `hour_cos` ($\sin\left(\frac{2\pi \cdot \text{hour}}{24}\right)$, $\cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$) to preserve circular continuity between 23:00 and 00:00.
* **Strictly Causal Autoregressive Lags:**
  * `lag_1h`: Immediate short-term momentum ($t - 1$)
  * `lag_24h`: Daily seasonality ($t - 24$)
  * `lag_168h`: Weekly seasonality ($t - 168$)
* **Rolling Statistics:** `rolling_mean_24h` computed over `shift(1)` to guarantee zero target leakage.
* **Spatial Encoding:** One-hot encoded city indicators (`city_boston`, `city_chicago`, `city_washington_dc`).

---

## 📈 Model Benchmarking & Results

All models were trained on **4,835** historical observations and evaluated on **1,209** future observations (cutoff: `2026-10-15 04:24:00`).

### Overall Multi-City Comparison

| Model | Algorithm Family | MAE (rides/hr) $\downarrow$ | RMSE (rides/hr) $\downarrow$ | $R^2$ Score $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | Gradient Boosted Decision Trees | **73.91** | **130.31** | **0.9625** |
| **HistGradientBoosting** | Histogram-Based GBDT | 76.71 | 132.37 | 0.9613 |
| **Random Forest** | Bagging Ensemble | 82.51 | 146.75 | 0.9524 |
| **Ridge Regression** | L2-Regularized Linear Baseline | 143.89 | 218.70 | 0.8943 |

### Per-City Breakdown (Winning Model: XGBoost)

| City | MAE (rides/hr) | RMSE (rides/hr) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Washington, D.C.** | 65.51 | 106.34 | 0.9770 |
| **Boston** | 65.89 | 105.67 | 0.9648 |
| **Chicago** | 90.33 | 168.73 | 0.9454 |

### Key Analytical Takeaways
1. **Clear Complexity-Performance Hierarchy:** Error decreases monotonically from the linear baseline (Ridge) to bagging (Random Forest) to gradient-boosted trees (HistGradientBoosting and XGBoost), with **XGBoost reducing MAE by ~48.6%** over Ridge.
2. **Robustness to Missing Data:** Boston maintained an $R^2$ of `0.9648` despite a missing monthly archive because gap-safe hourly reindexing prevented lag features from bridging across missing dates.
3. **Demand Volatility:** Chicago exhibits a slightly higher MAE (`90.33`) and RMSE (`168.73`), reflecting its higher peak volume (up to 3,876 rides/hr) and sharper weekend/weather-driven demand swings.

---

## 💻 Tech Stack

* **Language:** Python 3.11+
* **Web Scraping & Ingestion:** `playwright`, `requests`, `zipfile`
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn`, `xgboost`, `joblib`
* **Visualization:** `matplotlib`

---

## ⚙️ Quickstart & Usage

### 1. Install Dependencies
```bash
pip install playwright requests pandas numpy scikit-learn xgboost joblib matplotlib
python -m playwright install chromium
```

### 2. Run the ETL Scraper
```bash
python scrape_multicity.py
```
This scrapes the latest 3 monthly archives per city and outputs `multicity_hourly_demand.csv`.

### 3. Train, Evaluate & Visualize
Open and run the Jupyter Notebook sequentially to execute:
1. Data cleaning and gap-safe feature engineering.
2. Chronological train/test splitting and multi-model benchmarking.
3. Serialization of the winning model to `best_multicity_bikeshare_model.joblib`.
4. Generation of evaluation visuals (Model Comparison, 7-Day Actual vs. Predicted Forecast Horizons, and Feature Importance).

---

## 🔮 Future Improvements

* **Exogenous Features:** Integrate historical/forecast weather APIs (temperature, precipitation, wind speed) and public holiday calendars to reduce peak-hour residuals (especially in Chicago).
* **Hyperparameter Optimization:** Apply Bayesian optimization (e.g., **Optuna**) with **TimeSeriesSplit** cross-validation.
* **Deployment:** Wrap `best_multicity_bikeshare_model.joblib` in a **FastAPI** microservice with **Docker** for real-time hourly demand inference.