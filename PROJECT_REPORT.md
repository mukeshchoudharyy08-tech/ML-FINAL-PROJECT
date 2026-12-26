# Project Report: Groundwater Level Predictor & Village Advisory Dashboard

**Project Title:** Groundwater Level Predictor & Gram Panchayat Early Warning Dashboard  
**Domain:** Supervised Machine Learning (Regression) & Environmental Decision Support  
**Tech Stack:** Python 3.14, scikit-learn, pandas, NumPy, joblib, Streamlit, Plotly, Matplotlib, Seaborn  
**Repository:** https://github.com/mukeshchoudharyy08-tech/ML-FINAL-PROJECT

---

## 1. Abstract

Groundwater depletion is a critical challenge in rural and semi-arid regions where agricultural irrigation and drinking water depend heavily on borewells. This project builds an end-to-end **Supervised Machine Learning** system that predicts the village water table depth (`water_table_depth_m` in metres below ground level) using four practical, measurable inputs: monthly rainfall (`rainfall_mm`), daily pumping duration (`pumping_hours_per_day`), number of active borewells (`working_borewells`), and calendar month (`month`).

A **Linear Regression** model trained on `400` monthly village records achieves a **Test R² Score of `0.8369`**, **Mean Absolute Error (MAE) of `0.6240 m`**, and **5-Fold Cross-Validation average R² of `0.7903`**. To make the predictions usable by non-technical Gram Panchayat officials, the trained model and risk thresholds (`SAFE <= 8.0 m`, `WATCH: 8.0–11.0 m`, `CRITICAL > 11.0 m`) are serialized in `data/groundwater_model.pkl` and deployed via an interactive 4-tab **Streamlit** and **Plotly** dashboard (`app.py`) featuring live single-village prediction, risk gauges, factor breakdowns, What-If sensitivity curves, historical village analytics, and batch CSV forecasting.

---

## 2. Problem Statement & Objectives

### 2.1 Problem Statement
Rural water committees and Gram Panchayats often react to groundwater shortages only after shallow handpumps or borewells run dry during peak summer months. Without an accessible forecasting tool, local authorities struggle to quantify how rainfall deficits, additional borewells, or extra daily pumping hours affect the water table.

### 2.2 Objectives
1. **Predict Water Table Depth:** Build a regression model to estimate groundwater depth (`metres below ground level`) from rainfall, pumping hours, active borewells, and month.
2. **Classify Risk Clearly:** Convert numerical depth predictions into intuitive **SAFE**, **WATCH**, and **CRITICAL** alert levels with concrete Gram Panchayat action steps.
3. **Explain Model Drivers:** Quantify the impact of each input feature so local planners understand which interventions (e.g., capping pumping hours vs. rainwater recharge) matter most.
4. **Deliver a User-Friendly Web Dashboard:** Deploy the `.pkl` model in a Streamlit web app with interactive charts, scenario presets, historical exploration, and batch CSV prediction.
5. **Verify Reliability:** Validate model boundaries, batch input handling, and UI rendering with automated unit and integration tests.

---

## 3. Understanding the Domain Metric

In hydrogeology, groundwater level is measured as **depth below ground level (m bgl)**:
- **Lower depth value (e.g., `6.5 m`)** → Water is **closer to the surface** → **Healthy / Safer**.
- **Higher depth value (e.g., `12.5 m`)** → Water has dropped **deeper underground** → **Depleted / Higher Risk**.

---

## 4. Dataset Description & Exploratory Findings

The primary dataset ([data/groundwater_level_synthetic_dataset.csv](data/groundwater_level_synthetic_dataset.csv)) contains **`400` rows** and **`7` columns** with **`0` missing values**, spanning **`10` villages** over **`2023–2026`**.

### 4.1 Schema & Ranges

| Column Name | Role | Type | Observed Range / Values |
| :--- | :--- | :--- | :--- |
| `village` | Identifier | String | 10 villages (`Rampur`, `Shivpur`, `Devgaon`, `Kalyanpur`, `Basantpur`, `Lakshmipur`, `Sundarpur`, `Madhopur`, `Nandgaon`, `Haripur`) |
| `year` | Time Index | Integer | `2023` – `2026` (mean `2024.20`) |
| `rainfall_mm` | Feature (`X`) | Float | `0.0` – `363.4` mm (mean `69.50` mm) |
| `pumping_hours_per_day` | Feature (`X`) | Float | `2.4` – `9.8` hrs/day (mean `5.91` hrs/day) |
| `working_borewells` | Feature (`X`) | Integer | `7` – `24` borewells (mean `15.54`) |
| `month` | Feature (`X`) | Integer | `1` – `12` (January – December) |
| `water_table_depth_m` | Target (`y`) | Float | `4.29` – `14.30` m (mean `9.96` m, std `1.95` m) |

*Note: `village` and `year` are intentionally excluded from model training features so the model generalizes across locations and future years based purely on physical water-stress conditions.*

### 4.2 Historical Risk Distribution (`400` Records)
- **SAFE (`<= 8.0 m`):** `65` records (`16.25%`)
- **WATCH (`8.0 – 11.0 m`):** `204` records (`51.00%`)
- **CRITICAL (`> 11.0 m`):** `131` records (`32.75%`)

### 4.3 Village & Seasonal Patterns
- **Healthiest Average Village:** `Lakshmipur` (`7.41 m` — SAFE), followed by `Devgaon` (`8.08 m`) and `Nandgaon` (`8.73 m`).
- **Most Stressed Average Villages:** `Kalyanpur` (`12.60 m` — CRITICAL), `Madhopur` (`11.84 m`), and `Shivpur` (`11.29 m`).
- **Seasonal Cycle:** Average depth peaks (worst water stress) in **May (`11.23 m`)** and **April (`11.04 m`)**, then recovers sharply during monsoon recharge in **July (`7.98 m`)** and **August (`7.84 m`)**.

---

## 5. System Architecture

```mermaid
flowchart LR
    A["CSV Dataset (400 rows)"] --> B["data/train.ipynb: Validation & 80/20 Split"]
    B --> C["LinearRegression Training (320 train / 80 test)"]
    C --> D["data/groundwater_model.pkl (Model + Features + Thresholds)"]
    D --> E["groundwater_utils.py (Load, Predict, Classify, Validate CSV)"]
    A --> E
    E --> F["app.py (4-Tab Streamlit + Plotly Dashboard)"]
    E --> G["test_dashboard.py (7 Automated Unit & AppTest Checks)"]
```

---

## 6. Methodology & Model Development

### 6.1 Data Splitting & Algorithm Selection
In [data/train.ipynb](data/train.ipynb):
1. Features `X = ['rainfall_mm', 'pumping_hours_per_day', 'working_borewells', 'month']` and target `y = 'water_table_depth_m'` are extracted.
2. Data is split using `train_test_split(X, y, test_size=0.20, random_state=42)`:
   - **Training set:** `320` records (`80%`)
   - **Testing set:** `80` records (`20%`)
3. **Algorithm:** `LinearRegression` (`scikit-learn`) was chosen because:
   - Groundwater drawdown responds linearly to extraction load (`working_borewells`, `pumping_hours_per_day`) and recharge (`rainfall_mm`).
   - Coefficients directly quantify real-world impact, making the model transparent and easy to explain to stakeholders.
   - Fast inference and lightweight serialization (`groundwater_model.pkl`).

### 6.2 Learned Regression Equation & Interpretation

$$\text{water\_table\_depth\_m} = 4.32103 - 0.00895(\text{rainfall\_mm}) + 0.16630(\text{pumping\_hours\_per\_day}) + 0.35401(\text{working\_borewells}) - 0.03534(\text{month})$$

| Parameter | Value | Physical Interpretation |
| :--- | :---: | :--- |
| **Intercept** | `4.32103` | Baseline depth before feature contributions |
| `rainfall_mm` | `-0.00895` | **Recharge driver:** Every `+100 mm` of rainfall brings the water table **`0.89 m` closer** to the surface |
| `pumping_hours_per_day` | `+0.16630` | **Extraction driver:** Each `+1 hour/day` of pumping drops the water table **`+0.17 m` deeper** |
| `working_borewells` | `+0.35401` | **Strongest depletion driver:** Each additional active borewell drops the water table **`+0.35 m` deeper** |
| `month` | `-0.03534` | **Seasonal drift:** Captures mild late-year recharge adjustment across the calendar cycle |

### 6.3 Physical Guard & Model Bundling
- **Non-negative guard:** Predictions apply `max(0.0, predicted_depth)` so extreme synthetic inputs cannot produce physically invalid negative depths.
- **Model Bundle (`data/groundwater_model.pkl`):** Saved using `joblib.dump()` as a dictionary containing `"model"`, `"features"`, `"safe_limit": 8.0`, and `"watch_limit": 11.0`, ensuring training configuration and deployment thresholds stay synchronized.

---

## 7. Model Evaluation Results

### 7.1 Training vs. Testing Metrics (`data/train.ipynb`, Cell 5)

| Metric | Training (`320` rows) | Testing (`80` rows) |
| :--- | :---: | :---: |
| **R² Score** | `0.8525` | `0.8369` |
| **MAE (metres)** | `0.6217` | `0.6240` |
| **MSE (metres²)** | `0.5751` | `0.5610` |
| **RMSE (metres)** | `0.7583` | `0.7490` |
| **Median Absolute Error** | `0.5740` | `0.4522` |
| **Explained Variance** | `0.8525` | `0.8370` |
| **MAPE (%)** | `6.5311` | `6.4832` |

### 7.2 5-Fold Cross-Validation
- **Fold R² Scores:** `0.7408`, `0.8934`, `0.7748`, `0.8026`, `0.7398`
- **Average CV R²:** `0.7903` (Standard Deviation: `0.0566`)

Because training R² (`0.8525`) and testing R² (`0.8369`) are closely aligned, the model generalizes well without overfitting.

---

## 8. Risk Classification & Gram Panchayat Advisory Matrix

| Status | Threshold Rule | Recommended Gram Panchayat Actions |
| :--- | :--- | :--- |
| **SAFE** | `depth <= 8.0 m` | Continue regular groundwater monitoring; promote rainwater harvesting; avoid unnecessary groundwater extraction. |
| **WATCH** | `8.0 m < depth <= 11.0 m` | Monitor groundwater levels more frequently; encourage water conservation; inspect borewells for excessive pumping; promote recharge pits and rainwater harvesting. |
| **CRITICAL** | `depth > 11.0 m` | Immediately review groundwater extraction; restrict unnecessary borewell pumping; arrange alternative water supply if required; start groundwater recharge activities; inform the Gram Panchayat and concerned authorities. |

Boundary validation in both `train.ipynb` and `test_dashboard.py` confirms exact behavior at `8.00 m -> SAFE`, `8.01 m -> WATCH`, `11.00 m -> WATCH`, and `11.01 m -> CRITICAL`.

---

## 9. Interactive Streamlit Dashboard (`app.py`)

The web application ([app.py](app.py)) uses [groundwater_utils.py](groundwater_utils.py) for modular ML logic and **Plotly** for interactive visualizations across four tabs:

1. **Live Predictor & Advisor:**
   - Preset scenario buttons (*Normal Pre-Summer*, *Monsoon Recovery*, *Dry Summer Crisis*, *Dataset Average*).
   - Sliders for all 4 inputs and optional comparison against any village's historical mean.
   - Color-coded Status Banner, Plotly Depth Gauge, Gram Panchayat Suggestions, Waterfall Feature Contribution Chart, and What-If Sensitivity Explorer curve.
2. **Village & Historical Graphs:**
   - Multi-select filters for Village, Year, and Risk Status.
   - Summary KPIs + 5 interactive charts (Village Average Bar Chart, Monthly Seasonal Curve, Rainfall vs. Depth Scatter with regression trendline, Status Donut, and Borewells/Pumping Scatter) + CSV download.
3. **Model Performance:**
   - Plain-English formula card, coefficient bar chart, Actual vs. Predicted scatter plot (`80` test records), residual error histogram, and Train vs. Test metrics table.
4. **Batch CSV Forecast:**
   - Downloadable sample CSV template, schema and numeric validation (friendly errors on missing columns, invalid months, or non-numeric entries), status summary chart, color-coded predictions table, and CSV export.

---

## 10. Automated Verification & Testing

All logic and UI flows are verified by [test_dashboard.py](test_dashboard.py) (`7/7` tests passing via `.venv/bin/python -m unittest test_dashboard.py -v`):
1. `test_model_bundle_and_sample_prediction` — Verifies bundle schema and reproduces Cell 4 prediction (`~10.00 m -> WATCH`).
2. `test_boundary_classifications` — Verifies `8.00`, `8.01`, `11.00`, `11.01` threshold boundaries.
3. `test_non_negative_prediction_clipping` — Ensures extreme rainfall predictions clip safely at `0.0 m`.
4. `test_feature_contributions_sum_to_prediction` — Confirms additive waterfall contributions match `predict_depth()`.
5. `test_dataset_and_model_metrics` — Verifies `400` rows, `320/80` split, `R² = 0.8369`, `MAE = 0.6240 m`.
6. `test_batch_prediction_valid_and_invalid_inputs` — Tests batch predictions and error handling for missing columns, out-of-range months, and non-numeric strings.
7. `test_streamlit_app_renders_and_interacts_without_errors` — Runs headless Streamlit `AppTest`, clicks preset buttons, tests empty filter edge cases, and asserts zero exceptions/errors.

---

## 11. Limitations & Future Scope

### Limitations
- Trained on a `400`-row synthetic dataset; real-world aquifers exhibit non-linear lag effects across consecutive dry seasons.
- Does not yet include hydrogeological soil/rock type, temperature/evapotranspiration, or crop pattern data.

### Future Scope
- Integrate real Central Ground Water Board (CGWB) / IoT piezometer sensor feeds.
- Evaluate non-linear ensemble models (Random Forest, Gradient Boosting) once larger multi-year field datasets are collected.
- Connect automated rainfall forecasts via weather APIs for proactive pre-summer alerts.

---

## 12. Conclusion

The **Groundwater Level Predictor & Village Advisory Dashboard** successfully demonstrates an end-to-end Supervised Machine Learning workflow — from data validation, regression modeling, and cross-validation to serialization (`groundwater_model.pkl`), interactive visualization (`Streamlit` + `Plotly`), and automated testing (`unittest` + `AppTest`). By pairing accurate predictions (`R² = 0.8369`, `MAE = 0.62 m`) with clear risk thresholds and plain-English explanations, the tool makes ML directly actionable for village-level water resource management.
