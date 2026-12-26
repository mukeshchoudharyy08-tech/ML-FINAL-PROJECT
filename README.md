# Groundwater Level Predictor & Village Advisory Dashboard

A supervised Machine Learning (Linear Regression) project and interactive **Streamlit** dashboard that predicts village groundwater table depth (`water_table_depth_m` below ground level) from rainfall, borewell usage, pumping hours, and month — and translates predictions into actionable **SAFE / WATCH / CRITICAL** advisories for Gram Panchayats.

> **How to read depth:** Depth is measured downward from ground level in metres. **Lower depth = water closer to the surface (safer)**; **higher depth = deeper water table (greater depletion risk)**.

> **Full Report:** See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete academic project report (abstract, dataset analysis, architecture, model equations, evaluation tables, testing, and future scope).

---

## Key Features

- **Live Predictor & Risk Advisory (`app.py`)**:
  - One-click test scenarios (*Normal Pre-Summer*, *Monsoon Recovery*, *Dry Summer Crisis*, *Dataset Average*).
  - Interactive sliders for Month, Monthly Rainfall (`mm`), Daily Pumping Hours, and Working Borewells.
  - Plotly depth gauge with **SAFE** (`<= 8.0 m`), **WATCH** (`8.0–11.0 m`), and **CRITICAL** (`> 11.0 m`) zones plus tailored Gram Panchayat recommendations.
  - Feature contribution waterfall chart and interactive What-If sensitivity explorer.
- **Village & Historical Insights**:
  - Filterable across 10 villages and years `2023–2026` (`400` synthetic monthly observations).
  - Village average depth comparison, seasonal monthly curve, rainfall vs. depth scatter with trendline, status distribution donut, borewell load plot, and CSV export.
- **Model Performance & Explainability**:
  - Plain-English regression formula breakdown, feature coefficients, Actual vs. Predicted scatter plot, and residual error distribution.
- **Batch CSV Forecast**:
  - Downloadable sample CSV template, file upload with input validation, color-coded predictions table, and downloadable results CSV.

---

## Model Summary (`data/train.ipynb` & `data/groundwater_model.pkl`)

- **Algorithm:** `LinearRegression` (`scikit-learn`)
- **Input Features:** `rainfall_mm`, `pumping_hours_per_day`, `working_borewells`, `month`
- **Target:** `water_table_depth_m`
- **Train / Test Split:** `320` training rows / `80` testing rows (`test_size=0.20`, `random_state=42`)
- **Evaluation (Test Set):**
  - **R² Score:** `0.8369`
  - **MAE:** `0.6240 m`
  - **RMSE:** `0.7490 m`
  - **5-Fold Cross-Validation Avg R²:** `0.7903`

---

## Project Structure

```text
ML Final Project/
├── app.py                              # Main Streamlit + Plotly dashboard
├── groundwater_utils.py                # Model loading, prediction, batch validation & metrics
├── test_dashboard.py                   # Automated unit & Streamlit AppTest suite
├── requirements.txt                    # Python dependencies
├── data/
│   ├── train.ipynb                     # Model training, evaluation & visualization notebook
│   ├── groundwater_model.pkl           # Saved model bundle (model, features, thresholds)
│   └── groundwater_level_synthetic_dataset.csv
└── Deliverables/
    ├── app.py                          # Alternate Case Study 70 Streamlit app
    ├── groundwater_predictor.ipynb     # Alternate training notebook (cyclical month encoding)
    ├── groundwater_model.joblib        # Saved joblib model artifact
    ├── groundwater_village_data.csv    # Alternate village dataset (2020–2023)
    └── panchayat_action_report.md      # Gram Panchayat threshold & action plan report
```

---

## Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Streamlit dashboard

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

*(To run the alternate deliverables app instead, use `streamlit run Deliverables/app.py`.)*

### 3. Run automated tests

```bash
python -m unittest test_dashboard.py -v
```
