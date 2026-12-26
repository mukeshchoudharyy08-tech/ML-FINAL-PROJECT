"""Utility functions for the Groundwater Level Predictor Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

MONTH_NAMES: dict[int, str] = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

STATUS_ORDER: list[str] = ["SAFE", "WATCH", "CRITICAL"]

STATUS_COLORS: dict[str, str] = {
    "SAFE": "#16a34a",
    "WATCH": "#d97706",
    "CRITICAL": "#dc2626",
}

STATUS_BG_COLORS: dict[str, str] = {
    "SAFE": "rgba(22, 163, 74, 0.14)",
    "WATCH": "rgba(217, 119, 6, 0.14)",
    "CRITICAL": "rgba(220, 38, 38, 0.14)",
}

STATUS_LABELS: dict[str, str] = {
    "SAFE": "SAFE — Healthy Water Table",
    "WATCH": "WATCH — Moderate Stress",
    "CRITICAL": "CRITICAL — Urgent Action Needed",
}

SUGGESTIONS: dict[str, list[str]] = {
    "SAFE": [
        "Continue regular groundwater monitoring.",
        "Promote rainwater harvesting.",
        "Avoid unnecessary groundwater extraction.",
    ],
    "WATCH": [
        "Monitor groundwater levels more frequently.",
        "Encourage water conservation.",
        "Inspect borewells for excessive pumping.",
        "Promote recharge pits and rainwater harvesting.",
    ],
    "CRITICAL": [
        "Immediately review groundwater extraction.",
        "Restrict unnecessary borewell pumping.",
        "Arrange alternative water supply if required.",
        "Start groundwater recharge activities.",
        "Inform the Gram Panchayat and concerned authorities.",
    ],
}

PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "Normal Pre-Summer (May)": {
        "rainfall_mm": 50.0,
        "pumping_hours_per_day": 6.0,
        "working_borewells": 15,
        "month": 5,
    },
    "Monsoon Recovery (August)": {
        "rainfall_mm": 270.0,
        "pumping_hours_per_day": 4.0,
        "working_borewells": 12,
        "month": 8,
    },
    "Dry Summer Crisis (April)": {
        "rainfall_mm": 8.0,
        "pumping_hours_per_day": 9.0,
        "working_borewells": 22,
        "month": 4,
    },
    "Dataset Average": {
        "rainfall_mm": 69.5,
        "pumping_hours_per_day": 5.9,
        "working_borewells": 16,
        "month": 6,
    },
}

DEFAULT_FEATURES: list[str] = [
    "rainfall_mm",
    "pumping_hours_per_day",
    "working_borewells",
    "month",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "rainfall_mm": "Rainfall (mm)",
    "pumping_hours_per_day": "Pumping Hours / Day",
    "working_borewells": "Working Borewells",
    "month": "Month (1-12)",
}


def load_model_bundle(model_path: str | Path) -> dict[str, Any]:
    """Load the saved joblib model bundle and normalize its structure."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    loaded = joblib.load(path)
    if isinstance(loaded, dict) and "model" in loaded:
        bundle = {
            "model": loaded["model"],
            "features": list(loaded.get("features", DEFAULT_FEATURES)),
            "safe_limit": float(loaded.get("safe_limit", 8.0)),
            "watch_limit": float(loaded.get("watch_limit", 11.0)),
        }
    else:
        features = list(getattr(loaded, "feature_names_in_", DEFAULT_FEATURES))
        bundle = {
            "model": loaded,
            "features": features,
            "safe_limit": 8.0,
            "watch_limit": 11.0,
        }

    if bundle["safe_limit"] >= bundle["watch_limit"]:
        raise ValueError("Invalid thresholds: safe_limit must be less than watch_limit.")
    return bundle


def classify_depth(depth_m: float, safe_limit: float = 8.0, watch_limit: float = 11.0) -> str:
    """Classify groundwater table depth (metres below ground) into SAFE, WATCH, or CRITICAL."""
    if depth_m <= safe_limit:
        return "SAFE"
    if depth_m <= watch_limit:
        return "WATCH"
    return "CRITICAL"


def load_dataset(
    csv_path: str | Path,
    safe_limit: float = 8.0,
    watch_limit: float = 11.0,
) -> pd.DataFrame:
    """Load historical groundwater records and attach month names and status labels."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    required = set(DEFAULT_FEATURES + ["water_table_depth_m"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {', '.join(missing)}")

    enriched = df.copy()
    enriched["month_name"] = enriched["month"].map(MONTH_NAMES).fillna("Unknown")
    enriched["status"] = enriched["water_table_depth_m"].apply(
        lambda d: classify_depth(float(d), safe_limit, watch_limit)
    )
    return enriched


def build_feature_frame(
    features: list[str],
    rainfall_mm: float,
    pumping_hours_per_day: float,
    working_borewells: int | float,
    month: int,
) -> pd.DataFrame:
    """Construct a single-row DataFrame ordered to match model training features."""
    values = {
        "rainfall_mm": float(rainfall_mm),
        "pumping_hours_per_day": float(pumping_hours_per_day),
        "working_borewells": float(working_borewells),
        "month": int(month),
    }
    return pd.DataFrame([[values[col] for col in features]], columns=features)


def predict_depth(
    model_bundle: dict[str, Any],
    rainfall_mm: float,
    pumping_hours_per_day: float,
    working_borewells: int | float,
    month: int,
) -> float:
    """Predict non-negative water table depth in metres."""
    features = model_bundle["features"]
    input_df = build_feature_frame(
        features,
        rainfall_mm=rainfall_mm,
        pumping_hours_per_day=pumping_hours_per_day,
        working_borewells=working_borewells,
        month=month,
    )
    raw_pred = float(model_bundle["model"].predict(input_df)[0])
    return max(0.0, raw_pred)


def compute_feature_contributions(
    model_bundle: dict[str, Any],
    rainfall_mm: float,
    pumping_hours_per_day: float,
    working_borewells: int | float,
    month: int,
) -> tuple[float, pd.DataFrame]:
    """Return model intercept and per-feature additive contributions to predicted depth."""
    model = model_bundle["model"]
    features = model_bundle["features"]
    values_map = {
        "rainfall_mm": float(rainfall_mm),
        "pumping_hours_per_day": float(pumping_hours_per_day),
        "working_borewells": float(working_borewells),
        "month": float(month),
    }
    intercept = float(getattr(model, "intercept_", 0.0))
    coefs = getattr(model, "coef_", np.zeros(len(features)))

    rows = []
    for feat, coef in zip(features, coefs):
        val = values_map[feat]
        contrib = float(coef) * val
        rows.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "input_value": val,
                "coefficient": float(coef),
                "contribution_m": contrib,
            }
        )
    return intercept, pd.DataFrame(rows)


def predict_batch(model_bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded DataFrame and return a copy with predicted depth and status."""
    features = model_bundle["features"]
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required column(s): {', '.join(missing)}")

    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    work = df.copy()
    for col in features:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    invalid_mask = work[features].isna().any(axis=1)
    if invalid_mask.any():
        bad_rows = (work.index[invalid_mask] + 1).tolist()[:5]
        raise ValueError(
            f"Found missing or non-numeric feature values in row(s): {bad_rows}. "
            "Please ensure all feature columns contain valid numbers."
        )

    out_of_range_months = ~work["month"].between(1, 12)
    if out_of_range_months.any():
        raise ValueError("Column 'month' must contain values between 1 and 12.")

    raw_preds = model_bundle["model"].predict(work[features])
    clipped_preds = np.clip(raw_preds, 0.0, None)

    result = df.copy()
    result["predicted_depth_m"] = np.round(clipped_preds, 2)
    result["predicted_status"] = [
        classify_depth(float(d), model_bundle["safe_limit"], model_bundle["watch_limit"])
        for d in clipped_preds
    ]
    return result


def compute_model_metrics(model_bundle: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Compute evaluation metrics and test-set predictions matching train.ipynb (80/20 split, seed 42)."""
    features = model_bundle["features"]
    model = model_bundle["model"]
    X = df[features]
    y = df["water_table_depth_m"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    train_pred = np.clip(model.predict(X_train), 0.0, None)
    test_pred = np.clip(model.predict(X_test), 0.0, None)

    def _scores(actual: pd.Series, pred: np.ndarray) -> dict[str, float]:
        mse = float(mean_squared_error(actual, pred))
        return {
            "R2 Score": float(r2_score(actual, pred)),
            "MAE (m)": float(mean_absolute_error(actual, pred)),
            "RMSE (m)": float(np.sqrt(mse)),
            "MAPE (%)": float(mean_absolute_percentage_error(actual, pred) * 100.0),
        }

    test_results = pd.DataFrame(
        {
            "actual_depth_m": y_test.values,
            "predicted_depth_m": test_pred,
            "residual_m": y_test.values - test_pred,
        }
    )
    if "village" in df.columns:
        test_results["village"] = df.loc[y_test.index, "village"].values

    return {
        "train_count": len(X_train),
        "test_count": len(X_test),
        "train_scores": _scores(y_train, train_pred),
        "test_scores": _scores(y_test, test_pred),
        "test_results": test_results,
    }
