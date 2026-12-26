"""Streamlit web application for Case Study 70: Groundwater Level Predictor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "groundwater_model.joblib"

SAFE_UPPER_LIMIT_M: float = 12.0
WATCH_UPPER_LIMIT_M: float = 20.0
FEATURE_COLUMNS_MODEL = [
    "rainfall_mm",
    "pumping_hours_per_day",
    "working_borewells",
    "month_sin",
    "month_cos",
]

StatusLabel = Literal["Safe", "Watch", "Critical"]

MONTH_NAMES = {
    1: "January (Winter)",
    2: "February (Late Winter)",
    3: "March (Early Summer)",
    4: "April (Peak Summer)",
    5: "May (Peak Summer)",
    6: "June (Monsoon Onset)",
    7: "July (Monsoon)",
    8: "August (Monsoon)",
    9: "September (Late Monsoon)",
    10: "October (Post-Monsoon)",
    11: "November (Post-Monsoon)",
    12: "December (Winter)",
}

VIVA_PRESETS = {
    "safe": {"rainfall": 220.0, "pumping": 4.0, "borewells": 16, "month": 8},
    "watch": {"rainfall": 55.0, "pumping": 8.0, "borewells": 22, "month": 3},
    "critical": {"rainfall": 10.0, "pumping": 12.5, "borewells": 28, "month": 5},
}

PANCHAYAT_ACTIONS = {
    "Safe": [
        "Maintain monthly observation-well logging in the Panchayat groundwater register.",
        "Promote drip/sprinkler irrigation to keep summer pumping under 7–8 hours/day.",
        "Desilt check dams, percolation tanks, and farm ponds ahead of monsoon rains.",
    ],
    "Watch": [
        "Cap agricultural borewell pumping to 6–8 hours/day via water-user committee rosters.",
        "Enforce a temporary moratorium on new private irrigation borewells.",
        "Issue advisories encouraging low-water Zaid crops (millets, pulses) and mulching.",
        "Repair leaking standposts, valves, and school rainwater harvesting units.",
    ],
    "Critical": [
        "Pass an emergency Panchayat resolution reserving groundwater for drinking & livestock.",
        "Restrict shared community borewells to <= 3–4 hours/day for domestic supply only.",
        "Request emergency water tankers from the BDO/District Administration and deploy ward tanks.",
        "Prioritize MGNREGS contour trenching and recharge shafts around depleted borewells.",
    ],
}


@dataclass(frozen=True)
class WaterStatusResult:
    """Structured result for groundwater depth status classification."""

    status: StatusLabel
    depth_m: float
    threshold_range: str
    summary: str


def classify_water_status(depth_m: float) -> WaterStatusResult:
    """Classify groundwater depth (m bgl) into Safe, Watch, or Critical."""
    if depth_m is None or (isinstance(depth_m, float) and math.isnan(depth_m)):
        raise ValueError("Water table depth cannot be NaN or None.")
    if depth_m < 0:
        raise ValueError(f"Water table depth must be non-negative (got {depth_m} m).")

    if depth_m < SAFE_UPPER_LIMIT_M:
        return WaterStatusResult(
            status="Safe",
            depth_m=float(depth_m),
            threshold_range=f"< {SAFE_UPPER_LIMIT_M:.1f} m",
            summary="Healthy water table level with adequate seasonal recharge buffer.",
        )
    if depth_m < WATCH_UPPER_LIMIT_M:
        return WaterStatusResult(
            status="Watch",
            depth_m=float(depth_m),
            threshold_range=f"{SAFE_UPPER_LIMIT_M:.1f} m to < {WATCH_UPPER_LIMIT_M:.1f} m",
            summary="Moderate groundwater stress; pumping regulation and water conservation advised.",
        )
    return WaterStatusResult(
        status="Critical",
        depth_m=float(depth_m),
        threshold_range=f">= {WATCH_UPPER_LIMIT_M:.1f} m",
        summary="Severe depletion risk; immediate drought mitigation and pumping restrictions needed.",
    )


def build_single_input_frame(
    rainfall_mm: float,
    pumping_hours_per_day: float,
    working_borewells: int,
    month: int,
) -> pd.DataFrame:
    """Construct a single-row DataFrame with cyclical month features for model prediction."""
    angle = 2.0 * np.pi * (float(month) - 1.0) / 12.0
    return pd.DataFrame(
        [
            {
                "rainfall_mm": float(rainfall_mm),
                "pumping_hours_per_day": float(pumping_hours_per_day),
                "working_borewells": int(working_borewells),
                "month_sin": float(np.sin(angle)),
                "month_cos": float(np.cos(angle)),
            }
        ]
    )[FEATURE_COLUMNS_MODEL]


@st.cache_resource
def load_model():
    """Load the trained Scikit-Learn Pipeline from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run groundwater_predictor.ipynb first."
        )
    return joblib.load(MODEL_PATH)


def apply_preset(preset_key: str) -> None:
    """Update slider state from a quick demo scenario preset."""
    preset = VIVA_PRESETS[preset_key]
    st.session_state["rainfall_mm"] = preset["rainfall"]
    st.session_state["pumping_hours"] = preset["pumping"]
    st.session_state["working_borewells"] = preset["borewells"]
    st.session_state["month"] = preset["month"]


def build_seasonal_chart(proj_depths: np.ndarray, selected_month: int) -> alt.Chart:
    """Create a colour-accurate Altair chart for 12-month seasonal water table projection."""
    months = list(range(1, 13))
    y_max = float(max(25.0, np.ceil(float(np.max(proj_depths)) + 2.5)))

    line_df = pd.DataFrame(
        {
            "Month": months,
            "Predicted Depth (m bgl)": np.round(proj_depths, 2),
        }
    )
    thresholds_df = pd.DataFrame(
        [
            {"Label": f"Safe Limit ({SAFE_UPPER_LIMIT_M:.0f} m)", "y": SAFE_UPPER_LIMIT_M},
            {"Label": f"Critical Limit ({WATCH_UPPER_LIMIT_M:.0f} m)", "y": WATCH_UPPER_LIMIT_M},
        ]
    )

    depth_line = (
        alt.Chart(line_df)
        .mark_line(color="#38bdf8", strokeWidth=3, point=alt.OverlayMarkDef(color="#38bdf8", size=65))
        .encode(
            x=alt.X("Month:O", title="Month (1 = Jan, 12 = Dec)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "Predicted Depth (m bgl):Q",
                title="Water Table Depth (m bgl)",
                scale=alt.Scale(domain=[0, y_max]),
            ),
            tooltip=[
                alt.Tooltip("Month:O", title="Month"),
                alt.Tooltip("Predicted Depth (m bgl):Q", title="Predicted Depth (m)", format=".2f"),
            ],
        )
    )

    threshold_rules = (
        alt.Chart(thresholds_df)
        .mark_rule(strokeDash=[6, 4], strokeWidth=2)
        .encode(
            y="y:Q",
            color=alt.Color(
                "Label:N",
                scale=alt.Scale(
                    domain=[
                        f"Safe Limit ({SAFE_UPPER_LIMIT_M:.0f} m)",
                        f"Critical Limit ({WATCH_UPPER_LIMIT_M:.0f} m)",
                    ],
                    range=["#22c55e", "#ef4444"],
                ),
                legend=alt.Legend(title="Thresholds", orient="bottom"),
            ),
            tooltip=[alt.Tooltip("Label:N", title="Threshold")],
        )
    )

    selected_point = (
        alt.Chart(line_df[line_df["Month"] == selected_month])
        .mark_point(color="#facc15", size=140, filled=True)
        .encode(x="Month:O", y="Predicted Depth (m bgl):Q")
    )

    return (depth_line + threshold_rules + selected_point).properties(height=320)


def main() -> None:
    st.set_page_config(
        page_title="Groundwater Level Predictor | Case Study 70",
        page_icon="💧",
        layout="wide",
    )

    if "rainfall_mm" not in st.session_state:
        apply_preset("critical")

    st.title("💧 Groundwater Level Predictor for a Drought-Prone Village")
    st.caption(
        "ITM Skills University | Machine Learning Fundamentals (Case Study No. 70) | "
        "Early-Warning Decision Support for Gram Panchayats"
    )

    try:
        model = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    col_inputs, col_output = st.columns([1.05, 1.25], gap="large")

    with col_inputs:
        st.subheader("Village Hydrological Inputs")
        st.write("Adjust sliders or click a scenario preset to test Safe, Watch, and Critical alerts:")

        p1, p2, p3 = st.columns(3)
        p1.button("🌧️ Safe", on_click=apply_preset, args=("safe",), width="stretch")
        p2.button("⚠️ Watch", on_click=apply_preset, args=("watch",), width="stretch")
        p3.button("🚨 Critical", on_click=apply_preset, args=("critical",), width="stretch")

        rainfall_mm = st.slider(
            "Monthly Rainfall (mm)",
            min_value=0.0,
            max_value=350.0,
            step=5.0,
            key="rainfall_mm",
            help="Total monthly rainfall recorded in the village (mm).",
        )
        pumping_hours = st.slider(
            "Average Pumping Hours per Day",
            min_value=1.0,
            max_value=16.0,
            step=0.5,
            key="pumping_hours",
            help="Average daily extraction duration across village borewells.",
        )
        working_borewells = st.slider(
            "Number of Working Borewells",
            min_value=5,
            max_value=45,
            step=1,
            key="working_borewells",
            help="Total active community and agricultural borewells in the village.",
        )
        month = st.slider(
            "Month of Year (1 = Jan, 12 = Dec)",
            min_value=1,
            max_value=12,
            step=1,
            key="month",
            help="Calendar month (March–May represent peak summer stress).",
        )
        st.info(f"Selected Month: **{MONTH_NAMES[month]}**")

    input_df = build_single_input_frame(
        rainfall_mm=rainfall_mm,
        pumping_hours_per_day=pumping_hours,
        working_borewells=working_borewells,
        month=month,
    )
    raw_prediction = float(model.predict(input_df)[0])
    predicted_depth = max(0.0, raw_prediction)
    result = classify_water_status(predicted_depth)

    with col_output:
        st.subheader("Predicted Water Table Depth & Alert Status")

        short_band = {"Safe": "< 12 m", "Watch": "12–20 m", "Critical": ">= 20 m"}[result.status]
        m1, m2, m3 = st.columns([1.2, 1.0, 1.0])
        m1.metric("Depth (m bgl)", f"{predicted_depth:.2f} m")
        m2.metric("Alert Status", result.status)
        m3.metric("Limit Band", short_band)

        status_message = (
            f"**{result.status.upper()} STATUS** — Predicted water table depth is "
            f"**{predicted_depth:.2f} m** below ground level ({result.threshold_range}). "
            f"{result.summary}"
        )

        if result.status == "Safe":
            st.success(status_message, icon="✅")
        elif result.status == "Watch":
            st.warning(status_message, icon="⚠️")
        else:
            st.error(status_message, icon="🚨")

        if raw_prediction < 0:
            st.caption(
                f"Note: Linear model raw output ({raw_prediction:.2f} m) was clamped to 0.00 m "
                "because depth below ground level cannot be negative."
            )

        st.markdown("#### Recommended Gram Panchayat Actions")
        for action in PANCHAYAT_ACTIONS[result.status]:
            st.markdown(f"- {action}")

    st.divider()

    col_thresh, col_proj = st.columns([1.0, 1.2], gap="large")

    with col_thresh:
        st.subheader("Threshold Limits & Hydrogeological Justification")
        threshold_table = pd.DataFrame(
            [
                {
                    "Status": "Safe (Green)",
                    "Depth Range": f"< {SAFE_UPPER_LIMIT_M:.1f} m",
                    "Justification": "Adequate aquifer reserve; handpumps and shallow borewells operate safely.",
                },
                {
                    "Status": "Watch (Amber)",
                    "Depth Range": f"{SAFE_UPPER_LIMIT_M:.1f}–{WATCH_UPPER_LIMIT_M:.1f} m",
                    "Justification": "Seasonal drawdown stress; shallow wells risk failure without rationing.",
                },
                {
                    "Status": "Critical (Red)",
                    "Depth Range": f">= {WATCH_UPPER_LIMIT_M:.1f} m",
                    "Justification": "Severe semi-arid depletion; high risk of dry-ups and drinking-water crisis.",
                },
            ]
        )
        st.dataframe(threshold_table, width="stretch", hide_index=True)
        st.caption(
            "Model: `Pipeline(StandardScaler + LinearRegression with Cyclical Month)` | "
            "Test R²: **0.9890** | Test MAE: **0.55 m** | Dataset: 400 monthly village records"
        )

    with col_proj:
        st.subheader("12-Month Seasonal Sensitivity (Current Inputs Held Fixed)")
        months = list(range(1, 13))
        proj_df = pd.concat(
            [build_single_input_frame(rainfall_mm, pumping_hours, working_borewells, m) for m in months],
            ignore_index=True,
        )
        proj_depths = np.maximum(0.0, model.predict(proj_df))
        st.altair_chart(build_seasonal_chart(proj_depths, month), use_container_width=True)
        st.caption(
            "Blue line: predicted depth across months (yellow dot = selected month). "
            "Green dashed = Safe limit (12 m), Red dashed = Critical limit (20 m)."
        )


if __name__ == "__main__":
    main()
