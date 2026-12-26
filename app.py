"""Streamlit Dashboard for Groundwater Table Depth Prediction & Village Advisory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from groundwater_utils import (
    FEATURE_DISPLAY_NAMES,
    MONTH_NAMES,
    PRESET_SCENARIOS,
    STATUS_BG_COLORS,
    STATUS_COLORS,
    STATUS_LABELS,
    STATUS_ORDER,
    SUGGESTIONS,
    compute_feature_contributions,
    compute_model_metrics,
    load_dataset,
    load_model_bundle,
    predict_batch,
    predict_depth,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "data" / "groundwater_model.pkl"
DATA_PATH = BASE_DIR / "data" / "groundwater_level_synthetic_dataset.csv"

st.set_page_config(
    page_title="Groundwater Level Predictor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .status-card {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .status-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .status-sub {
        font-size: 0.95rem;
        margin: 0;
        opacity: 0.92;
    }
    .formula-box {
        padding: 1rem 1.2rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.28);
        background: rgba(128, 128, 128, 0.06);
        font-size: 0.95rem;
        line-height: 1.6;
    }
    .hint-pill {
        padding: 0.65rem 0.9rem;
        border-radius: 8px;
        border: 1px solid rgba(59, 130, 246, 0.35);
        background: rgba(59, 130, 246, 0.08);
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_bundle() -> dict[str, Any]:
    return load_model_bundle(MODEL_PATH)


@st.cache_data
def get_dataset(safe_limit: float, watch_limit: float) -> pd.DataFrame:
    return load_dataset(DATA_PATH, safe_limit=safe_limit, watch_limit=watch_limit)


@st.cache_data
def get_metrics(_model_bundle: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    return compute_model_metrics(_model_bundle, df)


def _init_predictor_state() -> None:
    defaults = PRESET_SCENARIOS["Normal Pre-Summer (May)"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(scenario: dict[str, Any]) -> None:
    for key, val in scenario.items():
        st.session_state[key] = val


def _style_chart(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.16)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.16)")
    return fig


def build_gauge_figure(depth_m: float, safe_limit: float, watch_limit: float) -> go.Figure:
    max_axis = max(16.0, round(depth_m + 2.0, 0))
    status = "SAFE" if depth_m <= safe_limit else ("WATCH" if depth_m <= watch_limit else "CRITICAL")
    bar_color = STATUS_COLORS[status]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=depth_m,
            number={"suffix": " m", "valueformat": ".2f", "font": {"size": 40}},
            title={"text": "Water Table Depth Below Ground", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, max_axis], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "rgba(128,128,128,0.08)",
                "steps": [
                    {"range": [0, safe_limit], "color": "rgba(22, 163, 74, 0.22)"},
                    {"range": [safe_limit, watch_limit], "color": "rgba(217, 119, 6, 0.22)"},
                    {"range": [watch_limit, max_axis], "color": "rgba(220, 38, 38, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.8,
                    "value": depth_m,
                },
            },
        )
    )
    fig.update_layout(
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=10),
    )
    return fig


def build_contribution_figure(intercept: float, contrib_df: pd.DataFrame) -> go.Figure:
    total_raw = intercept + float(contrib_df["contribution_m"].sum())
    total_clipped = max(0.0, total_raw)
    labels = ["Baseline (Intercept)"] + contrib_df["label"].tolist() + ["Final Prediction"]
    values = [intercept] + contrib_df["contribution_m"].tolist() + [0.0]
    measures = ["absolute"] + ["relative"] * len(contrib_df) + ["total"]
    text_vals = (
        [f"{intercept:.2f} m"]
        + [f"{v:+.2f} m" for v in contrib_df["contribution_m"]]
        + [f"{total_clipped:.2f} m"]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text_vals,
            textposition="outside",
            connector={"line": {"color": "rgba(128,128,128,0.4)"}},
            increasing={"marker": {"color": "#dc2626"}},
            decreasing={"marker": {"color": "#16a34a"}},
            totals={"marker": {"color": "#2563eb"}},
        )
    )
    fig.update_layout(
        title="How Each Input Affects Predicted Depth (Red = Deeper/Worse, Green = Shallower/Better)",
        yaxis_title="Depth (metres)",
        showlegend=False,
    )
    return _style_chart(fig, height=380)


def build_sensitivity_figure(
    model_bundle: dict[str, Any],
    sweep_feature: str,
    base_inputs: dict[str, Any],
) -> go.Figure:
    safe_limit = model_bundle["safe_limit"]
    watch_limit = model_bundle["watch_limit"]

    ranges = {
        "rainfall_mm": np.linspace(0, 380, 40),
        "pumping_hours_per_day": np.linspace(1.0, 14.0, 40),
        "working_borewells": np.arange(5, 31, 1),
        "month": np.arange(1, 13, 1),
    }
    x_vals = ranges[sweep_feature]
    preds = []
    for x in x_vals:
        params = dict(base_inputs)
        params[sweep_feature] = float(x) if sweep_feature in {"rainfall_mm", "pumping_hours_per_day"} else int(x)
        preds.append(
            predict_depth(
                model_bundle,
                rainfall_mm=params["rainfall_mm"],
                pumping_hours_per_day=params["pumping_hours_per_day"],
                working_borewells=params["working_borewells"],
                month=params["month"],
            )
        )

    fig = go.Figure()
    fig.add_hrect(y0=0, y1=safe_limit, fillcolor="rgba(22,163,74,0.10)", line_width=0)
    fig.add_hrect(y0=safe_limit, y1=watch_limit, fillcolor="rgba(217,119,6,0.10)", line_width=0)
    fig.add_hrect(y0=watch_limit, y1=max(16.0, max(preds) + 1.0), fillcolor="rgba(220,38,38,0.10)", line_width=0)

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=preds,
            mode="lines+markers",
            name="Predicted Depth",
            line={"color": "#2563eb", "width": 3},
            marker={"size": 6},
        )
    )
    current_x = base_inputs[sweep_feature]
    current_y = predict_depth(model_bundle, **base_inputs)
    fig.add_trace(
        go.Scatter(
            x=[current_x],
            y=[current_y],
            mode="markers",
            name="Your Current Setting",
            marker={"color": "#111827", "size": 12, "symbol": "diamond", "line": {"color": "#ffffff", "width": 2}},
        )
    )

    fig.add_hline(y=safe_limit, line_dash="dash", line_color="#16a34a", annotation_text=f"SAFE Limit ({safe_limit:.1f} m)")
    fig.add_hline(y=watch_limit, line_dash="dash", line_color="#dc2626", annotation_text=f"CRITICAL Limit ({watch_limit:.1f} m)")

    fig.update_layout(
        title=f"What-If Explorer: Effect of Changing {FEATURE_DISPLAY_NAMES[sweep_feature]}",
        xaxis_title=FEATURE_DISPLAY_NAMES[sweep_feature],
        yaxis_title="Predicted Depth (m)",
        yaxis_range=[0, max(15.5, max(preds) + 1.0)],
    )
    return _style_chart(fig, height=380)


def render_sidebar(model_bundle: dict[str, Any], df: pd.DataFrame) -> None:
    safe_limit = model_bundle["safe_limit"]
    watch_limit = model_bundle["watch_limit"]

    with st.sidebar:
        st.header("💧 Guide & Thresholds")
        st.markdown(
            """
            <div class="hint-pill">
            <strong>How to read depth:</strong><br/>
            Depth is measured <em>downwards</em> from ground level.<br/>
            <strong>Lower metres = closer to surface = better!</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.subheader("Risk Classification")
        for status_key, range_text in [
            ("SAFE", f"<= {safe_limit:.1f} m"),
            ("WATCH", f"{safe_limit:.1f} m – {watch_limit:.1f} m"),
            ("CRITICAL", f"> {watch_limit:.1f} m"),
        ]:
            st.markdown(
                f"""
                <div style="padding: 0.45rem 0.75rem; border-radius: 8px;
                            border-left: 4px solid {STATUS_COLORS[status_key]};
                            background: {STATUS_BG_COLORS[status_key]};
                            margin-bottom: 0.45rem; font-size: 0.9rem;">
                    <strong style="color: {STATUS_COLORS[status_key]};">{status_key}</strong>: {range_text}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.subheader("Project Summary")
        st.caption(f"• **Model**: Linear Regression (`groundwater_model.pkl`)")
        st.caption(f"• **Records**: {len(df)} monthly observations")
        st.caption(f"• **Villages**: {df['village'].nunique()} Gram Panchayat villages")
        st.caption(f"• **Years**: {int(df['year'].min())} – {int(df['year'].max())}")
        st.caption(f"• **Dataset Avg Depth**: {df['water_table_depth_m'].mean():.2f} m")


def render_predictor_tab(model_bundle: dict[str, Any], df: pd.DataFrame) -> None:
    _init_predictor_state()
    safe_limit = model_bundle["safe_limit"]
    watch_limit = model_bundle["watch_limit"]

    st.subheader("Quick Test Scenarios")
    st.caption("Click a preset below to auto-fill realistic conditions, or adjust the sliders manually.")
    preset_cols = st.columns(len(PRESET_SCENARIOS))
    for col, (name, scenario) in zip(preset_cols, PRESET_SCENARIOS.items()):
        col.button(name, on_click=_apply_preset, args=(scenario,), width="stretch")

    st.divider()
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("Enter Village Conditions")
        month_options = list(MONTH_NAMES.keys())
        month = st.selectbox(
            "Month of Year",
            options=month_options,
            format_func=lambda m: f"{m} — {MONTH_NAMES[m]}",
            key="month",
            help="Select the calendar month (1 = January to 12 = December).",
        )
        rainfall_mm = st.slider(
            "Monthly Rainfall (mm)",
            min_value=0.0,
            max_value=400.0,
            step=1.0,
            key="rainfall_mm",
            help=f"Historical dataset range: {df['rainfall_mm'].min():.1f} – {df['rainfall_mm'].max():.1f} mm.",
        )
        pumping_hours = st.slider(
            "Daily Pumping Hours (hrs/day)",
            min_value=0.5,
            max_value=14.0,
            step=0.1,
            key="pumping_hours_per_day",
            help=f"Historical dataset range: {df['pumping_hours_per_day'].min():.1f} – {df['pumping_hours_per_day'].max():.1f} hrs/day.",
        )
        working_borewells = st.slider(
            "Working Borewells (count)",
            min_value=1,
            max_value=30,
            step=1,
            key="working_borewells",
            help=f"Historical dataset range: {int(df['working_borewells'].min())} – {int(df['working_borewells'].max())} borewells.",
        )

        village_compare = st.selectbox(
            "Compare against a Village's Historical Average (optional)",
            options=["None (Dataset Overall Avg)"] + sorted(df["village"].unique().tolist()),
        )

    predicted_depth = predict_depth(
        model_bundle,
        rainfall_mm=rainfall_mm,
        pumping_hours_per_day=pumping_hours,
        working_borewells=working_borewells,
        month=month,
    )
    status = (
        "SAFE"
        if predicted_depth <= safe_limit
        else ("WATCH" if predicted_depth <= watch_limit else "CRITICAL")
    )

    if village_compare == "None (Dataset Overall Avg)":
        baseline_label = "Dataset Overall Avg"
        baseline_depth = float(df["water_table_depth_m"].mean())
    else:
        baseline_label = f"{village_compare} Historical Avg"
        baseline_depth = float(df.loc[df["village"] == village_compare, "water_table_depth_m"].mean())

    diff = predicted_depth - baseline_depth

    with right_col:
        st.subheader("Prediction & Risk Advisory")
        st.markdown(
            f"""
            <div class="status-card" style="border-color:{STATUS_COLORS[status]}; background:{STATUS_BG_COLORS[status]};">
                <div class="status-title" style="color:{STATUS_COLORS[status]};">{STATUS_LABELS[status]}</div>
                <p class="status-sub">
                    Predicted depth for <strong>{MONTH_NAMES[month]}</strong> is
                    <strong>{predicted_depth:.2f} metres</strong> below ground.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Predicted Depth", f"{predicted_depth:.2f} m")
        kpi2.metric(
            f"vs {baseline_label}",
            f"{baseline_depth:.2f} m",
            delta=f"{diff:+.2f} m",
            delta_color="inverse",
            help="Positive delta means deeper (worse) than average; negative means shallower (better).",
        )
        kpi3.metric("Status", status)

        st.plotly_chart(build_gauge_figure(predicted_depth, safe_limit, watch_limit), width="stretch")

        st.markdown("#### Recommended Actions for Gram Panchayat")
        for item in SUGGESTIONS[status]:
            st.markdown(f"- {item}")

    st.divider()
    st.subheader("Understand & Explore This Prediction")
    g_col1, g_col2 = st.columns(2, gap="large")

    with g_col1:
        intercept, contrib_df = compute_feature_contributions(
            model_bundle,
            rainfall_mm=rainfall_mm,
            pumping_hours_per_day=pumping_hours,
            working_borewells=working_borewells,
            month=month,
        )
        st.plotly_chart(build_contribution_figure(intercept, contrib_df), width="stretch")

    with g_col2:
        sweep_choice = st.selectbox(
            "Choose a factor to vary in the What-If curve:",
            options=["working_borewells", "pumping_hours_per_day", "rainfall_mm", "month"],
            format_func=lambda f: FEATURE_DISPLAY_NAMES[f],
        )
        base_inputs = {
            "rainfall_mm": rainfall_mm,
            "pumping_hours_per_day": pumping_hours,
            "working_borewells": working_borewells,
            "month": month,
        }
        st.plotly_chart(build_sensitivity_figure(model_bundle, sweep_choice, base_inputs), width="stretch")


def render_historical_tab(model_bundle: dict[str, Any], df: pd.DataFrame) -> None:
    safe_limit = model_bundle["safe_limit"]
    watch_limit = model_bundle["watch_limit"]

    st.subheader("Explore Village & Seasonal Groundwater Trends")
    f1, f2, f3 = st.columns(3)
    villages_all = sorted(df["village"].unique().tolist())
    years_all = sorted(df["year"].unique().tolist())

    selected_villages = f1.multiselect("Villages", options=villages_all, default=villages_all)
    selected_years = f2.multiselect("Years", options=years_all, default=years_all)
    selected_statuses = f3.multiselect("Status", options=STATUS_ORDER, default=STATUS_ORDER)

    filtered = df[
        df["village"].isin(selected_villages)
        & df["year"].isin(selected_years)
        & df["status"].isin(selected_statuses)
    ].copy()

    if filtered.empty:
        st.info("No records match your current filter selection. Try selecting at least one village, year, and status.")
        return

    k1, k2, k3, k4 = st.columns(4)
    critical_pct = (filtered["status"] == "CRITICAL").mean() * 100.0
    k1.metric("Records Selected", f"{len(filtered)}")
    k2.metric("Average Depth", f"{filtered['water_table_depth_m'].mean():.2f} m")
    k3.metric("Average Rainfall", f"{filtered['rainfall_mm'].mean():.1f} mm")
    k4.metric("Critical Readings", f"{critical_pct:.1f}%")

    row1_c1, row1_c2 = st.columns(2, gap="large")
    with row1_c1:
        village_avg = (
            filtered.groupby("village", as_index=False)["water_table_depth_m"]
            .mean()
            .sort_values("water_table_depth_m")
        )
        village_avg["status"] = village_avg["water_table_depth_m"].apply(
            lambda d: "SAFE" if d <= safe_limit else ("WATCH" if d <= watch_limit else "CRITICAL")
        )
        fig_v = px.bar(
            village_avg,
            x="water_table_depth_m",
            y="village",
            orientation="h",
            color="status",
            color_discrete_map=STATUS_COLORS,
            text=village_avg["water_table_depth_m"].round(2),
            labels={"water_table_depth_m": "Avg Water Table Depth (m)", "village": "Village", "status": "Status"},
            title="Average Water Table Depth by Village",
        )
        fig_v.add_vline(x=safe_limit, line_dash="dash", line_color="#16a34a")
        fig_v.add_vline(x=watch_limit, line_dash="dash", line_color="#dc2626")
        fig_v.update_traces(textposition="outside")
        st.plotly_chart(_style_chart(fig_v), width="stretch")

    with row1_c2:
        monthly_avg = (
            filtered.groupby(["month", "month_name"], as_index=False)["water_table_depth_m"]
            .mean()
            .sort_values("month")
        )
        fig_m = go.Figure()
        fig_m.add_hrect(y0=0, y1=safe_limit, fillcolor="rgba(22,163,74,0.08)", line_width=0)
        fig_m.add_hrect(y0=safe_limit, y1=watch_limit, fillcolor="rgba(217,119,6,0.08)", line_width=0)
        fig_m.add_hrect(
            y0=watch_limit,
            y1=max(15.0, float(monthly_avg["water_table_depth_m"].max()) + 1.0),
            fillcolor="rgba(220,38,38,0.08)",
            line_width=0,
        )
        fig_m.add_trace(
            go.Scatter(
                x=monthly_avg["month_name"],
                y=monthly_avg["water_table_depth_m"],
                mode="lines+markers",
                line={"color": "#2563eb", "width": 3},
                marker={"size": 8},
                name="Avg Depth (m)",
            )
        )
        fig_m.add_hline(y=safe_limit, line_dash="dash", line_color="#16a34a")
        fig_m.add_hline(y=watch_limit, line_dash="dash", line_color="#dc2626")
        fig_m.update_layout(
            title="Seasonal Pattern (Average Depth by Month)",
            xaxis_title="Month",
            yaxis_title="Avg Water Table Depth (m)",
            yaxis_range=[0, max(15.0, float(monthly_avg["water_table_depth_m"].max()) + 1.0)],
        )
        st.plotly_chart(_style_chart(fig_m), width="stretch")

    row2_c1, row2_c2 = st.columns(2, gap="large")
    with row2_c1:
        fig_rain = px.scatter(
            filtered,
            x="rainfall_mm",
            y="water_table_depth_m",
            color="status",
            color_discrete_map=STATUS_COLORS,
            category_orders={"status": STATUS_ORDER},
            hover_data=["village", "year", "month_name", "working_borewells"],
            labels={
                "rainfall_mm": "Monthly Rainfall (mm)",
                "water_table_depth_m": "Water Table Depth (m)",
                "status": "Status",
            },
            title="Rainfall vs Water Table Depth",
            opacity=0.8,
        )
        if len(filtered) >= 2 and filtered["rainfall_mm"].nunique() > 1:
            slope, intercept = np.polyfit(filtered["rainfall_mm"], filtered["water_table_depth_m"], 1)
            x_line = np.linspace(filtered["rainfall_mm"].min(), filtered["rainfall_mm"].max(), 50)
            fig_rain.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name="Trendline",
                    line={"color": "#374151", "width": 2, "dash": "dot"},
                )
            )
        st.plotly_chart(_style_chart(fig_rain), width="stretch")

    with row2_c2:
        status_counts = (
            filtered["status"]
            .value_counts()
            .reindex(STATUS_ORDER, fill_value=0)
            .reset_index()
        )
        status_counts.columns = ["status", "count"]
        fig_pie = px.pie(
            status_counts,
            names="status",
            values="count",
            color="status",
            color_discrete_map=STATUS_COLORS,
            hole=0.48,
            title="Share of Safe, Watch, and Critical Readings",
        )
        fig_pie.update_traces(textinfo="percent+label+value")
        st.plotly_chart(_style_chart(fig_pie), width="stretch")

    fig_bore = px.scatter(
        filtered,
        x="working_borewells",
        y="water_table_depth_m",
        color="pumping_hours_per_day",
        color_continuous_scale="YlOrRd",
        hover_data=["village", "year", "month_name", "rainfall_mm", "status"],
        labels={
            "working_borewells": "Working Borewells",
            "water_table_depth_m": "Water Table Depth (m)",
            "pumping_hours_per_day": "Pumping (hrs/day)",
        },
        title="Borewells & Daily Pumping Hours vs Water Table Depth",
    )
    fig_bore.add_hline(y=safe_limit, line_dash="dash", line_color="#16a34a")
    fig_bore.add_hline(y=watch_limit, line_dash="dash", line_color="#dc2626")
    st.plotly_chart(_style_chart(fig_bore, height=360), width="stretch")

    with st.expander("View & Download Filtered Dataset", expanded=False):
        st.dataframe(filtered, width="stretch", hide_index=True)
        st.download_button(
            "Download Filtered Data (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="groundwater_filtered_records.csv",
            mime="text/csv",
        )


def render_model_tab(model_bundle: dict[str, Any], df: pd.DataFrame) -> None:
    metrics = get_metrics(model_bundle, df)
    test_scores = metrics["test_scores"]
    train_scores = metrics["train_scores"]
    test_results = metrics["test_results"]

    st.subheader("Model Accuracy & Plain-English Explanation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test R² Score", f"{test_scores['R2 Score']:.4f}", help="Closer to 1.00 means the model explains more variation.")
    m2.metric("Test MAE", f"{test_scores['MAE (m)']:.2f} m", help="Average prediction error in metres.")
    m3.metric("Test RMSE", f"{test_scores['RMSE (m)']:.2f} m")
    m4.metric("Train / Test Split", f"{metrics['train_count']} / {metrics['test_count']}")

    model = model_bundle["model"]
    features = model_bundle["features"]
    coefs = list(getattr(model, "coef_", []))
    intercept = float(getattr(model, "intercept_", 0.0))

    coef_map = dict(zip(features, coefs))
    st.markdown(
        f"""
        <div class="formula-box">
            <strong>Model Formula Loaded from <code>groundwater_model.pkl</code>:</strong><br/>
            <code>water_table_depth_m = {intercept:.3f}
            {coef_map.get('rainfall_mm', 0.0):+.5f} × rainfall_mm
            {coef_map.get('pumping_hours_per_day', 0.0):+.4f} × pumping_hours_per_day
            {coef_map.get('working_borewells', 0.0):+.4f} × working_borewells
            {coef_map.get('month', 0.0):+.4f} × month</code>
            <br/><br/>
            <strong>What this means in simple terms:</strong>
            <ul>
                <li>Every <strong>+100 mm</strong> of monthly rainfall recharges groundwater and <strong>reduces depth by {abs(coef_map.get('rainfall_mm', 0.0) * 100):.2f} m</strong> (closer to surface).</li>
                <li>Each additional <strong>working borewell</strong> pushes the water table <strong>deeper by +{coef_map.get('working_borewells', 0.0):.2f} m</strong>.</li>
                <li>Each extra <strong>hour/day of pumping</strong> pushes the water table <strong>deeper by +{coef_map.get('pumping_hours_per_day', 0.0):.2f} m</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        coef_df = pd.DataFrame(
            {
                "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in features],
                "Coefficient": coefs,
                "Effect": ["Deepens (Worse)" if c > 0 else "Recharges (Better)" for c in coefs],
            }
        ).sort_values("Coefficient")
        fig_coef = px.bar(
            coef_df,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Effect",
            color_discrete_map={"Deepens (Worse)": "#dc2626", "Recharges (Better)": "#16a34a"},
            text=coef_df["Coefficient"].round(4),
            title="Feature Coefficients (Linear Regression)",
        )
        fig_coef.add_vline(x=0, line_color="#6b7280", line_width=1)
        fig_coef.update_traces(textposition="outside")
        st.plotly_chart(_style_chart(fig_coef), width="stretch")

    with c2:
        fig_avp = px.scatter(
            test_results,
            x="actual_depth_m",
            y="predicted_depth_m",
            hover_data=["village"] if "village" in test_results.columns else None,
            labels={"actual_depth_m": "Actual Depth (m)", "predicted_depth_m": "Predicted Depth (m)"},
            title="Actual vs Predicted Water Table Depth (80 Test Records)",
            opacity=0.85,
        )
        min_v = float(min(test_results["actual_depth_m"].min(), test_results["predicted_depth_m"].min()))
        max_v = float(max(test_results["actual_depth_m"].max(), test_results["predicted_depth_m"].max()))
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Prediction (y = x)",
                line={"color": "#16a34a", "dash": "dash", "width": 2},
            )
        )
        st.plotly_chart(_style_chart(fig_avp), width="stretch")

    c3, c4 = st.columns([1.2, 0.8], gap="large")
    with c3:
        fig_res = px.histogram(
            test_results,
            x="residual_m",
            nbins=20,
            labels={"residual_m": "Prediction Error (Actual − Predicted, metres)"},
            title="Distribution of Prediction Errors on Test Set",
            color_discrete_sequence=["#2563eb"],
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#dc2626")
        st.plotly_chart(_style_chart(fig_res, height=340), width="stretch")

    with c4:
        st.markdown("#### Train vs Test Score Comparison")
        report_df = pd.DataFrame({"Training (320)": train_scores, "Testing (80)": test_scores}).round(4)
        st.dataframe(report_df, width="stretch")


def render_batch_tab(model_bundle: dict[str, Any]) -> None:
    st.subheader("Batch Village Forecast (Upload CSV)")
    st.markdown(
        "Upload a CSV file containing columns: "
        "`rainfall_mm`, `pumping_hours_per_day`, `working_borewells`, `month` "
        "(optional columns like `village` and `year` are preserved)."
    )

    sample_df = pd.DataFrame(
        [
            {"village": "Rampur", "year": 2026, "rainfall_mm": 45.0, "pumping_hours_per_day": 6.5, "working_borewells": 15, "month": 5},
            {"village": "Shivpur", "year": 2026, "rainfall_mm": 260.0, "pumping_hours_per_day": 4.0, "working_borewells": 12, "month": 8},
            {"village": "Devgaon", "year": 2026, "rainfall_mm": 10.0, "pumping_hours_per_day": 9.2, "working_borewells": 22, "month": 4},
        ]
    )
    st.download_button(
        "Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_groundwater_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file above to generate predictions and risk alerts for multiple villages at once.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
        pred_df = predict_batch(model_bundle, raw_df)
    except Exception as exc:
        st.error(f"Could not process uploaded file: {exc}")
        return

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Rows Predicted", f"{len(pred_df)}")
    s2.metric("SAFE", f"{int((pred_df['predicted_status'] == 'SAFE').sum())}")
    s3.metric("WATCH", f"{int((pred_df['predicted_status'] == 'WATCH').sum())}")
    s4.metric("CRITICAL", f"{int((pred_df['predicted_status'] == 'CRITICAL').sum())}")

    counts = (
        pred_df["predicted_status"]
        .value_counts()
        .reindex(STATUS_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Status", "Villages / Rows"]
    fig_batch = px.bar(
        counts,
        x="Status",
        y="Villages / Rows",
        color="Status",
        color_discrete_map=STATUS_COLORS,
        text="Villages / Rows",
        title="Batch Forecast Status Summary",
    )
    fig_batch.update_traces(textposition="outside")
    st.plotly_chart(_style_chart(fig_batch, height=320), width="stretch")

    def _color_status(val: Any) -> str:
        color = STATUS_COLORS.get(str(val), "")
        return f"color: {color}; font-weight: 700;" if color else ""

    styled = pred_df.style.map(_color_status, subset=["predicted_status"])
    st.dataframe(styled, width="stretch", hide_index=True)

    st.download_button(
        "Download Predictions CSV",
        data=pred_df.to_csv(index=False).encode("utf-8"),
        file_name="groundwater_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    try:
        model_bundle = get_model_bundle()
        df = get_dataset(model_bundle["safe_limit"], model_bundle["watch_limit"])
    except Exception as exc:
        st.error(f"Startup Error: {exc}")
        st.stop()

    st.title("💧 Groundwater Level Predictor & Advisory Dashboard")
    st.caption(
        "Estimate village water table depth below ground using your trained ML model "
        "(`groundwater_model.pkl`), view risk alerts, and explore historical trends."
    )

    render_sidebar(model_bundle, df)

    tab_predict, tab_history, tab_model, tab_batch = st.tabs(
        [
            "🎯 Live Predictor & Advisor",
            "📊 Village & Historical Graphs",
            "🧠 Model Performance",
            "📂 Batch CSV Forecast",
        ]
    )

    with tab_predict:
        render_predictor_tab(model_bundle, df)
    with tab_history:
        render_historical_tab(model_bundle, df)
    with tab_model:
        render_model_tab(model_bundle, df)
    with tab_batch:
        render_batch_tab(model_bundle)


if __name__ == "__main__":
    main()
