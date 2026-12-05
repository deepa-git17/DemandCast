"""
DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence Dashboard.

An interactive Streamlit + Plotly supply-chain analytics web application powered by:
- PyTorch Multi-Horizon LSTM Neural Network
- XGBoost Quantile Regressors (P10 / P50 / P90 prediction intervals)
- SHAP (SHapley Additive exPlanations) for demand driver attribution
- Dynamic Inventory Optimization Engine (Safety Stock, ROP, EOQ, Risk Alerts)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import DEFAULT_DATA_PATH, generate_synthetic_data
from src.explainability import compute_shap_drivers
from src.inventory_optimizer import optimize_inventory
from src.train_pipeline import (
    MODELS_DIR,
    forecast_all_skus,
    forecast_multi_horizon,
    load_artifacts,
    models_exist,
    run_training_pipeline,
)

# ---------------------------------------------------------------------------
# Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DemandCast | Supply Chain & AI Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Clean executive typography and card styling */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0d9488 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        color: #475569;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STATUS_COLORS = {
    "Critical Stockout Risk": "#dc2626",
    "Low Stock - Reorder Soon": "#f59e0b",
    "Optimal": "#10b981",
    "Overstock": "#3b82f6",
}


# ---------------------------------------------------------------------------
# Auto-Bootstrap & Cached Data / Model Loaders
# ---------------------------------------------------------------------------
def ensure_ready() -> None:
    """Ensure synthetic data and trained model artifacts exist on first launch."""
    data_missing = not Path(DEFAULT_DATA_PATH).exists()
    models_missing = not models_exist(MODELS_DIR)

    if data_missing or models_missing:
        with st.spinner(
            "First-time setup: generating 2 years of retail data and training LSTM + Quantile AI models..."
        ):
            if data_missing:
                generate_synthetic_data(DEFAULT_DATA_PATH)
            if models_missing:
                run_training_pipeline(DEFAULT_DATA_PATH, MODELS_DIR)


@st.cache_data(show_spinner=False)
def load_demand_data() -> pd.DataFrame:
    """Load historical demand CSV with parsed dates."""
    df = pd.read_csv(DEFAULT_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_resource(show_spinner=False)
def load_trained_models() -> dict:
    """Load trained PyTorch LSTM, XGBoost Quantile models, scalers, and metrics."""
    return load_artifacts(MODELS_DIR)


@st.cache_data(show_spinner=False)
def get_all_sku_forecasts(
    horizon_days: int,
    promo_discount_pct: float = 0.0,
) -> pd.DataFrame:
    """Compute cached multi-horizon forecasts across all 15 Store x SKU pairs."""
    df = load_demand_data()
    artifacts = load_trained_models()
    return forecast_all_skus(
        raw_df=df,
        artifacts=artifacts,
        horizon_days=horizon_days,
        promo_discount_pct=promo_discount_pct,
    )


def style_status_badge(val: str) -> str:
    """Color-code inventory stockout risk status cells in dataframe displays."""
    palette = {
        "Critical Stockout Risk": "background-color: #fee2e2; color: #991b1b; font-weight: 700;",
        "Low Stock - Reorder Soon": "background-color: #fef3c7; color: #92400e; font-weight: 700;",
        "Optimal": "background-color: #dcfce7; color: #166534; font-weight: 600;",
        "Overstock": "background-color: #dbeafe; color: #1e40af; font-weight: 600;",
    }
    return palette.get(val, "")


# ---------------------------------------------------------------------------
# Bootstrap & Data Initialization
# ---------------------------------------------------------------------------
ensure_ready()
raw_df = load_demand_data()
artifacts = load_trained_models()

latest_date = raw_df["Date"].max()
latest_snapshot = (
    raw_df[raw_df["Date"] == latest_date]
    .sort_values(["Store_ID", "SKU_ID"])
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📦 DemandCast Controls")
    st.caption(
        "Multi-Horizon AI Forecasting & Supply Chain Decision Intelligence"
    )

    exec_horizon_label = st.selectbox(
        "Executive Planning Horizon",
        options=["7 Days", "14 Days", "30 Days"],
        index=1,
        help="Horizon used for Executive Overview KPIs and aggregate category projections.",
    )
    exec_horizon_days = int(exec_horizon_label.split()[0])

    default_service_level = st.slider(
        "Baseline Service Level (%)",
        min_value=90,
        max_value=99,
        value=95,
        step=1,
        help="Target probability of meeting demand without stockout during lead time.",
    )

    st.divider()
    st.markdown("**Dataset Snapshot**")
    st.write(f"• Records: **{len(raw_df):,}** daily rows")
    st.write(f"• Stores: **{raw_df['Store_ID'].nunique()}** | SKUs: **{raw_df['SKU_ID'].nunique()}**")
    st.write(f"• History End: **{latest_date.strftime('%Y-%m-%d')}**")

    if st.button("🔄 Retrain AI Models", width="stretch"):
        with st.spinner("Retraining LSTM and Quantile Gradient Boosting models..."):
            run_training_pipeline(DEFAULT_DATA_PATH, MODELS_DIR)
            st.cache_data.clear()
            st.cache_resource.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence</h1>
        <p>PyTorch LSTM + Quantile Gradient Boosting (P10 / P50 / P90) + SHAP Explainability + Dynamic Reorder Optimization</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Precompute baseline forecasts and inventory posture for Executive Tab
baseline_fc_all = get_all_sku_forecasts(horizon_days=exec_horizon_days, promo_discount_pct=0.0)
baseline_inventory = optimize_inventory(
    latest_snapshot_df=latest_snapshot,
    forecast_df=baseline_fc_all,
    service_level=default_service_level / 100.0,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Executive Supply Chain Overview",
        "📈 Multi-Horizon Demand Forecaster",
        "⚙️ Inventory Intelligence & What-If Simulator",
        "🎯 Model Benchmarks & Accuracy",
    ]
)

# ===========================================================================
# TAB 1: Executive Supply Chain Overview
# ===========================================================================
with tab1:
    total_fc_units = float(baseline_inventory["Forecast_Demand_P50"].sum())
    projected_rev = float(baseline_inventory["Projected_Revenue"].sum())
    at_risk_count = int(
        baseline_inventory["Stockout_Risk_Status"]
        .isin(["Critical Stockout Risk", "Low Stock - Reorder Soon"])
        .sum()
    )
    lost_sales_prevented = float(baseline_inventory["Lost_Sales_Prevented"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Total Forecasted Demand ({exec_horizon_days}D)",
        f"{total_fc_units:,.0f} units",
        delta=f"{len(baseline_inventory)} Store-SKUs",
    )
    k2.metric(
        f"Projected Revenue ({exec_horizon_days}D)",
        f"${projected_rev:,.0f}",
        delta="P50 Expected",
    )
    k3.metric(
        "SKUs at Stockout Risk",
        f"{at_risk_count} / {len(baseline_inventory)}",
        delta=f"{int((baseline_inventory['Stockout_Risk_Status'] == 'Critical Stockout Risk').sum())} Critical",
        delta_color="inverse",
    )
    k4.metric(
        "Potential Lost Sales Prevented",
        f"${lost_sales_prevented:,.0f}",
        delta="Via Proactive ROP",
    )

    st.markdown("")
    col_left, col_right = st.columns([1.65, 1.0])

    with col_left:
        # Category-level historical + forecasted demand trend (last 90 days + horizon)
        recent_cutoff = latest_date - pd.Timedelta(days=90)
        hist_cat = (
            raw_df[raw_df["Date"] > recent_cutoff]
            .groupby(["Date", "Category"], as_index=False)["Units_Sold"]
            .sum()
            .rename(columns={"Units_Sold": "Demand"})
        )
        hist_cat["Type"] = "Historical"

        fc_cat = (
            baseline_fc_all.groupby(["Date", "Category"], as_index=False)["Forecast_P50"]
            .sum()
            .rename(columns={"Forecast_P50": "Demand"})
        )
        fc_cat["Type"] = "Forecast (P50)"

        combined_cat = pd.concat([hist_cat, fc_cat], ignore_index=True)

        fig_cat = px.line(
            combined_cat,
            x="Date",
            y="Demand",
            color="Category",
            line_dash="Type",
            title=f"Category-Level Demand Trends (Last 90 Days + {exec_horizon_days}-Day Forecast)",
            template="plotly_white",
        )
        fig_cat.add_vline(
            x=latest_date.timestamp() * 1000,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="Forecast Start",
        )
        fig_cat.update_layout(
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_cat, width="stretch")

    with col_right:
        status_counts = (
            baseline_inventory["Stockout_Risk_Status"]
            .value_counts()
            .reset_index()
        )
        status_counts.columns = ["Status", "Count"]
        fig_donut = px.pie(
            status_counts,
            names="Status",
            values="Count",
            hole=0.55,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Network Inventory Health Distribution",
            template="plotly_white",
        )
        fig_donut.update_traces(textposition="inside", textinfo="value+label")
        fig_donut.update_layout(
            height=410,
            showlegend=False,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_donut, width="stretch")

    st.subheader("Priority Replenishment Watchlist")
    watchlist_cols = [
        "Store_ID",
        "SKU_ID",
        "Category",
        "Current_Stock",
        "Avg_Daily_Demand",
        "Reorder_Point",
        "Recommended_Order_Qty",
        "Days_of_Supply",
        "Lost_Sales_Prevented",
        "Stockout_Risk_Status",
    ]
    styled_watch = baseline_inventory[watchlist_cols].style.map(
        style_status_badge, subset=["Stockout_Risk_Status"]
    ).format(
        {
            "Avg_Daily_Demand": "{:.1f}",
            "Days_of_Supply": "{:.1f}",
            "Lost_Sales_Prevented": "${:,.2f}",
        }
    )
    st.dataframe(styled_watch, width="stretch", height=340)


# ===========================================================================
# TAB 2: Multi-Horizon Demand Forecaster + SHAP Explainability
# ===========================================================================
with tab2:
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        selected_store = st.selectbox(
            "Select Store",
            options=sorted(raw_df["Store_ID"].unique()),
            key="tab2_store",
        )
    with c2:
        selected_sku = st.selectbox(
            "Select SKU",
            options=sorted(raw_df["SKU_ID"].unique()),
            key="tab2_sku",
        )
    with c3:
        horizon_option = st.selectbox(
            "Forecast Horizon",
            options=["7 Days", "14 Days", "30 Days"],
            index=1,
            key="tab2_horizon",
        )
        horizon_days = int(horizon_option.split()[0])
    with c4:
        sim_promo = st.toggle(
            "Simulate Active Promo",
            value=False,
            help="Toggle a promotional campaign over the forecast window to inspect demand & SHAP shift.",
        )

    fc_sku_df, shap_input_df = forecast_multi_horizon(
        raw_df=raw_df,
        artifacts=artifacts,
        store_id=selected_store,
        sku_id=selected_sku,
        horizon_days=horizon_days,
        promo_discount_pct=15.0 if sim_promo else 0.0,
        future_promo_active=sim_promo,
    )

    sku_hist = (
        raw_df[(raw_df["Store_ID"] == selected_store) & (raw_df["SKU_ID"] == selected_sku)]
        .sort_values("Date")
        .tail(90)
    )
    sku_category = str(sku_hist["Category"].iloc[-1])
    p50_sum = float(fc_sku_df["Forecast_P50"].sum())
    lstm_sum = float(fc_sku_df["Forecast_LSTM"].sum())
    avg_band_width = float((fc_sku_df["Forecast_P90"] - fc_sku_df["Forecast_P10"]).mean())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Category", sku_category)
    m2.metric(f"P50 Total ({horizon_days}D)", f"{p50_sum:,.0f} units")
    m3.metric(f"LSTM Total ({horizon_days}D)", f"{lstm_sum:,.0f} units")
    m4.metric("Avg P10–P90 Spread", f"±{avg_band_width / 2:.1f} units/day")

    # Plotly Historical + P50 + P10-P90 Confidence Band + LSTM Curve
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=sku_hist["Date"],
            y=sku_hist["Units_Sold"],
            mode="lines",
            name="Historical Sales",
            line=dict(color="#1e293b", width=2),
        )
    )
    # Shaded P10-P90 interval
    fig_fc.add_trace(
        go.Scatter(
            x=pd.concat([fc_sku_df["Date"], fc_sku_df["Date"].iloc[::-1]]),
            y=pd.concat([fc_sku_df["Forecast_P90"], fc_sku_df["Forecast_P10"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(13, 148, 136, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="P10–P90 Confidence Band",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_sku_df["Date"],
            y=fc_sku_df["Forecast_P50"],
            mode="lines+markers",
            name="Quantile Forecast (P50)",
            line=dict(color="#0d9488", width=3),
            marker=dict(size=6),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_sku_df["Date"],
            y=fc_sku_df["Forecast_LSTM"],
            mode="lines",
            name="PyTorch LSTM Forecast",
            line=dict(color="#6366f1", width=2.5, dash="dash"),
        )
    )
    fig_fc.update_layout(
        title=f"{selected_store} · {selected_sku} ({sku_category}) — {horizon_days}-Day Demand Forecast",
        xaxis_title="Date",
        yaxis_title="Units Sold / Forecasted",
        template="plotly_white",
        hovermode="x unified",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_fc, width="stretch")

    # Real-Time SHAP Explainability Section
    st.subheader("Explainable AI: Real-Time SHAP Forecast Drivers")
    shap_df, base_val = compute_shap_drivers(
        p50_model=artifacts["quantile_models"]["p50"],
        feature_df=shap_input_df,
        top_n=10,
    )

    shap_col, table_col = st.columns([1.45, 1.0])
    with shap_col:
        fig_shap = px.bar(
            shap_df,
            x="Mean_SHAP",
            y="Display_Name",
            color="Direction",
            orientation="h",
            color_discrete_map={
                "Increases Demand (+)": "#10b981",
                "Decreases Demand (-)": "#ef4444",
            },
            title=f"Top Forecast Drivers vs. Baseline ({base_val:.1f} units/day)",
            template="plotly_white",
        )
        fig_shap.add_vline(x=0, line_color="#475569", line_width=1.2)
        fig_shap.update_layout(
            xaxis_title="Average SHAP Impact on Daily Demand (Units)",
            yaxis_title="",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_shap, width="stretch")

    with table_col:
        st.markdown("**Daily Forecast Breakdown**")
        display_fc = fc_sku_df.copy()
        display_fc["Date"] = display_fc["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            display_fc[
                ["Date", "Unit_Price", "Forecast_P10", "Forecast_P50", "Forecast_P90", "Forecast_LSTM"]
            ],
            width="stretch",
            height=350,
        )


# ===========================================================================
# TAB 3: Inventory Intelligence & What-If Simulator
# ===========================================================================
with tab3:
    st.markdown(
        "Adjust commercial and supply-chain levers below to dynamically recalculate **Safety Stock**, **Reorder Points (ROP)**, **EOQ**, and **Stockout Alerts** across all 15 Store-SKU pairs."
    )

    s1, s2, s3, s4 = st.columns([1.1, 1.1, 1.1, 0.9])
    with s1:
        promo_discount_pct = st.slider(
            "Promotion Discount (%)",
            min_value=0,
            max_value=35,
            value=0,
            step=5,
            help="Simulates a network-wide promotional price discount over the planning horizon.",
        )
    with s2:
        override_lt = st.checkbox("Override Supplier Lead Time", value=False)
        lead_time_slider = st.slider(
            "Lead Time Days",
            min_value=1,
            max_value=14,
            value=4,
            step=1,
            disabled=not override_lt,
            help="Enable the checkbox above to simulate uniform supplier delays or faster lead times.",
        )
    with s3:
        sim_service_level = st.slider(
            "Safety Service Level (%)",
            min_value=90,
            max_value=99,
            value=95,
            step=1,
        )
    with s4:
        sim_horizon_days = st.selectbox(
            "Simulation Window",
            options=[7, 14, 30],
            index=1,
            format_func=lambda d: f"{d} Days",
        )

    sim_fc_all = get_all_sku_forecasts(
        horizon_days=sim_horizon_days,
        promo_discount_pct=float(promo_discount_pct),
    )
    sim_inv_df = optimize_inventory(
        latest_snapshot_df=latest_snapshot,
        forecast_df=sim_fc_all,
        service_level=sim_service_level / 100.0,
        lead_time_override=lead_time_slider if override_lt else None,
    )

    # Summary KPIs for What-If Scenario
    w1, w2, w3, w4 = st.columns(4)
    w1.metric(
        "Total Reorder Units Needed",
        f"{int(sim_inv_df['Recommended_Order_Qty'].sum()):,} units",
    )
    w2.metric(
        "Critical Stockout SKUs",
        f"{int((sim_inv_df['Stockout_Risk_Status'] == 'Critical Stockout Risk').sum())}",
    )
    w3.metric(
        "Low Stock Alerts",
        f"{int((sim_inv_df['Stockout_Risk_Status'] == 'Low Stock - Reorder Soon').sum())}",
    )
    w4.metric(
        "Simulated Revenue",
        f"${sim_inv_df['Projected_Revenue'].sum():,.0f}",
    )

    # Current Stock vs Reorder Point comparison chart
    sim_chart_df = sim_inv_df.copy()
    sim_chart_df["Store_SKU"] = sim_chart_df["Store_ID"] + " | " + sim_chart_df["SKU_ID"]

    fig_inv = go.Figure()
    fig_inv.add_trace(
        go.Bar(
            x=sim_chart_df["Store_SKU"],
            y=sim_chart_df["Current_Stock"],
            name="Current Stock",
            marker_color=[
                STATUS_COLORS.get(s, "#64748b")
                for s in sim_chart_df["Stockout_Risk_Status"]
            ],
        )
    )
    fig_inv.add_trace(
        go.Scatter(
            x=sim_chart_df["Store_SKU"],
            y=sim_chart_df["Reorder_Point"],
            mode="lines+markers",
            name="Reorder Point (ROP)",
            line=dict(color="#0f172a", width=2.5, dash="dot"),
            marker=dict(size=8, symbol="diamond"),
        )
    )
    fig_inv.update_layout(
        title="Current On-Hand Stock vs. Dynamic Reorder Point (ROP)",
        xaxis_title="Store | SKU",
        yaxis_title="Units",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_inv, width="stretch")

    st.subheader("Recommended Purchase Orders & Inventory Metrics")
    styled_sim = sim_inv_df.style.map(
        style_status_badge, subset=["Stockout_Risk_Status"]
    ).format(
        {
            "Unit_Price": "${:.2f}",
            "Avg_Daily_Demand": "{:.1f}",
            "Forecast_Demand_P50": "{:.1f}",
            "Forecast_Demand_P90": "{:.1f}",
            "Days_of_Supply": "{:.1f}",
            "Projected_Revenue": "${:,.2f}",
            "Lost_Sales_Prevented": "${:,.2f}",
        }
    )
    st.dataframe(styled_sim, width="stretch", height=390)

    csv_bytes = sim_inv_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Replenishment Plan (CSV)",
        data=csv_bytes,
        file_name="demandcast_replenishment_plan.csv",
        mime="text/csv",
    )


# ===========================================================================
# TAB 4: Model Benchmarks & Accuracy
# ===========================================================================
with tab4:
    metrics = artifacts["metrics"]
    q_m = metrics["Quantile_TFT"]
    l_mh = metrics["LSTM_MultiHorizon"]
    l_nd = metrics["LSTM_NextDay"]
    test_preds = artifacts["test_predictions"]

    st.caption(
        f"Evaluated strictly out-of-sample on the last 60 days ({metrics['test_rows']:,} test rows after cutoff {metrics['cutoff_date']})."
    )

    bench_df = pd.DataFrame(
        [
            {
                "Model": "Quantile Gradient Boosting (P50/P10/P90)",
                "MAE": q_m["MAE"],
                "RMSE": q_m["RMSE"],
                "MAPE (%)": q_m["MAPE"],
                "Weighted Quantile Loss": q_m["WQL"],
            },
            {
                "Model": "PyTorch LSTM (Next-Day Horizon)",
                "MAE": l_nd["MAE"],
                "RMSE": l_nd["RMSE"],
                "MAPE (%)": l_nd["MAPE"],
                "Weighted Quantile Loss": l_nd["WQL"],
            },
            {
                "Model": "PyTorch LSTM (30-Day Multi-Horizon Avg)",
                "MAE": l_mh["MAE"],
                "RMSE": l_mh["RMSE"],
                "MAPE (%)": l_mh["MAPE"],
                "Weighted Quantile Loss": l_mh["WQL"],
            },
        ]
    )

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Quantile P50 MAE", f"{q_m['MAE']:.2f} units", delta=f"LSTM: {l_nd['MAE']:.2f}")
    b2.metric("Quantile P50 RMSE", f"{q_m['RMSE']:.2f} units", delta=f"LSTM: {l_nd['RMSE']:.2f}")
    b3.metric("Quantile P50 MAPE", f"{q_m['MAPE']:.2f}%", delta=f"LSTM: {l_nd['MAPE']:.2f}%")
    b4.metric("Weighted Quantile Loss", f"{q_m['WQL']:.4f}", delta="P10 / P50 / P90")

    st.dataframe(bench_df, width="stretch", hide_index=True)

    diag_left, diag_right = st.columns(2)
    with diag_left:
        # Actual vs Predicted parity scatter plot
        sample_df = test_preds.sample(min(600, len(test_preds)), random_state=42)
        fig_parity = go.Figure()
        fig_parity.add_trace(
            go.Scatter(
                x=sample_df["Units_Sold"],
                y=sample_df["Quantile_P50"],
                mode="markers",
                name="Quantile P50",
                marker=dict(color="#0d9488", opacity=0.65, size=7),
            )
        )
        fig_parity.add_trace(
            go.Scatter(
                x=sample_df["Units_Sold"],
                y=sample_df["LSTM_Pred"],
                mode="markers",
                name="PyTorch LSTM",
                marker=dict(color="#6366f1", opacity=0.55, size=6),
            )
        )
        max_val = float(max(sample_df["Units_Sold"].max(), sample_df["Quantile_P50"].max()))
        fig_parity.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#0f172a", dash="dash"),
            )
        )
        fig_parity.update_layout(
            title="Actual vs. Predicted Demand (Holdout Test Set)",
            xaxis_title="Actual Units Sold",
            yaxis_title="Predicted Units",
            template="plotly_white",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_parity, width="stretch")

    with diag_right:
        # Residual error distribution histogram
        resid_melt = test_preds[["Quantile_Residual", "LSTM_Residual"]].melt(
            var_name="Model", value_name="Residual"
        )
        resid_melt["Model"] = resid_melt["Model"].replace(
            {
                "Quantile_Residual": "Quantile P50 Residual",
                "LSTM_Residual": "PyTorch LSTM Residual",
            }
        )
        fig_resid = px.histogram(
            resid_melt,
            x="Residual",
            color="Model",
            barmode="overlay",
            nbins=40,
            opacity=0.65,
            color_discrete_map={
                "Quantile P50 Residual": "#0d9488",
                "PyTorch LSTM Residual": "#6366f1",
            },
            title="Residual Error Distribution (Actual - Predicted)",
            template="plotly_white",
        )
        fig_resid.add_vline(x=0, line_color="#0f172a", line_dash="dash")
        fig_resid.update_layout(
            xaxis_title="Forecast Error (Units)",
            yaxis_title="Count",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_resid, width="stretch")

    # Error breakdown by Category
    cat_err = (
        test_preds.groupby("Category", as_index=False)
        .agg(
            Quantile_MAE=("Quantile_Residual", lambda s: float(np.mean(np.abs(s)))),
            LSTM_MAE=("LSTM_Residual", lambda s: float(np.mean(np.abs(s)))),
        )
        .melt(id_vars="Category", var_name="Model", value_name="MAE")
    )
    fig_cat_err = px.bar(
        cat_err,
        x="Category",
        y="MAE",
        color="Model",
        barmode="group",
        color_discrete_map={"Quantile_MAE": "#0d9488", "LSTM_MAE": "#6366f1"},
        title="Out-of-Sample MAE Breakdown by Product Category",
        template="plotly_white",
    )
    fig_cat_err.update_layout(height=340)
    st.plotly_chart(fig_cat_err, width="stretch")
