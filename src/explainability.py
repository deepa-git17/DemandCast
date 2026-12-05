"""
Explainable AI (SHAP) Module for DemandCast.

Uses SHAP TreeExplainer on the trained P50 Quantile XGBoost forecasting model
to quantify how promotions, holidays, price changes, seasonality, and recent
sales momentum push forecasted demand up or down.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

# Human-readable labels for dashboard charts
FEATURE_DISPLAY_NAMES = {
    "Store_Encoded": "Store Profile",
    "SKU_Encoded": "SKU Identity",
    "Category_Encoded": "Product Category",
    "Unit_Price": "Unit Price ($)",
    "Is_Promo": "Promotion Active",
    "Is_Holiday": "Holiday Event",
    "Temperature": "Temperature (°C)",
    "Lead_Time_Days": "Supplier Lead Time",
    "day_of_week": "Day of Week",
    "month": "Month of Year",
    "is_weekend": "Weekend Spike",
    "dow_sin": "Weekly Cycle (Sin)",
    "dow_cos": "Weekly Cycle (Cos)",
    "month_sin": "Annual Seasonality (Sin)",
    "month_cos": "Annual Seasonality (Cos)",
    "lag_7": "7-Day Lag Sales",
    "lag_14": "14-Day Lag Sales",
    "lag_28": "28-Day Lag Sales",
    "rolling_mean_7": "7-Day Sales Momentum",
    "rolling_std_7": "7-Day Demand Volatility",
}


def compute_shap_drivers(
    p50_model: Any,
    feature_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, float]:
    """
    Compute SHAP feature contributions for a forecast horizon feature matrix.

    Parameters
    ----------
    p50_model : XGBRegressor
        Trained median (P50) quantile regressor.
    feature_df : pd.DataFrame
        Feature rows across the forecasted horizon for the selected Store & SKU.
    top_n : int
        Number of top drivers to return ranked by absolute SHAP impact.

    Returns
    -------
    tuple[pd.DataFrame, float]
        (DataFrame with Feature, Display_Name, Mean_SHAP, Abs_SHAP, Direction;
         base expected value of the model).
    """
    explainer = shap.TreeExplainer(p50_model)
    shap_values = explainer.shap_values(feature_df)

    # Handle scalar or 1D array expected_value returned by different SHAP versions
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[0])
    else:
        base_val = float(base_val)

    shap_arr = np.asarray(shap_values, dtype=float)
    mean_shap = np.mean(shap_arr, axis=0)
    mean_abs_shap = np.mean(np.abs(shap_arr), axis=0)

    driver_df = pd.DataFrame(
        {
            "Feature": feature_df.columns,
            "Display_Name": [
                FEATURE_DISPLAY_NAMES.get(col, col) for col in feature_df.columns
            ],
            "Mean_SHAP": np.round(mean_shap, 3),
            "Abs_SHAP": np.round(mean_abs_shap, 3),
        }
    )
    driver_df["Direction"] = np.where(
        driver_df["Mean_SHAP"] >= 0,
        "Increases Demand (+)",
        "Decreases Demand (-)",
    )

    driver_df = (
        driver_df.sort_values("Abs_SHAP", ascending=False)
        .head(top_n)
        .sort_values("Abs_SHAP", ascending=True)
        .reset_index(drop=True)
    )
    return driver_df, round(base_val, 2)
