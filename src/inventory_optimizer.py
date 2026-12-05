"""
Inventory Intelligence & Reorder Optimization Engine for DemandCast.

Computes Safety Stock, Reorder Point (ROP), Economic Order Quantity (EOQ),
Days of Supply, Revenue at Risk, and Stockout Risk Status using predicted
P50/P90 demand distributions and supplier lead times.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# Standard retail supply-chain cost assumptions
DEFAULT_ORDERING_COST = 45.0       # Fixed cost ($) per replenishment PO
DEFAULT_HOLDING_COST_RATE = 0.22   # Annual holding cost as a fraction of unit price


def classify_stock_status(
    current_stock: float,
    lead_time_demand: float,
    reorder_point: float,
    days_of_supply: float,
    lead_time: int,
) -> str:
    """
    Classify inventory health into one of four actionable statuses:
    - Critical Stockout Risk
    - Low Stock - Reorder Soon
    - Optimal
    - Overstock
    """
    if current_stock <= lead_time_demand:
        return "Critical Stockout Risk"
    if current_stock <= reorder_point:
        return "Low Stock - Reorder Soon"
    if days_of_supply > (lead_time + 14) and current_stock > (reorder_point * 1.8):
        return "Overstock"
    return "Optimal"


def optimize_inventory(
    latest_snapshot_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    service_level: float = 0.95,
    lead_time_override: int | None = None,
    ordering_cost: float = DEFAULT_ORDERING_COST,
    holding_cost_rate: float = DEFAULT_HOLDING_COST_RATE,
) -> pd.DataFrame:
    """
    Compute inventory optimization KPIs across all Store_ID x SKU_ID pairs.

    Parameters
    ----------
    latest_snapshot_df : pd.DataFrame
        Latest observed inventory row per Store_ID and SKU_ID.
    forecast_df : pd.DataFrame
        Multi-horizon forecast dataframe with Forecast_P50 and Forecast_P90.
    service_level : float
        Target cycle service level in [0.90, 0.99] (default 0.95 -> 95%).
    lead_time_override : int | None
        Optional lead time (days) override for What-If simulation.
    ordering_cost : float
        Fixed replenishment order cost in dollars.
    holding_cost_rate : float
        Annualized inventory holding cost percentage.

    Returns
    -------
    pd.DataFrame
        Inventory recommendations and risk classification per Store-SKU.
    """
    # Clamp service level safely and convert to standard normal Z-score
    clamped_sl = float(np.clip(service_level, 0.90, 0.99))
    z_score = float(norm.ppf(clamped_sl))

    # Aggregate forecast statistics per Store-SKU over the selected horizon
    fc_summary = (
        forecast_df.groupby(["Store_ID", "SKU_ID"], as_index=False)
        .agg(
            Forecast_Total_P50=("Forecast_P50", "sum"),
            Forecast_Total_P90=("Forecast_P90", "sum"),
            Avg_Daily_P50=("Forecast_P50", "mean"),
            Avg_Daily_P90=("Forecast_P90", "mean"),
            Avg_Forecast_Price=("Unit_Price", "mean"),
        )
    )

    merged = latest_snapshot_df.merge(fc_summary, on=["Store_ID", "SKU_ID"], how="inner")

    results: list[dict] = []
    for _, row in merged.iterrows():
        lead_time = (
            int(lead_time_override)
            if lead_time_override is not None
            else int(row["Lead_Time_Days"])
        )
        lead_time = max(1, lead_time)

        mu_daily = max(1.0, float(row["Avg_Daily_P50"]))
        p90_daily = max(mu_daily + 1.0, float(row["Avg_Daily_P90"]))

        # Estimate daily demand std dev from P90-P50 spread (P90 = mu + 1.2816 * sigma)
        sigma_daily = max(1.0, (p90_daily - mu_daily) / 1.2816)

        # Core inventory formulas
        lead_time_demand = mu_daily * lead_time
        safety_stock = z_score * sigma_daily * np.sqrt(lead_time)
        reorder_point = lead_time_demand + safety_stock

        unit_price = float(row["Avg_Forecast_Price"])
        annual_demand = mu_daily * 365.0
        holding_cost_per_unit = max(0.25, unit_price * holding_cost_rate)
        eoq = np.sqrt((2.0 * annual_demand * ordering_cost) / holding_cost_per_unit)

        current_stock = float(row["Current_Stock"])
        days_of_supply = current_stock / mu_daily

        status = classify_stock_status(
            current_stock=current_stock,
            lead_time_demand=lead_time_demand,
            reorder_point=reorder_point,
            days_of_supply=days_of_supply,
            lead_time=lead_time,
        )

        # Recommend immediate replenishment if at or below Reorder Point
        if status in ("Critical Stockout Risk", "Low Stock - Reorder Soon"):
            target_order = max(eoq, reorder_point + 0.35 * eoq - current_stock)
            recommended_order = int(np.ceil(target_order))
        else:
            recommended_order = 0

        # Revenue protected by triggering proactive replenishment before stockout
        shortfall_units = max(0.0, reorder_point - current_stock)
        lost_sales_prevented = shortfall_units * unit_price
        projected_revenue = float(row["Forecast_Total_P50"]) * unit_price

        results.append(
            {
                "Store_ID": row["Store_ID"],
                "SKU_ID": row["SKU_ID"],
                "Category": row["Category"],
                "Unit_Price": round(unit_price, 2),
                "Current_Stock": int(round(current_stock)),
                "Lead_Time_Days": lead_time,
                "Avg_Daily_Demand": round(mu_daily, 1),
                "Forecast_Demand_P50": round(float(row["Forecast_Total_P50"]), 1),
                "Forecast_Demand_P90": round(float(row["Forecast_Total_P90"]), 1),
                "Safety_Stock": int(np.ceil(safety_stock)),
                "Reorder_Point": int(np.ceil(reorder_point)),
                "EOQ": int(np.ceil(eoq)),
                "Recommended_Order_Qty": recommended_order,
                "Days_of_Supply": round(days_of_supply, 1),
                "Projected_Revenue": round(projected_revenue, 2),
                "Lost_Sales_Prevented": round(lost_sales_prevented, 2),
                "Stockout_Risk_Status": status,
            }
        )

    out_df = pd.DataFrame(results)
    # Sort so critical stockout items appear first for immediate supply-chain attention
    priority_map = {
        "Critical Stockout Risk": 0,
        "Low Stock - Reorder Soon": 1,
        "Overstock": 2,
        "Optimal": 3,
    }
    out_df["_priority"] = out_df["Stockout_Risk_Status"].map(priority_map)
    out_df = (
        out_df.sort_values(["_priority", "Days_of_Supply", "Store_ID", "SKU_ID"])
        .drop(columns=["_priority"])
        .reset_index(drop=True)
    )
    return out_df
