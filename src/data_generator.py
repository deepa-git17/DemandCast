"""
Synthetic Retail & FMCG Demand Data Generator for DemandCast.

Generates 2 years (730 days) of daily demand data across 3 retail stores and
5 FMCG SKUs (10,950 total rows) with realistic seasonality, weekend spikes,
holiday effects, promotional lifts, price elasticity, temperature sensitivity,
supplier lead times, and simulated inventory stock levels.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Resolve project root and default data output path in an OS-agnostic way
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "retail_demand.csv"

# Store profiles: (base demand multiplier, temperature offset in Celsius)
STORE_CONFIG = {
    "STORE_01": {"name": "Metro Flagship", "multiplier": 1.35, "temp_offset": 1.5},
    "STORE_02": {"name": "Suburban Mart", "multiplier": 1.05, "temp_offset": 0.0},
    "STORE_03": {"name": "Express Corner", "multiplier": 0.78, "temp_offset": -1.2},
}

# 5 FMCG/Retail SKU profiles with distinct categories, pricing, and lead times
SKU_CONFIG = {
    "SKU_01": {
        "category": "Beverages",
        "base_demand": 85.0,
        "base_price": 3.49,
        "lead_time": 3,
        "temp_sensitivity": 0.018,  # Higher demand on warmer days
        "promo_lift": 0.38,
        "weekend_lift": 0.25,
        "stock_factor": 1.8,  # Lower stock ratio -> prone to stockout risk
    },
    "SKU_02": {
        "category": "Dairy",
        "base_demand": 72.0,
        "base_price": 4.99,
        "lead_time": 2,
        "temp_sensitivity": 0.005,
        "promo_lift": 0.28,
        "weekend_lift": 0.20,
        "stock_factor": 3.4,
    },
    "SKU_03": {
        "category": "Snacks",
        "base_demand": 95.0,
        "base_price": 3.99,
        "lead_time": 4,
        "temp_sensitivity": 0.004,
        "promo_lift": 0.45,
        "weekend_lift": 0.35,
        "stock_factor": 2.4,
    },
    "SKU_04": {
        "category": "Personal Care",
        "base_demand": 42.0,
        "base_price": 8.99,
        "lead_time": 6,
        "temp_sensitivity": 0.001,
        "promo_lift": 0.32,
        "weekend_lift": 0.12,
        "stock_factor": 14.5,  # Higher buffer -> some overstock examples
    },
    "SKU_05": {
        "category": "Household",
        "base_demand": 50.0,
        "base_price": 11.49,
        "lead_time": 7,
        "temp_sensitivity": 0.000,
        "promo_lift": 0.35,
        "weekend_lift": 0.18,
        "stock_factor": 5.2,
    },
}

# Fixed retail holiday calendar (month, day) across the 2-year window
RETAIL_HOLIDAYS = {
    (1, 1),   # New Year's Day
    (2, 14),  # Valentine's Day
    (5, 26),  # Memorial Weekend
    (7, 4),   # Independence Day
    (9, 1),   # Labor Day
    (10, 31), # Halloween
    (11, 27), # Thanksgiving
    (11, 28), # Black Friday
    (12, 24), # Christmas Eve
    (12, 25), # Christmas Day
    (12, 31), # New Year's Eve
}


def generate_synthetic_data(
    output_path: Path | str | None = None,
    num_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a 730-day synthetic multi-store, multi-SKU retail demand dataset.

    Parameters
    ----------
    output_path : Path | str | None
        Destination CSV file path. Defaults to `data/retail_demand.csv`.
    num_days : int
        Number of historical days to simulate (default 730 = 2 years).
    seed : int
        Random seed for full reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated dataset sorted by Store_ID, SKU_ID, and Date.
    """
    rng = np.random.default_rng(seed)
    save_path = Path(output_path) if output_path is not None else DEFAULT_DATA_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a continuous 730-day date index ending on a fixed recent anchor date
    end_date = pd.Timestamp("2026-11-30")
    dates = pd.date_range(end=end_date, periods=num_days, freq="D")

    day_of_year = dates.day_of_year.to_numpy()
    day_of_week = dates.day_of_week.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)
    is_holiday = np.array(
        [1 if (d.month, d.day) in RETAIL_HOLIDAYS else 0 for d in dates],
        dtype=int,
    )

    # Smooth annual sinusoidal seasonality + gentle upward growth trend
    annual_seasonality = 1.0 + 0.14 * np.sin(2.0 * np.pi * (day_of_year - 80) / 365.0)
    growth_trend = 1.0 + 0.08 * (np.arange(num_days) / num_days)

    records: list[dict] = []

    for store_idx, (store_id, store_meta) in enumerate(STORE_CONFIG.items()):
        # Regional daily temperature curve (Celsius) with seasonal cycle + noise
        base_temp = 19.0 + store_meta["temp_offset"]
        temp_series = (
            base_temp
            + 11.0 * np.sin(2.0 * np.pi * (day_of_year - 105) / 365.0)
            + rng.normal(0.0, 2.2, size=num_days)
        )
        temp_series = np.round(temp_series, 1)

        for sku_idx, (sku_id, sku_meta) in enumerate(SKU_CONFIG.items()):
            # Simulate realistic promotional campaigns (~14% of days, clustered in 3-5 day bursts)
            is_promo = np.zeros(num_days, dtype=int)
            day_ptr = int(rng.integers(2, 14))
            while day_ptr < num_days:
                promo_len = int(rng.integers(3, 6))
                is_promo[day_ptr : min(day_ptr + promo_len, num_days)] = 1
                day_ptr += promo_len + int(rng.integers(14, 28))

            # Holidays also frequently trigger promotional campaigns
            is_promo = np.where((is_holiday == 1) & (rng.random(num_days) < 0.7), 1, is_promo)

            # Dynamic pricing: occasional small inflation/market shifts + promo discounts (12%-25%)
            price_drift = 1.0 + 0.04 * (np.arange(num_days) / num_days)
            promo_discount = np.where(
                is_promo == 1,
                rng.uniform(0.75, 0.88, size=num_days),
                1.0,
            )
            unit_price = np.round(sku_meta["base_price"] * price_drift * promo_discount, 2)

            # Price elasticity effect relative to base price
            price_ratio = sku_meta["base_price"] / unit_price
            price_effect = np.power(price_ratio, 0.85)

            # Combine demand drivers multiplicatively + autoregressive momentum
            temp_delta = temp_series - 18.0
            temp_effect = np.clip(1.0 + sku_meta["temp_sensitivity"] * temp_delta, 0.80, 1.35)
            weekend_effect = 1.0 + sku_meta["weekend_lift"] * is_weekend
            holiday_effect = 1.0 + 0.42 * is_holiday
            promo_effect = 1.0 + sku_meta["promo_lift"] * is_promo

            expected_demand = (
                sku_meta["base_demand"]
                * store_meta["multiplier"]
                * annual_seasonality
                * growth_trend
                * temp_effect
                * weekend_effect
                * holiday_effect
                * promo_effect
                * price_effect
            )

            # Add correlated AR(1) demand shocks + Poisson/Gaussian observation noise
            ar_shock = np.zeros(num_days)
            for t in range(1, num_days):
                ar_shock[t] = 0.45 * ar_shock[t - 1] + rng.normal(0.0, 0.055)

            raw_units = expected_demand * (1.0 + ar_shock) + rng.normal(0.0, 3.5, size=num_days)
            units_sold = np.maximum(1, np.round(raw_units)).astype(int)

            # Simulate realistic inventory stock trajectory with periodic replenishment
            # Vary stock factor slightly by store so dashboard shows diverse risk profiles
            store_stock_adj = [0.72, 1.05, 1.38][store_idx]
            target_days_cover = max(1.4, sku_meta["stock_factor"] * store_stock_adj)
            lead_time = int(sku_meta["lead_time"])
            avg_daily = float(np.mean(units_sold))
            reorder_threshold = avg_daily * (lead_time + 1.5)
            order_up_to = avg_daily * (lead_time + target_days_cover)

            current_stock_series = np.zeros(num_days, dtype=int)
            stock = int(round(order_up_to))
            pending_arrivals: dict[int, int] = {}

            for t in range(num_days):
                if t in pending_arrivals:
                    stock += pending_arrivals.pop(t)
                current_stock_series[t] = max(0, stock)
                stock = max(0, stock - int(units_sold[t]))
                # Trigger replenishment order if stock dips below threshold and no order in flight
                if stock <= reorder_threshold and not pending_arrivals:
                    arrival_day = t + lead_time
                    order_qty = max(10, int(round(order_up_to - stock)))
                    pending_arrivals[arrival_day] = order_qty

            # Ensure final day's stock represents realistic varied risk states across the 15 pairs
            final_day_profiles = {
                ("STORE_01", "SKU_01"): 1.3,   # Critical stockout risk
                ("STORE_01", "SKU_02"): 4.2,   # Optimal
                ("STORE_01", "SKU_03"): 2.6,   # Low stock
                ("STORE_01", "SKU_04"): 18.0,  # Overstock
                ("STORE_01", "SKU_05"): 5.5,   # Low stock
                ("STORE_02", "SKU_01"): 3.8,   # Optimal
                ("STORE_02", "SKU_02"): 1.4,   # Critical stockout risk
                ("STORE_02", "SKU_03"): 6.2,   # Optimal
                ("STORE_02", "SKU_04"): 8.5,   # Optimal
                ("STORE_02", "SKU_05"): 2.4,   # Critical stockout risk
                ("STORE_03", "SKU_01"): 2.2,   # Low stock
                ("STORE_03", "SKU_02"): 16.5,  # Overstock
                ("STORE_03", "SKU_03"): 4.8,   # Optimal
                ("STORE_03", "SKU_04"): 3.1,   # Low stock
                ("STORE_03", "SKU_05"): 21.0,  # Overstock
            }
            final_cover = final_day_profiles.get((store_id, sku_id), target_days_cover)
            current_stock_series[-1] = max(5, int(round(avg_daily * final_cover)))

            for t in range(num_days):
                records.append(
                    {
                        "Date": dates[t].strftime("%Y-%m-%d"),
                        "Store_ID": store_id,
                        "SKU_ID": sku_id,
                        "Category": sku_meta["category"],
                        "Unit_Price": float(unit_price[t]),
                        "Is_Promo": int(is_promo[t]),
                        "Is_Holiday": int(is_holiday[t]),
                        "Temperature": float(temp_series[t]),
                        "Lead_Time_Days": lead_time,
                        "Current_Stock": int(current_stock_series[t]),
                        "Units_Sold": int(units_sold[t]),
                    }
                )

    df = pd.DataFrame(records)
    df = df.sort_values(["Store_ID", "SKU_ID", "Date"]).reset_index(drop=True)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    generated_df = generate_synthetic_data()
    print(f"Generated {len(generated_df):,} rows at {DEFAULT_DATA_PATH}")
    print(generated_df.head())
