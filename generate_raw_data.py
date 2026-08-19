"""
generate_raw_data.py
---------------------
Generates a realistic, intentionally 'messy' logistics dataset and saves it to
data/raw/logistics_data.csv.

This script is NOT part of the preprocessing pipeline itself - it exists only
to create a believable raw dataset (with missing values, duplicates,
inconsistent categorical text, and outliers) that the preprocessing project
then cleans. A real internship project would receive this kind of raw export
directly from a company's systems.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_RECORDS = 320

cities = [
    "Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata",
    "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
]

transport_modes_clean = ["Road", "Rail", "Air", "Sea"]
# Intentionally inconsistent raw text that maps back to the clean modes above
transport_modes_raw = [
    "Road", "road", "ROAD", "Rail", "rail", "RAIL",
    "Air", "air", "AIR", "Sea", "sea", "SEA",
]

vehicle_types_clean = ["Truck", "Van", "Container", "Bike"]
vehicle_types_raw = [
    "Truck", "truck", "TRUCK", "Van", "van",
    "Container", "container", "Bike", "bike", "BIKE",
]

delivery_status_options = ["Delivered", "In Transit", "Delayed", "Cancelled"]


def random_date():
    start = pd.Timestamp("2026-01-01")
    end = pd.Timestamp("2026-05-31")
    delta_days = (end - start).days
    return start + pd.Timedelta(days=int(np.random.randint(0, delta_days)))


rows = []
for i in range(1, N_RECORDS + 1):
    origin, destination = np.random.choice(cities, size=2, replace=False)

    distance_km = np.round(np.random.normal(loc=650, scale=280), 1)
    distance_km = max(distance_km, 15)  # keep distances plausible/positive

    weight_kg = np.round(np.random.normal(loc=180, scale=90), 1)
    weight_kg = max(weight_kg, 5)

    # Cost roughly scales with distance and weight, plus noise
    shipping_cost = np.round(
        (distance_km * 0.55) + (weight_kg * 1.8) + np.random.normal(0, 400), 2
    )
    shipping_cost = max(shipping_cost, 200)

    delivery_time_days = int(max(1, np.round(distance_km / 220 + np.random.normal(1.5, 1.0))))

    order_value = np.round(np.random.normal(loc=45000, scale=20000), 2)
    order_value = max(order_value, 1500)

    row = {
        "Shipment_ID": f"SHIP{i:04d}",
        "Shipment_Date": random_date().strftime("%Y-%m-%d"),
        "Origin": origin,
        "Destination": destination,
        "Transport_Mode": np.random.choice(transport_modes_raw),
        "Distance_km": distance_km,
        "Shipment_Weight_kg": weight_kg,
        "Shipping_Cost": shipping_cost,
        "Delivery_Time_days": delivery_time_days,
        "Order_Value": order_value,
        "Vehicle_Type": np.random.choice(vehicle_types_raw),
        "Delivery_Status": np.random.choice(
            delivery_status_options, p=[0.72, 0.14, 0.10, 0.04]
        ),
    }
    rows.append(row)

df = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Intentionally inject data quality issues so the preprocessing steps have
# something real to detect and fix.
# ---------------------------------------------------------------------------

# 1. Missing values - scattered across several columns
missing_targets = {
    "Shipment_Weight_kg": 14,
    "Shipping_Cost": 10,
    "Delivery_Time_days": 8,
    "Order_Value": 12,
    "Transport_Mode": 6,
    "Vehicle_Type": 7,
}
for col, n_missing in missing_targets.items():
    idx = np.random.choice(df.index, size=n_missing, replace=False)
    df.loc[idx, col] = np.nan

# 2. Duplicate rows - simulate accidental double-submission of a shipment record
duplicate_rows = df.sample(n=9, random_state=1)
df = pd.concat([df, duplicate_rows], ignore_index=True)

# 3. A few date values written in an inconsistent format (still parseable)
alt_format_idx = np.random.choice(df.index, size=8, replace=False)
df.loc[alt_format_idx, "Shipment_Date"] = pd.to_datetime(
    df.loc[alt_format_idx, "Shipment_Date"]
).dt.strftime("%d/%m/%Y")

# 4. Outliers - a handful of unrealistic extreme values
outlier_idx = np.random.choice(df.index, size=6, replace=False)
df.loc[outlier_idx[:2], "Shipping_Cost"] = df["Shipping_Cost"].max() * np.random.uniform(4, 6)
df.loc[outlier_idx[2:4], "Distance_km"] = df["Distance_km"].max() * np.random.uniform(3, 4)
df.loc[outlier_idx[4:6], "Delivery_Time_days"] = 45  # implausibly long delivery

# Shuffle row order so duplicates aren't neatly appended at the end
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("data/raw/logistics_data.csv", index=False)
print(f"Raw dataset generated: {df.shape[0]} rows, {df.shape[1]} columns")
print("Saved to data/raw/logistics_data.csv")
