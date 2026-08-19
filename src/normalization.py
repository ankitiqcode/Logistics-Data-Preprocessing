"""
normalization.py
------------------
Scales numeric logistics features so they are comparable in magnitude.

Why MinMaxScaler:
Distance_km, Shipment_Weight_kg, Shipping_Cost, Delivery_Time_days, and
Order_Value are all on very different numeric scales (a handful of days vs.
tens of thousands of currency units). MinMaxScaler rescales every column to
a common [0, 1] range, which keeps the relationships between values
interpretable and works well for any distance-based or gradient-based
analysis performed later in the project. StandardScaler (z-score scaling)
would be preferable if the downstream analysis specifically assumed
normally-distributed features - since this project's goal is general-purpose
cleaned data rather than a specific regression model, MinMaxScaler's bounded,
easy-to-interpret output is the more suitable default here.

ID and categorical columns are intentionally excluded from scaling, since
scaling an identifier or category label is meaningless.
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

NUMERIC_FEATURES_TO_SCALE = [
    "Distance_km",
    "Shipment_Weight_kg",
    "Shipping_Cost",
    "Delivery_Time_days",
    "Order_Value",
]


def normalize_features(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """
    Apply MinMaxScaler to the specified numeric columns, adding new columns
    with a '_scaled' suffix so the original, human-readable values are
    preserved alongside the scaled versions.

    Returns a new DataFrame; the original numeric columns are left untouched.
    """
    if columns is None:
        columns = NUMERIC_FEATURES_TO_SCALE

    df = df.copy()
    columns = [c for c in columns if c in df.columns]

    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(df[columns])

    for i, col in enumerate(columns):
        df[f"{col}_scaled"] = scaled_values[:, i]

    return df
