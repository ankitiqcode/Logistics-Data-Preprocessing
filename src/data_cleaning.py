"""
data_cleaning.py
------------------
Functions for handling missing values, duplicate records, incorrect data
types, and inconsistent categorical text in the logistics dataset.

Each function does ONE job and returns a new/modified DataFrame, so the
pipeline in preprocessing_pipeline.py can call them in sequence and print
what changed at every step.
"""

import numpy as np
import pandas as pd

# Numeric columns where missing values are filled using the median.
# Median is used instead of the mean because logistics numeric fields
# (cost, weight, delivery time) are usually right-skewed - a few large
# shipments would otherwise pull the mean upward and produce an unrealistic
# fill value.
NUMERIC_COLUMNS = [
    "Distance_km",
    "Shipment_Weight_kg",
    "Shipping_Cost",
    "Delivery_Time_days",
    "Order_Value",
]

# Categorical columns where missing values are filled using the mode
# (most frequent category), since there is no meaningful "average"
# transport mode or vehicle type.
CATEGORICAL_COLUMNS = ["Transport_Mode", "Vehicle_Type"]


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """
    Return a Series showing how many missing values exist in each column,
    sorted from most to least missing. Only columns with at least one
    missing value are included.
    """
    missing_counts = df.isnull().sum()
    return missing_counts[missing_counts > 0].sort_values(ascending=False)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values using column-appropriate strategies:

    - Numeric columns  -> filled with the column median (robust to outliers
                            and skewed distributions common in cost/weight data).
    - Categorical columns -> filled with the column mode (most frequent
                            category), since these fields have no numeric
                            average.

    Returns a new DataFrame; the original is not modified in place.
    """
    df = df.copy()

    for col in NUMERIC_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            mode_value = df[col].mode().iloc[0]
            df[col] = df[col].fillna(mode_value)

    return df


def check_duplicates(df: pd.DataFrame) -> int:
    """Return the number of fully duplicated rows in the dataset."""
    return int(df.duplicated().sum())


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows, keeping the first occurrence.

    Duplicate shipment records typically occur because of accidental
    double-submission in the source system, not because the same shipment
    legitimately appears twice, so it is safe to drop them outright rather
    than investigate case-by-case.
    """
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to their correct data types:

    - Shipment_Date          -> datetime (handles mixed date formats)
    - Distance_km             -> numeric (float)
    - Shipment_Weight_kg      -> numeric (float)
    - Shipping_Cost           -> numeric (float)
    - Delivery_Time_days      -> numeric (integer, after filling any NaNs)
    - Order_Value             -> numeric (float)

    `errors="coerce"` is used so that any value that truly cannot be parsed
    becomes NaN instead of crashing the pipeline; such cases are rare but
    should not silently corrupt the column's dtype.
    """
    df = df.copy()

    # The raw data mixes two date formats: 'YYYY-MM-DD' (most rows) and
    # 'DD/MM/YYYY' (a small number of rows). Letting pandas guess the format
    # per-row is unreliable when formats are mixed, so each format is parsed
    # explicitly in turn, and the results are combined.
    date_col = df["Shipment_Date"].astype(str)
    parsed_iso = pd.to_datetime(date_col, format="%Y-%m-%d", errors="coerce")
    still_missing = parsed_iso.isna()
    parsed_alt = pd.to_datetime(
        date_col[still_missing], format="%d/%m/%Y", errors="coerce"
    )
    parsed_iso.loc[still_missing] = parsed_alt
    df["Shipment_Date"] = parsed_iso

    numeric_cols = [
        "Distance_km",
        "Shipment_Weight_kg",
        "Shipping_Cost",
        "Delivery_Time_days",
        "Order_Value",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Delivery_Time_days is conceptually a whole number of days.
    df["Delivery_Time_days"] = df["Delivery_Time_days"].round().astype("Int64")

    return df


def standardize_categorical_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize inconsistent categorical text so that values like
    'Road', 'road', and 'ROAD' are all treated as a single category.

    Applies title-case standardization (and whitespace trimming) to
    Transport_Mode, Vehicle_Type, Origin, Destination, and Delivery_Status.
    """
    df = df.copy()
    categorical_cols = [
        "Transport_Mode",
        "Vehicle_Type",
        "Origin",
        "Destination",
        "Delivery_Status",
    ]

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    return df


def get_inconsistent_value_report(df: pd.DataFrame, column: str) -> dict:
    """
    Return the raw unique values found in a categorical column BEFORE
    standardization, useful for documenting exactly what was inconsistent
    (e.g. showing 'Road', 'road', 'ROAD' all present as separate values).
    """
    unique_values = df[column].dropna().astype(str).unique().tolist()
    return {
        "column": column,
        "unique_values_before": sorted(unique_values),
        "n_unique_before": df[column].nunique(dropna=True),
    }
