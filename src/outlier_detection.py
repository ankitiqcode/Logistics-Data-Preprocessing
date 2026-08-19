"""
outlier_detection.py
----------------------
Outlier detection and treatment using the Interquartile Range (IQR) method.

Method
------
For a numeric column:
    Q1  = 25th percentile
    Q3  = 75th percentile
    IQR = Q3 - Q1

    Lower Bound = Q1 - 1.5 * IQR
    Upper Bound = Q3 + 1.5 * IQR

Any value below the lower bound or above the upper bound is flagged as a
potential outlier. The IQR method is used (rather than a z-score cutoff)
because it does not assume the underlying data is normally distributed,
which suits skewed logistics fields like cost and delivery time.
"""

import numpy as np
import pandas as pd

OUTLIER_COLUMNS = [
    "Distance_km",
    "Shipment_Weight_kg",
    "Shipping_Cost",
    "Delivery_Time_days",
    "Order_Value",
]


def calculate_iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple:
    """
    Calculate the lower and upper IQR bounds for a numeric Series.

    Returns
    -------
    (lower_bound, upper_bound) : tuple of float
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    return lower_bound, upper_bound


def detect_outliers(df: pd.DataFrame, columns: list = None) -> dict:
    """
    Detect outliers in each specified numeric column using the IQR method.

    Returns
    -------
    dict
        Maps column name -> dict with keys:
            'lower_bound', 'upper_bound', 'n_outliers', 'outlier_indices'
    """
    if columns is None:
        columns = OUTLIER_COLUMNS

    report = {}
    for col in columns:
        if col not in df.columns:
            continue
        lower, upper = calculate_iqr_bounds(df[col])
        mask = (df[col] < lower) | (df[col] > upper)
        report[col] = {
            "lower_bound": round(float(lower), 2),
            "upper_bound": round(float(upper), 2),
            "n_outliers": int(mask.sum()),
            "outlier_indices": df.index[mask].tolist(),
        }
    return report


def count_outliers(outlier_report: dict) -> int:
    """Return the total number of outlier values across all reported columns."""
    return sum(info["n_outliers"] for info in outlier_report.values())


def treat_outliers(df: pd.DataFrame, columns: list = None, k: float = 1.5) -> pd.DataFrame:
    """
    Treat outliers by capping (winsorizing) values to the IQR bounds rather
    than deleting the rows outright.

    Why capping instead of deletion:
    A shipment with an unusually high cost or long delivery time is still a
    real, informative record - deleting it would throw away legitimate data
    and shrink the dataset. Capping keeps the row (and its other column
    values) while preventing the single extreme value from distorting
    averages, correlations, or scaled features downstream.

    Columns where an outlier is more likely to be a genuine data-entry error
    (e.g. a Shipping_Cost that is 5x the next-highest value) still benefit
    from capping, since the direction of the error is not always known and
    capping is a conservative, reversible-in-spirit correction.
    """
    if columns is None:
        columns = OUTLIER_COLUMNS

    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        lower, upper = calculate_iqr_bounds(df[col])
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df
