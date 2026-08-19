"""
preprocessing_pipeline.py
----------------------------
Runs the complete, end-to-end preprocessing workflow:

    Load Raw Data
        -> Inspect Data
        -> Handle Missing Values
        -> Remove Duplicates
        -> Fix Data Types
        -> Standardize Categorical Values
        -> Detect Outliers
        -> Treat Outliers
        -> Normalize Numerical Features
        -> Save Processed Dataset

This script can be run directly from the project root:

    python src/preprocessing_pipeline.py

It also generates the visualizations in visualizations/ and the
reports/preprocessing_summary.md report, calculating every statistic
directly from the actual data (nothing is hard-coded).
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")  # allows saving figures without a display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Allow running this file directly (python src/preprocessing_pipeline.py)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_raw_data, show_basic_info, get_dataset_overview
from src.data_cleaning import (
    check_missing_values,
    handle_missing_values,
    check_duplicates,
    remove_duplicates,
    fix_data_types,
    standardize_categorical_values,
    get_inconsistent_value_report,
)
from src.outlier_detection import detect_outliers, count_outliers, treat_outliers, OUTLIER_COLUMNS
from src.normalization import normalize_features, NUMERIC_FEATURES_TO_SCALE

RAW_DATA_PATH = "data/raw/logistics_data.csv"
PROCESSED_DATA_PATH = "data/processed/cleaned_logistics_data.csv"
VISUALIZATIONS_DIR = "visualizations"
REPORTS_DIR = "reports"

sns.set_style("whitegrid")


def create_missing_values_chart(missing_before: pd.Series, save_path: str) -> None:
    """Bar chart of missing value counts per column, before cleaning."""
    plt.figure(figsize=(9, 5))
    if len(missing_before) == 0:
        plt.text(0.5, 0.5, "No missing values found", ha="center", va="center", fontsize=14)
        plt.axis("off")
    else:
        sns.barplot(x=missing_before.values, y=missing_before.index, color="#2E75B6")
        plt.xlabel("Number of Missing Values")
        plt.ylabel("Column")
        plt.title("Missing Values by Column (Before Cleaning)")
        plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def create_outlier_boxplots(df: pd.DataFrame, columns: list, save_path: str) -> None:
    """Boxplots (before outlier treatment) for the key numeric columns."""
    n_cols = len(columns)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, columns):
        sns.boxplot(y=df[col], ax=ax, color="#2E75B6")
        ax.set_title(col)
        ax.set_ylabel("")

    fig.suptitle("Outlier Analysis - Boxplots (Before Treatment)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def create_correlation_heatmap(df: pd.DataFrame, columns: list, save_path: str) -> None:
    """Correlation heatmap between the key numeric logistics variables."""
    plt.figure(figsize=(8, 6))
    corr = df[columns].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True)
    plt.title("Correlation Heatmap - Numeric Logistics Variables")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def write_summary_report(stats: dict, save_path: str) -> None:
    """Write reports/preprocessing_summary.md using only calculated statistics."""
    lines = []
    lines.append("# Logistics Data Preprocessing - Summary Report\n")
    lines.append("## 1. Dataset Overview\n")
    lines.append(f"- **Original rows:** {stats['n_rows_before']}")
    lines.append(f"- **Original columns:** {stats['n_columns_before']}")
    lines.append(f"- **Final rows (after cleaning):** {stats['n_rows_after']}")
    lines.append(f"- **Final columns (after cleaning, including scaled features):** {stats['n_columns_after']}\n")

    lines.append("## 2. Missing Values\n")
    if stats["missing_before"]:
        lines.append("| Column | Missing Values Found |")
        lines.append("|---|---|")
        for col, count in stats["missing_before"].items():
            lines.append(f"| {col} | {count} |")
    else:
        lines.append("No missing values were found.")
    lines.append(f"\n**Total missing values found:** {stats['total_missing_before']}")
    lines.append("**Handling method:** Numeric columns imputed with the column median; "
                  "categorical columns imputed with the column mode.\n")

    lines.append("## 3. Duplicate Records\n")
    lines.append(f"- **Duplicate rows found:** {stats['duplicates_found']}")
    lines.append(f"- **Duplicate rows removed:** {stats['duplicates_found']}")
    lines.append(f"- **Rows remaining after deduplication:** {stats['n_rows_after_dedup']}\n")

    lines.append("## 4. Inconsistent Categorical Values\n")
    for col, report in stats["inconsistent_reports"].items():
        lines.append(f"- **{col}** had {report['n_unique_before']} distinct raw values before "
                      f"standardization: {report['unique_values_before']}")
    lines.append("\nAll categorical text was standardized to a consistent Title Case format "
                  "(e.g. 'road', 'ROAD', 'Road' -> 'Road').\n")

    lines.append("## 5. Outlier Detection and Treatment\n")
    lines.append(f"- **Method:** IQR (Interquartile Range), with bounds "
                  "Q1 - 1.5xIQR and Q3 + 1.5xIQR")
    lines.append(f"- **Total outlier values detected:** {stats['total_outliers']}\n")
    lines.append("| Column | Lower Bound | Upper Bound | Outliers Found |")
    lines.append("|---|---|---|---|")
    for col, info in stats["outlier_report"].items():
        lines.append(f"| {col} | {info['lower_bound']} | {info['upper_bound']} | {info['n_outliers']} |")
    lines.append("\n**Treatment method:** Outlier values were capped (winsorized) to the "
                  "IQR bounds rather than removed, to preserve the rest of each affected "
                  "shipment record.\n")

    lines.append("## 6. Normalization\n")
    lines.append(f"- **Technique used:** MinMaxScaler (scales values to a [0, 1] range)")
    lines.append(f"- **Columns scaled:** {', '.join(stats['scaled_columns'])}\n")

    lines.append("## 7. Final Dataset Information\n")
    lines.append(f"- **File:** `data/processed/cleaned_logistics_data.csv`")
    lines.append(f"- **Final shape:** {stats['n_rows_after']} rows x {stats['n_columns_after']} columns")
    lines.append(f"- **Remaining missing values:** {stats['missing_after_total']}")
    lines.append(f"- **Remaining duplicate rows:** {stats['duplicates_after']}\n")

    lines.append("## 8. Key Observations\n")
    lines.append(f"- The raw dataset required cleaning in every category tested: missing "
                  f"values, duplicate records, inconsistent categorical text, and outliers "
                  f"were all present.")
    lines.append(f"- {stats['total_missing_before']} missing values across "
                  f"{len(stats['missing_before'])} columns were resolved using median/mode "
                  f"imputation appropriate to each column's data type.")
    lines.append(f"- {stats['duplicates_found']} duplicate shipment records were identified "
                  f"and removed.")
    lines.append(f"- {stats['total_outliers']} outlier values were detected across "
                  f"{len(stats['outlier_report'])} numeric columns and capped rather than "
                  f"deleted, preserving all {stats['n_rows_after']} shipment records.")

    lines.append("\n## 9. Conclusion\n")
    lines.append("The cleaned dataset in `data/processed/cleaned_logistics_data.csv` is free "
                  "of missing values, duplicate rows, and inconsistent category labels, with "
                  "outliers controlled and numeric features scaled for downstream analysis. "
                  "This dataset is now suitable for exploratory analysis, KPI calculation, or "
                  "predictive modeling.\n")

    with open(save_path, "w") as f:
        f.write("\n".join(lines))


def run_pipeline():
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)

    # ---------------- Step 1: Load Raw Data ----------------
    print("\nSTEP 1: Loading raw data...")
    df_raw = load_raw_data(RAW_DATA_PATH)
    overview_before = get_dataset_overview(df_raw)

    # ---------------- Step 2: Inspect Data ----------------
    print("\nSTEP 2: Inspecting raw data...")
    show_basic_info(df_raw)

    # ---------------- Step 3: Missing Value Analysis ----------------
    print("\nSTEP 3: Checking missing values...")
    missing_before = check_missing_values(df_raw)
    print(missing_before)
    create_missing_values_chart(
        missing_before, os.path.join(VISUALIZATIONS_DIR, "missing_values.png")
    )

    # ---------------- Step 4: Handle Missing Values ----------------
    print("\nSTEP 4: Handling missing values (median/mode imputation)...")
    df = handle_missing_values(df_raw)
    print(f"Remaining missing values: {int(df.isnull().sum().sum())}")

    # ---------------- Step 5: Duplicate Analysis + Removal ----------------
    print("\nSTEP 5: Checking and removing duplicate records...")
    duplicates_found = check_duplicates(df)
    print(f"Duplicate rows found: {duplicates_found}")
    df = remove_duplicates(df)
    print(f"Rows after removing duplicates: {df.shape[0]}")

    # ---------------- Step 6: Fix Data Types ----------------
    print("\nSTEP 6: Fixing data types...")
    df = fix_data_types(df)
    print(df.dtypes)

    # ---------------- Step 7: Standardize Inconsistent Categorical Values ----------------
    print("\nSTEP 7: Standardizing inconsistent categorical values...")
    inconsistent_reports = {}
    for col in ["Transport_Mode", "Vehicle_Type"]:
        inconsistent_reports[col] = get_inconsistent_value_report(df_raw, col)
    df = standardize_categorical_values(df)
    print("Categorical values standardized to Title Case.")

    # ---------------- Step 8 & 9: Outlier Detection + Treatment ----------------
    print("\nSTEP 8: Detecting outliers (IQR method)...")
    outlier_report = detect_outliers(df, OUTLIER_COLUMNS)
    total_outliers = count_outliers(outlier_report)
    print(f"Total outliers detected: {total_outliers}")

    create_outlier_boxplots(
        df, OUTLIER_COLUMNS, os.path.join(VISUALIZATIONS_DIR, "outlier_analysis.png")
    )

    print("\nSTEP 9: Treating outliers (capping to IQR bounds)...")
    df = treat_outliers(df, OUTLIER_COLUMNS)

    # Capping outlier values can occasionally cause two previously-distinct
    # rows to become fully identical (e.g. two extreme values both capped to
    # the same upper bound). A second, lightweight duplicate check catches
    # this so the final dataset is guaranteed duplicate-free.
    post_outlier_duplicates = check_duplicates(df)
    if post_outlier_duplicates > 0:
        print(f"Found {post_outlier_duplicates} duplicate(s) created by outlier capping - removing.")
        df = remove_duplicates(df)
        duplicates_found += post_outlier_duplicates

    # ---------------- Correlation heatmap (after cleaning) ----------------
    create_correlation_heatmap(
        df, OUTLIER_COLUMNS, os.path.join(VISUALIZATIONS_DIR, "correlation_heatmap.png")
    )

    # ---------------- Step 10: Normalize Numerical Features ----------------
    print("\nSTEP 10: Normalizing numeric features (MinMaxScaler)...")
    df = normalize_features(df, NUMERIC_FEATURES_TO_SCALE)

    # ---------------- Step 11: Save Processed Dataset ----------------
    print("\nSTEP 11: Saving cleaned dataset...")
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned dataset saved to '{PROCESSED_DATA_PATH}'")
    print(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")

    # ---------------- Build the summary report ----------------
    stats = {
        "n_rows_before": overview_before["n_rows"],
        "n_columns_before": overview_before["n_columns"],
        "n_rows_after": df.shape[0],
        "n_columns_after": df.shape[1],
        "missing_before": missing_before.to_dict(),
        "total_missing_before": int(missing_before.sum()),
        "duplicates_found": duplicates_found,
        "n_rows_after_dedup": df.shape[0],
        "inconsistent_reports": inconsistent_reports,
        "outlier_report": outlier_report,
        "total_outliers": total_outliers,
        "scaled_columns": NUMERIC_FEATURES_TO_SCALE,
        "missing_after_total": int(df.isnull().sum().sum()),
        "duplicates_after": int(df.duplicated().sum()),
    }
    write_summary_report(stats, os.path.join(REPORTS_DIR, "preprocessing_summary.md"))
    print(f"\nSummary report written to '{os.path.join(REPORTS_DIR, 'preprocessing_summary.md')}'")

    print("\nPipeline complete.")
    return df


if __name__ == "__main__":
    run_pipeline()
