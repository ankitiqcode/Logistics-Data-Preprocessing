"""
data_loader.py
---------------
Functions for loading the raw logistics dataset and printing a quick
overview of its shape, columns, data types, and summary statistics.

These functions are intentionally simple - their job is just to make it easy
to inspect the dataset before any cleaning happens.
"""

import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """
    Load the raw logistics CSV file into a pandas DataFrame.

    Parameters
    ----------
    path : str
        Path to the raw CSV file (e.g. 'data/raw/logistics_data.csv').

    Returns
    -------
    pd.DataFrame
        The raw, unmodified dataset.
    """
    try:
        df = pd.read_csv(path)
        print(f"Loaded dataset from '{path}' successfully.")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Could not find the raw dataset at '{path}'. "
            "Make sure you have run generate_raw_data.py first, or that "
            "the file path is correct relative to the project root."
        )


def show_basic_info(df: pd.DataFrame) -> None:
    """
    Print a quick overview of the dataset: shape, column names, dtypes,
    the first few rows, and summary statistics for numeric columns.
    """
    print("=" * 60)
    print("DATASET SHAPE")
    print("=" * 60)
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    print("\n" + "=" * 60)
    print("COLUMN NAMES")
    print("=" * 60)
    print(list(df.columns))

    print("\n" + "=" * 60)
    print("DATA TYPES")
    print("=" * 60)
    print(df.dtypes)

    print("\n" + "=" * 60)
    print("FIRST 5 RECORDS")
    print("=" * 60)
    print(df.head())

    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS (numeric columns)")
    print("=" * 60)
    print(df.describe())


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """
    Return a dictionary summarizing key facts about the dataset.
    Used later when building the preprocessing_summary.md report, so that
    every number in that report is calculated directly from the data.
    """
    return {
        "n_rows": df.shape[0],
        "n_columns": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
