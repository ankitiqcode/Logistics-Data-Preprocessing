# Logistics Data Preprocessing

## Project Overview

This project was developed for the **Logistics Data Analyst Internship - Week 2 task**, which focuses on data collection, cleaning, and preprocessing for logistics analysis. It takes a realistic (intentionally messy) logistics shipment dataset and builds a complete, reproducible Python pipeline that turns it into a clean, consistent, analysis-ready dataset.

The project is a **data preprocessing project**, not a machine learning project — the emphasis is on data quality: identifying and correctly handling missing values, duplicate records, inconsistent categorical text, and outliers, and on documenting *why* each technique was chosen.

## Objectives

- Simulate realistic logistics data collection
- Explore and understand the raw dataset's structure and quality
- Detect and handle missing values appropriately per column type
- Detect and remove duplicate shipment records
- Standardize inconsistent categorical text (e.g. `'road'`, `'ROAD'`, `'Road'`)
- Detect and treat outliers using the IQR method
- Normalize numeric features for downstream analysis
- Produce a clean, final dataset with full documentation of every step

## Technologies

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Workflow

```text
Raw Data
   |
Data Inspection
   |
Data Cleaning
   |
Missing Value Handling
   |
Duplicate Removal
   |
Data Type Fixing
   |
Inconsistent Value Standardization
   |
Outlier Detection
   |
Outlier Treatment
   |
Normalization
   |
Clean Dataset
```

## Project Structure

```text
Logistics-Data-Preprocessing/
│
├── data/
│   ├── raw/
│   │   └── logistics_data.csv           # Raw, intentionally messy dataset
│   └── processed/
│       └── cleaned_logistics_data.csv   # Final cleaned & scaled dataset
│
├── notebooks/
│   └── logistics_data_preprocessing.ipynb   # Full step-by-step walkthrough
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Loading + inspecting the raw dataset
│   ├── data_cleaning.py           # Missing values, duplicates, dtypes, text cleanup
│   ├── outlier_detection.py       # IQR-based outlier detection & treatment
│   ├── normalization.py           # MinMaxScaler-based feature scaling
│   └── preprocessing_pipeline.py  # Runs the full end-to-end pipeline
│
├── visualizations/
│   ├── missing_values.png         # Missing values per column (before cleaning)
│   ├── outlier_analysis.png       # Boxplots of key numeric columns
│   └── correlation_heatmap.png    # Correlation between numeric variables
│
├── reports/
│   └── preprocessing_summary.md   # Auto-generated summary of every cleaning step
│
├── generate_raw_data.py           # Generates the sample raw dataset (optional, already run)
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

Clone the repository and install dependencies:

```bash
git clone <repository-url>
cd Logistics-Data-Preprocessing
pip install -r requirements.txt
```

### Option 1: Run the full pipeline as a script

```bash
python src/preprocessing_pipeline.py
```

This will print progress for every step, regenerate the three charts in `visualizations/`, save the cleaned dataset to `data/processed/cleaned_logistics_data.csv`, and rewrite `reports/preprocessing_summary.md` with statistics calculated directly from the data.

### Option 2: Walk through the notebook

```bash
jupyter notebook notebooks/logistics_data_preprocessing.ipynb
```

The notebook mirrors the pipeline step-by-step with explanations, so it's the best place to see *why* each decision was made, not just what the code does.

> Note: `generate_raw_data.py` was used to create `data/raw/logistics_data.csv` and does not need to be re-run — it is included only for transparency about how the sample dataset was built (with realistic missing values, duplicates, inconsistent text, and outliers deliberately mixed in).

## Results

Running the pipeline on the included raw dataset (329 rows, 12 columns) produced the following results — all figures are calculated directly by the pipeline, not hard-coded:

- **59 missing values** across 6 columns were resolved using median imputation (numeric columns) and mode imputation (categorical columns).
- **9 duplicate shipment records** were identified and removed (including one that only became identical to another row after outlier capping — a second duplicate check after treatment catches this case).
- **Transport_Mode** and **Vehicle_Type** each had over a dozen inconsistent raw text variants (e.g. `'Road'`, `'road'`, `'ROAD'`) standardized into a single Title Case category per value.
- **11 outlier values** were detected across 5 numeric columns using the IQR method and capped (winsorized) rather than deleted, preserving every shipment record.
- The final cleaned dataset has **320 rows and 17 columns** (12 original + 5 `_scaled` numeric columns), with **zero missing values and zero duplicate rows**.

Full details, including the exact IQR bounds and per-column statistics, are in [`reports/preprocessing_summary.md`](reports/preprocessing_summary.md).

## Key Learnings

- Real-world logistics data (even simulated) reliably contains multiple, simultaneous data quality issues — cleaning steps need to be applied in the right order, since one step (like outlier capping) can affect the outcome of another (like duplicate detection).
- The right way to handle missing data depends on the column's type and distribution: median imputation is more robust than mean imputation for skewed numeric fields like shipping cost, while categorical fields need a mode-based fill instead.
- The IQR method is a practical, distribution-agnostic way to flag outliers, and capping is often preferable to deletion when the rest of the row still contains valid information.
- Feature scaling (MinMaxScaler) is a distinct step from cleaning — it should be applied only after the data is already clean, or it will scale around distorted min/max values.
- Writing preprocessing logic as small, reusable functions (rather than one long script) makes it possible to reuse the exact same logic in both a standalone pipeline script and an explanatory Jupyter notebook.

## Internship Information

```text
Role: Logistics Data Analyst Intern
Task: Week 2 – Data Collection, Cleaning, and Preprocessing for Logistics Analysis
Duration: 4 Weeks
```

## Author

```text
Ankit Verma
GitHub: https://github.com/CodingwithAnkit-tech
```
