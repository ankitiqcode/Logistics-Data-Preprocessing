# Logistics Data Preprocessing - Summary Report

## 1. Dataset Overview

- **Original rows:** 329
- **Original columns:** 12
- **Final rows (after cleaning):** 320
- **Final columns (after cleaning, including scaled features):** 17

## 2. Missing Values

| Column | Missing Values Found |
|---|---|
| Shipment_Weight_kg | 14 |
| Order_Value | 13 |
| Shipping_Cost | 11 |
| Delivery_Time_days | 8 |
| Vehicle_Type | 7 |
| Transport_Mode | 6 |

**Total missing values found:** 59
**Handling method:** Numeric columns imputed with the column median; categorical columns imputed with the column mode.

## 3. Duplicate Records

- **Duplicate rows found:** 9
- **Duplicate rows removed:** 9
- **Rows remaining after deduplication:** 320

## 4. Inconsistent Categorical Values

- **Transport_Mode** had 12 distinct raw values before standardization: ['AIR', 'Air', 'RAIL', 'ROAD', 'Rail', 'Road', 'SEA', 'Sea', 'air', 'rail', 'road', 'sea']
- **Vehicle_Type** had 10 distinct raw values before standardization: ['BIKE', 'Bike', 'Container', 'TRUCK', 'Truck', 'Van', 'bike', 'container', 'truck', 'van']

All categorical text was standardized to a consistent Title Case format (e.g. 'road', 'ROAD', 'Road' -> 'Road').

## 5. Outlier Detection and Treatment

- **Method:** IQR (Interquartile Range), with bounds Q1 - 1.5xIQR and Q3 + 1.5xIQR
- **Total outlier values detected:** 11

| Column | Lower Bound | Upper Bound | Outliers Found |
|---|---|---|---|
| Distance_km | -48.7 | 1376.9 | 3 |
| Shipment_Weight_kg | -41.25 | 411.15 | 2 |
| Shipping_Cost | -594.79 | 1977.13 | 3 |
| Delivery_Time_days | 1.0 | 9.0 | 2 |
| Order_Value | -15712.76 | 103733.75 | 1 |

**Treatment method:** Outlier values were capped (winsorized) to the IQR bounds rather than removed, to preserve the rest of each affected shipment record.

## 6. Normalization

- **Technique used:** MinMaxScaler (scales values to a [0, 1] range)
- **Columns scaled:** Distance_km, Shipment_Weight_kg, Shipping_Cost, Delivery_Time_days, Order_Value

## 7. Final Dataset Information

- **File:** `data/processed/cleaned_logistics_data.csv`
- **Final shape:** 320 rows x 17 columns
- **Remaining missing values:** 0
- **Remaining duplicate rows:** 0

## 8. Key Observations

- The raw dataset required cleaning in every category tested: missing values, duplicate records, inconsistent categorical text, and outliers were all present.
- 59 missing values across 6 columns were resolved using median/mode imputation appropriate to each column's data type.
- 9 duplicate shipment records were identified and removed.
- 11 outlier values were detected across 5 numeric columns and capped rather than deleted, preserving all 320 shipment records.

## 9. Conclusion

The cleaned dataset in `data/processed/cleaned_logistics_data.csv` is free of missing values, duplicate rows, and inconsistent category labels, with outliers controlled and numeric features scaled for downstream analysis. This dataset is now suitable for exploratory analysis, KPI calculation, or predictive modeling.
