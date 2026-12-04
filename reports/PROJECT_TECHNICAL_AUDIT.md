# Project Technical Audit

## 1. Existing Architecture & Implementation Status
- **Data Engineering (`src/data_loader.py`, `src/data_cleaning.py`, `src/feature_engineering.py`)**: Modular ETL pipeline loading `data/raw/clients.csv` (2,000 rows) and `data/raw/properties.csv` (10,000 rows), parsing mixed dates and currency strings, validating `clients.client_id = properties.client_ref`, and aggregating `Sold`-only transactions to buyer level. **Status: Working.**
- **ML Pipeline (`src/preprocessing.py`, `src/clustering.py`, `src/evaluation.py`, `src/profiling.py`, `src/train_pipeline.py`)**: `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) producing 84 features, K-Means (`K=4`, `random_state=42`), Hierarchical (Ward linkage), and persisted `.pkl`/`.json` artifacts in `models/`. **Status: Working.**
- **Dashboard (`dashboard/app.py`, `dashboard/pages/*.py`, `dashboard/components/filters.py`)**: 4-page Streamlit BI app with global sidebar filters (`Country`, `Region`, `Acquisition Purpose`, `Client Type`). **Status: Working.**
- **Tests (`tests/test_pipeline.py`)**: 4 pytest unit/integration tests. **Status: Passing (4/4).**

## 2. Data & Model Risks
- **Property Count Discrepancy Resolved**: Earlier drafts cited 9,244 properties; actual `data/raw/properties.csv` has **10,000** rows (`7,305` `Sold`, `2,695` `Available` with missing `client_ref`, `0` duplicates).
- **High-Dimensional One-Hot Encoding**: 74 of 84 features are one-hot encoded categoricals, diluting Euclidean distances and yielding a modest Silhouette Score (`0.1203` for K-Means, `0.0875` for Ward).
- **Small Cluster (Cluster 2, n=48)**: 2.4% of buyers, but highest cohesion (`sil_mean=0.3205`) driven by high purchase frequency (`6–13` units vs population mean `3.65`).
- **No Wealth/Income Data**: Transaction values reflect observed spend only, not personal net worth.
