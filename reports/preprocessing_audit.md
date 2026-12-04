# Preprocessing Audit

- **Pipeline**: `ColumnTransformer` (`models/preprocessing_pipeline.pkl`) with:
  - Numerical (`10` features): `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical (`5` features): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Leakage Check**: No `client_id`, `listing_id`, `first_name`, `last_name`, or `cluster_id` is included. Preprocessor is fit once during training and reused via `transform_new_data()` during inference.
- **Unknown Categories & Missing Values**: Verified via `reports/model_artifact_validation.json` (unknown country + `NaN` age transformed without error).
