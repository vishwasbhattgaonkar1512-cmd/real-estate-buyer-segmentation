# Model Reproducibility Report

- **Artifacts**: `models/kmeans_model.pkl`, `models/preprocessing_pipeline.pkl`, `models/model_metadata.json`.
- **Verification**: Loaded in a fresh Python process; `X.shape[1] == 84` aligned with metadata; repeated predictions on 10-row sample are 100% identical; unknown categories and `NaN` numeric values are handled without refitting (`reports/model_artifact_validation.json`).
- **Dashboard**: Streamlit app loads persisted artifacts without retraining.
