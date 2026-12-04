# Final Project Completion Report

## A. Project Status
- `src/data_loader.py`, `src/data_cleaning.py`, `src/feature_engineering.py`: **Working**
- `src/preprocessing.py`, `src/clustering.py`, `src/evaluation.py`, `src/profiling.py`, `src/train_pipeline.py`: **Working**
- `dashboard/app.py` & 4 pages (`1_Buyer_Overview.py`, `2_Investor_Behavior.py`, `3_Geographic_Analysis.py`, `4_Segment_Insights.py`), `dashboard/components/filters.py`: **Working**
- `tests/test_pipeline.py`: **Working**
- `reports/*`: **Generated**
- `research/research_paper.md` & `README.md`: **Updated**

## B. Dataset Results & Property Record Reconciliation
- `data/raw/clients.csv`: `2,000` rows, `0` duplicate `client_id`s
- `data/raw/properties.csv`: `10,000` raw rows, `10,000` cleaned rows (`0` duplicate rows, `0` duplicate `listing_id`s, `0` invalid dates, `0` invalid sale prices, `0` IQR outliers).
- Listing status breakdown: `7,305` `Sold` listings and `2,695` `Available` listings (`2,695` missing `client_ref`s correspond 1-to-1 with `Available` listings).
- Referential integrity: `2,000` clients with Sold properties, `0` clients without Sold properties, `0` orphan `client_ref`s.
- Saved to: `reports/final_data_quality_report.json`, `reports/final_data_quality_report.csv`

## C. K-Means Results
- **Selected K:** `4`
- **Inertia:** `16,930.0181`
- **Silhouette Score (full, n=2,000):** `0.1203`
- **Davies-Bouldin Index:** `1.9911`
- **Calinski-Harabasz Score:** `306.5292`
- **Stability ARI:** `0.9083`
- **Cluster Quality Interpretation:** Overall Silhouette (`0.1203`) is modest because 74 of 84 features are sparse one-hot encoded categorical/regional columns, causing Euclidean distance dilution and boundary overlap (Cluster 0: `sil_mean=0.0944`, Cluster 1: `sil_mean=0.1213` with 79 negative-silhouette points, Cluster 3: `sil_mean=0.1266`). Cluster 2 (`n=48`) is the most cohesive (`sil_mean=0.3205`, `1` negative silhouette) and represents genuine high-frequency buyers (`purchase_count` 6–13 vs population mean `3.65`).
- **Elbow Method (K=2..10):** Saved to `reports/elbow_method_results.csv` and `reports/elbow_method.png`
- **Full Report:** `reports/kmeans_evaluation_report.json`

## D. Hierarchical Results
- **Configuration:** `n_clusters=4`, `linkage="ward"`, `metric="euclidean"`, `n_samples=2,000`
- **Silhouette Score:** `0.0875`
- **Davies-Bouldin Index:** `1.9607`
- **Calinski-Harabasz Score:** `250.2543`
- **Cluster Distribution:** `{0: 933, 1: 709, 2: 41, 3: 317}`
- **Full Report:** `reports/hierarchical_evaluation_report.json`

## E. Cluster Profiles & F. Segment Interpretation
1. **Cluster 0 — Commercial & Mixed-Use Buyers** (`560` buyers, `28.0%`): `3.57` avg purchases, `\$1,105,807.51` avg sold value/buyer, `687` office purchases.
2. **Cluster 1 — High-Value Residential Buyers** (`728` buyers, `36.4%`): `3.63` avg purchases, `\$1,496,308.21` avg sold value/buyer, `\$416,269.71` avg unit price, `1,366.98 sqft` avg area.
3. **Cluster 2 — High-Frequency Multi-Property Investors** (`48` buyers, `2.4%`): `7.38` avg purchases, `\$2,438,581.09` avg sold value/buyer, `31.25%` loan rate, `3.50` avg satisfaction.
4. **Cluster 3 — Standard Apartment Buyers** (`664` buyers, `33.2%`): `3.48` avg purchases, `\$1,046,889.29` avg sold value/buyer, `2,306` apartments vs `3` offices.
- Saved to: `reports/cluster_profiles.csv`, `reports/cluster_profiles.json`, `reports/segment_interpretation_report.md`

## G. Model Validation
- Persisted artifacts (`models/kmeans_model.pkl`, `models/preprocessing_pipeline.pkl`, `models/model_metadata.json`) verified.
- Predictions are reproducible across repeated calls; unknown categories and `NaN` numeric values are handled without error.
- Saved to: `reports/model_artifact_validation.json`

## H. Test Results
- `python -m pytest -v`: **4 passed, 0 failed, 0 skipped** (`3.70s`).

## I. Dashboard Validation
- `python -m py_compile` passed for `dashboard/app.py`, all 4 pages, and `dashboard/components/filters.py`.
- `streamlit run dashboard/app.py --server.headless true --server.port 8501` returned HTTP `200`.
- Interactive browser UI clicking across all 4 pages and sidebar filters was not automated and remains manually testable.

## J. Documentation
- `README.md` and `research/research_paper.md` updated with actual metrics and Windows execution instructions.

## K. Limitations
- Modest Silhouette Score (`0.1203`) due to 84-dimensional one-hot encoded feature space.
- No income/net worth columns in raw data; financial metrics reflect observed transaction spend only.

## L. Final Execution Instructions
```powershell
python -m src.train_pipeline
python -m pytest -v
streamlit run dashboard/app.py
```
