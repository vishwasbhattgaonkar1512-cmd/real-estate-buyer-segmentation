"""Main Streamlit entry point for Real Estate Buyer Segmentation & Investment Profiling."""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.components.data_access import (
    load_cluster_profiles,
    load_saved_models,
    load_segmented_data,
)
from dashboard.components.filters import render_global_filters
from dashboard.components.metrics import render_kpi_row
from src.clustering import predict_kmeans
from src.preprocessing import transform_new_data

st.set_page_config(
    page_title="Parcl AI | Real Estate Buyer Intelligence",
    page_icon="🏢",
    layout="wide",
)

st.title("🏢 Real Estate Buyer Segmentation & Investment Profiling")
st.caption("Unified Mentor & Parcl Co. Limited — AI-Powered Market Intelligence Platform")

df = load_segmented_data()
if df.empty:
    st.warning(
        "Processed dataset not found. Please place `clients.csv` and `properties.csv` in `data/raw/` "
        "and run `python -m src.train_pipeline`."
    )
    st.stop()

filtered_df = render_global_filters(df)
if filtered_df.empty:
    st.info("No customers match the selected filters. Please adjust or reset filters.")
    st.stop()

render_kpi_row(filtered_df)

st.divider()
st.subheader("Executive Segment Summary")
profiles = load_cluster_profiles()
if not profiles.empty:
    st.dataframe(
        profiles[
            [
                "cluster",
                "segment_name",
                "size",
                "customer_pct",
                "avg_age",
                "dominant_client_type",
                "dominant_acquisition_purpose",
                "loan_applied_pct",
                "avg_satisfaction",
                "avg_purchase_count",
                "total_sold_value",
            ]
        ],
        use_container_width=True,
    )

st.divider()
st.subheader("Dynamic Customer Segmentation (Predict New Customers)")
st.write(
    "Upload raw **`clients.csv`** (required) and **`properties.csv`** (optional) — or a pre-engineered buyer feature CSV — "
    "to generate customer-level features and assign buyer segments using the saved preprocessing pipeline and trained K-Means model."
)

col_u1, col_u2 = st.columns(2)
with col_u1:
    uploaded_clients = st.file_uploader("Upload Raw Clients CSV (clients.csv)", type=["csv"], key="upload_clients")
with col_u2:
    uploaded_props = st.file_uploader("Upload Raw Properties CSV (properties.csv, optional)", type=["csv"], key="upload_props")

if uploaded_clients is not None:
    try:
        from src.feature_engineering import prepare_new_buyer_features

        raw_clients_df = pd.read_csv(uploaded_clients)
        raw_props_df = pd.read_csv(uploaded_props) if uploaded_props is not None else None

        with st.expander("Detected Uploaded Columns", expanded=False):
            st.write("**Clients columns:**", list(raw_clients_df.columns))
            if raw_props_df is not None:
                st.write("**Properties columns:**", list(raw_props_df.columns))

        engineered_df = prepare_new_buyer_features(raw_clients_df, raw_props_df)
        with st.expander("Generated Feature Columns", expanded=False):
            st.write(f"**Total columns ({len(engineered_df.columns)}):**", list(engineered_df.columns))

        from src.profiling import CANONICAL_SEGMENT_NAMES

        preprocessor, kmeans, _ = load_saved_models()
        X_new = transform_new_data(engineered_df, preprocessor)
        preds = predict_kmeans(kmeans, X_new)
        engineered_df["predicted_cluster"] = preds
        engineered_df["predicted_segment"] = engineered_df["predicted_cluster"].map(CANONICAL_SEGMENT_NAMES)
        st.success(f"Segmented {len(engineered_df):,} new customer records using saved training artifacts.")
        st.dataframe(engineered_df.head(50), use_container_width=True)
        csv_bytes = engineered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Segmented Customers CSV",
            data=csv_bytes,
            file_name="predicted_buyer_segments.csv",
            mime="text/csv",
        )
    except ValueError as exc:
        st.error(f"Validation error: {exc}")
    except Exception as exc:
        st.error(f"Could not segment uploaded file: {exc}")
