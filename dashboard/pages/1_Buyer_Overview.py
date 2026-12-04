"""Page 1: Buyer Segmentation Overview."""

import sys
from pathlib import Path
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.components.data_access import load_segmented_data
from dashboard.components.filters import render_global_filters
from dashboard.components.metrics import render_kpi_row
from src.visualizations import PALETTE, plot_cluster_distribution

st.set_page_config(page_title="Buyer Segmentation Overview", page_icon="📊", layout="wide")
st.title("📊 Buyer Segmentation Overview")

df = load_segmented_data()
if df.empty:
    st.warning("Processed data not found. Run `python -m src.train_pipeline` first.")
    st.stop()

filtered = render_global_filters(df)
if filtered.empty:
    st.info("No customers match the selected filters.")
    st.stop()

render_kpi_row(filtered)

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(plot_cluster_distribution(filtered, "segment_name"), use_container_width=True)
with col2:
    pct_df = filtered["segment_name"].value_counts(normalize=True).mul(100).reset_index()
    pct_df.columns = ["segment_name", "percentage"]
    fig_pie = px.pie(
        pct_df,
        names="segment_name",
        values="percentage",
        color_discrete_sequence=PALETTE,
        title="Customer Percentage by Segment",
        hole=0.4,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig_age = px.histogram(
        filtered,
        x="age",
        color="segment_name",
        nbins=25,
        barmode="overlay",
        color_discrete_sequence=PALETTE,
        title="Age Distribution by Segment",
    )
    st.plotly_chart(fig_age, use_container_width=True)
with col4:
    fig_purpose = px.histogram(
        filtered,
        x="client_type",
        color="acquisition_purpose",
        barmode="group",
        color_discrete_sequence=PALETTE,
        title="Client Type vs. Acquisition Purpose",
    )
    st.plotly_chart(fig_purpose, use_container_width=True)
