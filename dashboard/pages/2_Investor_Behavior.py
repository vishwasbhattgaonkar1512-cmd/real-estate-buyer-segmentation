"""Page 2: Investor Behavior Dashboard."""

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
from src.visualizations import PALETTE

st.set_page_config(page_title="Investor Behavior Dashboard", page_icon="💼", layout="wide")
st.title("💼 Investor Behavior Dashboard")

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
    fig_inv = px.histogram(
        filtered,
        x="segment_name",
        color="acquisition_purpose",
        barmode="group",
        color_discrete_sequence=PALETTE,
        title="Investment vs. Home Purpose by Segment",
    )
    st.plotly_chart(fig_inv, use_container_width=True)
with col2:
    fig_loan = px.histogram(
        filtered,
        x="segment_name",
        color="loan_applied",
        barmode="group",
        color_discrete_sequence=PALETTE,
        title="Loan Application Behavior by Segment",
    )
    st.plotly_chart(fig_loan, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    fig_sat = px.box(
        filtered,
        x="segment_name",
        y="satisfaction_score",
        color="segment_name",
        color_discrete_sequence=PALETTE,
        title="Customer Satisfaction Score by Segment",
    )
    st.plotly_chart(fig_sat, use_container_width=True)
with col4:
    fig_ref = px.histogram(
        filtered,
        x="referral_channel",
        color="segment_name",
        barmode="group",
        color_discrete_sequence=PALETTE,
        title="Referral Channel Performance",
    )
    st.plotly_chart(fig_ref, use_container_width=True)

st.plotly_chart(
    px.scatter(
        filtered,
        x="purchase_count",
        y="total_sold_value",
        color="segment_name",
        size="total_sold_area",
        hover_data=["client_id", "country", "client_type"],
        color_discrete_sequence=PALETTE,
        title="Customer Purchase Count vs. Total Sold Property Value",
    ),
    use_container_width=True,
)
