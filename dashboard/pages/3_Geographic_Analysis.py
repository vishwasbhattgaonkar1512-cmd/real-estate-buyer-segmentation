"""Page 3: Geographic Buyer Analysis."""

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
from src.visualizations import PALETTE, plot_country_choropleth

st.set_page_config(page_title="Geographic Buyer Analysis", page_icon="🌍", layout="wide")
st.title("🌍 Geographic Buyer Analysis")

df = load_segmented_data()
if df.empty:
    st.warning("Processed data not found. Run `python -m src.train_pipeline` first.")
    st.stop()

filtered = render_global_filters(df)
if filtered.empty:
    st.info("No customers match the selected filters.")
    st.stop()

render_kpi_row(filtered)

st.plotly_chart(plot_country_choropleth(filtered), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    country_seg = (
        filtered.groupby(["country", "segment_name"], as_index=False)["client_id"]
        .nunique()
        .rename(columns={"client_id": "customer_count"})
    )
    fig_c = px.bar(
        country_seg,
        x="country",
        y="customer_count",
        color="segment_name",
        color_discrete_sequence=PALETTE,
        title="Buyer Segments by Country",
        labels={"customer_count": "Unique Buyers"},
    )
    st.plotly_chart(fig_c, use_container_width=True)
with col2:
    top_regions = (
        filtered.groupby(["region", "acquisition_purpose"], as_index=False)["client_id"]
        .nunique()
        .rename(columns={"client_id": "customer_count"})
        .sort_values("customer_count", ascending=False)
        .head(25)
    )
    fig_r = px.bar(
        top_regions,
        x="region",
        y="customer_count",
        color="acquisition_purpose",
        color_discrete_sequence=PALETTE,
        title="Top Regions by Acquisition Purpose",
        labels={"customer_count": "Unique Buyers"},
    )
    st.plotly_chart(fig_r, use_container_width=True)
