"""Page 4: Segment Insights Panel."""

import sys
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.components.data_access import load_evaluation_metrics, load_segmented_data
from dashboard.components.filters import render_global_filters
from src.profiling import generate_recommendations, profile_clusters
from src.visualizations import plot_elbow_curve, plot_silhouette_curve

st.set_page_config(page_title="Segment Insights Panel", page_icon="🔍", layout="wide")
st.title("🔍 Segment Insights Panel")

df = load_segmented_data()
if df.empty:
    st.warning("Processed data not found. Run `python -m src.train_pipeline` first.")
    st.stop()

filtered = render_global_filters(df)
if filtered.empty:
    st.info("No customers match the selected filters.")
    st.stop()

profiles = profile_clusters(filtered, cluster_col="cluster")
segment_options = profiles["segment_name"].tolist()
selected_segment = st.selectbox("Select a Buyer Segment", options=segment_options)

row = profiles[profiles["segment_name"] == selected_segment].iloc[0].to_dict()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cluster Size", f"{row['size']:,} ({row['customer_pct']}%)")
c2.metric("Average Age", f"{row['avg_age']} yrs")
c3.metric("Loan Applied %", f"{row['loan_applied_pct']}%")
c4.metric("Avg Satisfaction", f"{row['avg_satisfaction']} / 5.0")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Dominant Client Type", str(row["dominant_client_type"]))
c6.metric("Dominant Purpose", str(row["dominant_acquisition_purpose"]))
c7.metric("Avg Purchases", f"{row['avg_purchase_count']}")
c8.metric("Avg Sold Value", f"\${row['avg_sold_value']:,.0f}")

st.markdown(f"**Top Countries:** {row['top_countries']}")
st.markdown(f"**Top Regions:** {row['top_regions']}")

st.subheader("Business Recommendations")
for rec in generate_recommendations(row):
    st.markdown(f"- {rec}")

eval_df = load_evaluation_metrics()
if not eval_df.empty:
    st.divider()
    st.subheader("Model Evaluation (Elbow & Silhouette)")
    ec1, ec2 = st.columns(2)
    with ec1:
        st.plotly_chart(plot_elbow_curve(eval_df), use_container_width=True)
    with ec2:
        st.plotly_chart(plot_silhouette_curve(eval_df), use_container_width=True)
