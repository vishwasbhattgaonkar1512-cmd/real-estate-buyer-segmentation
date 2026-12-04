"""KPI metric card helpers for the Streamlit dashboard."""

import pandas as pd
import streamlit as st


def render_kpi_row(df: pd.DataFrame) -> None:
    """Render top-level KPI cards from filtered customer data."""
    col1, col2, col3, col4 = st.columns(4)
    total_customers = len(df)
    n_segments = df["cluster"].nunique() if "cluster" in df.columns else 0
    total_value = df["total_sold_value"].sum() if "total_sold_value" in df.columns else 0.0
    avg_sat = df["satisfaction_score"].mean() if total_customers > 0 else 0.0

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Active Segments", f"{n_segments}")
    col3.metric("Total Sold Value", f"\${total_value:,.0f}")
    col4.metric("Avg Satisfaction", f"{avg_sat:.2f} / 5.0")
