"""Reusable sidebar filters for the Streamlit dashboard."""

import pandas as pd
import streamlit as st


def render_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render Country, Region, Acquisition Purpose, and Client Type filters with Reset."""
    from src.profiling import CANONICAL_SEGMENT_NAMES

    if "cluster" in df.columns:
        df = df.copy()
        df["segment_name"] = df["cluster"].map(CANONICAL_SEGMENT_NAMES)

    st.sidebar.header("Global Filters")

    if st.sidebar.button("Reset Filters", use_container_width=True):
        for key in ["filter_country", "filter_region", "filter_purpose", "filter_client_type"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    countries = sorted(df["country"].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "Country", options=countries, default=[], key="filter_country"
    )

    region_df = df[df["country"].isin(selected_countries)] if selected_countries else df
    regions = sorted(region_df["region"].dropna().unique().tolist())
    selected_regions = st.sidebar.multiselect(
        "Region", options=regions, default=[], key="filter_region"
    )

    purposes = sorted(df["acquisition_purpose"].dropna().unique().tolist())
    selected_purposes = st.sidebar.multiselect(
        "Acquisition Purpose", options=purposes, default=[], key="filter_purpose"
    )

    client_types = sorted(df["client_type"].dropna().unique().tolist())
    selected_types = st.sidebar.multiselect(
        "Client Type", options=client_types, default=[], key="filter_client_type"
    )

    filtered = df.copy()
    if selected_countries:
        filtered = filtered[filtered["country"].isin(selected_countries)]
    if selected_regions:
        filtered = filtered[filtered["region"].isin(selected_regions)]
    if selected_purposes:
        filtered = filtered[filtered["acquisition_purpose"].isin(selected_purposes)]
    if selected_types:
        filtered = filtered[filtered["client_type"].isin(selected_types)]

    st.sidebar.caption(f"Showing {len(filtered):,} of {len(df):,} customers")
    return filtered
