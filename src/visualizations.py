"""Reusable Plotly visualization helpers for Real Estate Buyer Intelligence."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = ["#1E3A8A", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#059669"]


def plot_cluster_distribution(df: pd.DataFrame, cluster_col: str = "segment_label") -> go.Figure:
    counts = df[cluster_col].value_counts().reset_index()
    counts.columns = [cluster_col, "count"]
    fig = px.bar(
        counts,
        x=cluster_col,
        y="count",
        color=cluster_col,
        color_discrete_sequence=PALETTE,
        title="Buyer Segment Distribution",
        text="count",
    )
    fig.update_layout(showlegend=False, xaxis_title="Segment", yaxis_title="Customers")
    return fig


def plot_elbow_curve(eval_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        eval_df,
        x="k",
        y="inertia",
        markers=True,
        title="Elbow Method: Inertia vs. Number of Clusters (K)",
    )
    fig.update_layout(xaxis_title="Number of Clusters (K)", yaxis_title="Inertia")
    return fig


def plot_silhouette_curve(eval_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        eval_df,
        x="k",
        y="silhouette_score",
        markers=True,
        title="Silhouette Score vs. Number of Clusters (K)",
    )
    fig.update_layout(xaxis_title="Number of Clusters (K)", yaxis_title="Silhouette Score")
    return fig


def plot_country_choropleth(df: pd.DataFrame) -> go.Figure:
    country_counts = df.groupby("country", as_index=False).agg(
        customers=("client_id", "nunique"),
        total_value=("total_sold_value", "sum"),
    )
    fig = px.choropleth(
        country_counts,
        locations="country",
        locationmode="country names",
        color="customers",
        hover_data=["total_value"],
        color_continuous_scale="Blues",
        title="Global Buyer Distribution by Country",
        template="plotly_dark",
    )
    fig.update_layout(
        geo=dict(
            bgcolor="rgba(0,0,0,0)",
            landcolor="#1e222d",
            lakecolor="#0e1117",
            subunitcolor="#444",
            showframe=False,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
