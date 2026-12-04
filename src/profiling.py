"""Dynamic buyer segment profiling, automated naming, and business recommendations."""

from typing import Any, Dict, List
import pandas as pd


CANONICAL_SEGMENT_NAMES: Dict[int, str] = {
    0: "Commercial & Mixed-Use Buyers",
    1: "High-Value Residential Buyers",
    2: "High-Frequency Multi-Property Investors",
    3: "Standard Apartment Buyers",
}


def assign_segment_name(profile: Dict[str, Any]) -> str:
    """Generate an explainable buyer segment name from actual cluster statistics."""
    cluster_id = profile.get("cluster")
    if cluster_id is not None and int(cluster_id) in CANONICAL_SEGMENT_NAMES:
        return CANONICAL_SEGMENT_NAMES[int(cluster_id)]

    client_type = profile["dominant_client_type"]
    purpose = profile["dominant_acquisition_purpose"]
    loan_pct = profile["loan_applied_pct"]
    avg_age = profile["avg_age"]
    avg_purchases = profile["avg_purchase_count"]

    if client_type == "Company":
        return "Corporate & Institutional Buyers"
    if purpose == "Investment" and avg_purchases >= 3.5:
        return "High-Volume Portfolio Investors"
    if purpose == "Investment":
        return "Individual Property Investors"
    if loan_pct >= 50 and avg_age < 45:
        return "Financed Younger Homebuyers"
    if loan_pct >= 50:
        return "Loan-Backed Homebuyers"
    return "Equity-Backed Homebuyers"


def generate_recommendations(profile: Dict[str, Any]) -> List[str]:
    """Generate data-driven business recommendations based on cluster characteristics."""
    recs: List[str] = []
    if profile["dominant_client_type"] == "Company":
        recs.append(
            "Offer bulk-unit commercial and residential packages with dedicated corporate account management."
        )
    if profile["dominant_acquisition_purpose"] == "Investment":
        recs.append(
            "Target with ROI-focused property portfolios, rental yield projections, and early-access off-plan launches."
        )
    else:
        recs.append(
            "Focus marketing on lifestyle amenities, neighborhood quality, and long-term residential livability."
        )

    if profile["loan_applied_pct"] >= 45:
        recs.append(
            "Partner with mortgage lenders to provide pre-approved financing and streamlined loan-application support."
        )
    else:
        recs.append(
            "Highlight cash-buyer incentives, flexible milestone payments, and fast-track closing."
        )

    if profile["avg_satisfaction"] < 3.0:
        recs.append(
            "Prioritize post-purchase customer success outreach to address satisfaction drivers."
        )
    else:
        recs.append(
            "Leverage high satisfaction through referral incentive programs."
        )
    return recs


def profile_clusters(
    df: pd.DataFrame, cluster_col: str = "cluster"
) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for each buyer cluster."""
    total_customers = len(df)
    profiles: List[Dict[str, Any]] = []

    for cluster_id, group in df.groupby(cluster_col):
        size = len(group)
        pct = round((size / total_customers) * 100, 2) if total_customers > 0 else 0.0
        dom_client = group["client_type"].mode().iloc[0] if not group["client_type"].mode().empty else "N/A"
        dom_purpose = (
            group["acquisition_purpose"].mode().iloc[0]
            if not group["acquisition_purpose"].mode().empty
            else "N/A"
        )
        loan_pct = round(float(group["loan_applied_binary"].mean() * 100), 2)
        top_countries = ", ".join(group["country"].value_counts().head(3).index.tolist())
        top_regions = ", ".join(group["region"].value_counts().head(3).index.tolist())

        prof: Dict[str, Any] = {
            "cluster": int(cluster_id),
            "size": int(size),
            "customer_pct": pct,
            "avg_age": round(float(group["age"].mean()), 1),
            "dominant_client_type": dom_client,
            "dominant_acquisition_purpose": dom_purpose,
            "loan_applied_pct": loan_pct,
            "avg_satisfaction": round(float(group["satisfaction_score"].mean()), 2),
            "avg_purchase_count": round(float(group["purchase_count"].mean()), 2),
            "avg_sold_value": round(float(group["avg_sold_value"].mean()), 2),
            "total_sold_value": round(float(group["total_sold_value"].sum()), 2),
            "avg_sold_area": round(float(group["avg_sold_area"].mean()), 2),
            "top_countries": top_countries,
            "top_regions": top_regions,
        }
        prof["segment_name"] = assign_segment_name(prof)
        prof["recommendations"] = " | ".join(generate_recommendations(prof))
        profiles.append(prof)

    return pd.DataFrame(profiles).sort_values("cluster").reset_index(drop=True)
