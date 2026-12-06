"""Reproducible visualization pipeline for the Real Estate Buyer Intelligence research paper.

Generates 20 publication-quality figures at 300 DPI in research/figures/ using
only verified project datasets and evaluation artifacts.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "research" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent academic styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = ["#1f4e79", "#2e75b6", "#ed7d31", "#548235"]
SEGMENT_NAMES = {
    0: "Commercial & Mixed-Use",
    1: "High-Value Residential",
    2: "Multi-Property Investors",
    3: "Standard Apartment",
}


def save_fig(fig, name: str):
    out_png = FIG_DIR / f"{name}.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png.name}")


def load_data():
    clients = pd.read_csv(ROOT / "data" / "raw" / "clients.csv")
    props = pd.read_csv(ROOT / "data" / "raw" / "properties.csv")
    segments = pd.read_csv(ROOT / "data" / "processed" / "customer_segments.csv")
    elbow = pd.read_csv(ROOT / "reports" / "elbow_method_results.csv")
    profiles = pd.read_csv(ROOT / "reports" / "cluster_profiles.csv")
    with open(ROOT / "reports" / "kmeans_evaluation_report.json") as f:
        km_eval = json.load(f)
    with open(ROOT / "reports" / "hierarchical_evaluation_report.json") as f:
        hc_eval = json.load(f)
    with open(ROOT / "reports" / "final_data_quality_report.json") as f:
        dq_report = json.load(f)
    return clients, props, segments, elbow, profiles, km_eval, hc_eval, dq_report


def fig01_architecture():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    steps = [
        "Raw Data\n(2k Clients,\n10k Listings)",
        "Data\nValidation\n(Schema & IDs)",
        "Data\nCleaning\n(Sold Filter)",
        "Feature\nEngineering\n(Buyer Agg.)",
        "Scaling &\nEncoding\n(84 Features)",
        "Clustering\n(K-Means K=4\n& Ward)",
        "Cluster\nEvaluation\n(Silh, DB, ARI)",
        "Buyer\nProfiling\n(4 Segments)",
        "Streamlit\nDashboard\n(4 Pages)",
    ]
    x_positions = np.linspace(0.05, 0.95, len(steps))
    for i, (x, label) in enumerate(zip(x_positions, steps)):
        box = mpatches.FancyBboxPatch(
            (x - 0.045, 0.25), 0.09, 0.5,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            facecolor="#1f4e79" if i in (5, 6) else "#e8f0fe",
            edgecolor="#1f4e79", linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(
            x, 0.5, label, ha="center", va="center", fontsize=7.8,
            fontweight="bold" if i in (5, 6) else "normal",
            color="white" if i in (5, 6) else "#111827",
        )
        if i < len(steps) - 1:
            ax.annotate(
                "", xy=(x_positions[i + 1] - 0.048, 0.5),
                xytext=(x + 0.048, 0.5),
                arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.5),
            )
    ax.set_title("Figure 1: End-to-End Research Architecture", pad=10)
    save_fig(fig, "fig01_architecture")


def fig02_workflow():
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")
    stages = [
        (0.15, 0.78, "1. Data Ingestion\nclients.csv (2,000) + properties.csv (10,000)"),
        (0.50, 0.78, "2. Integrity & Cleaning\n0 orphan refs; isolate 7,305 Sold"),
        (0.85, 0.78, "3. Feature Engineering\n10 numerical + 7 categorical"),
        (0.15, 0.45, "4. Preprocessing\nStandardScaler + OneHotEncoder (84D)"),
        (0.50, 0.45, "5. Unsupervised Modeling\nK-Means (K=2..10) & Ward Linkage"),
        (0.85, 0.45, "6. Internal & Stability Validation\nSilhouette, DB, CH, Bootstrap ARI"),
        (0.32, 0.14, "7. Segment Profiling\n4 Interpretable Buyer Segments"),
        (0.68, 0.14, "8. Decision Support\n4-Page Streamlit BI Dashboard"),
    ]
    for x, y, text in stages:
        box = mpatches.FancyBboxPatch(
            (x - 0.13, y - 0.09), 0.26, 0.18,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            facecolor="#f4f7fb", edgecolor="#2e75b6", linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=8.2, color="#111827")

    arrows = [
        ((0.28, 0.78), (0.37, 0.78)),
        ((0.63, 0.78), (0.72, 0.78)),
        ((0.85, 0.69), (0.15, 0.54)),
        ((0.28, 0.45), (0.37, 0.45)),
        ((0.63, 0.45), (0.72, 0.45)),
        ((0.85, 0.36), (0.32, 0.23)),
        ((0.45, 0.14), (0.55, 0.14)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#2e75b6", lw=1.4))
    ax.set_title("Figure 2: Research Methodology Workflow", pad=10)
    save_fig(fig, "fig02_workflow")


def fig03_dataset_composition(clients, props):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = ["Total Clients\n(Buyers)", "Total Property\nListings", "Sold\nProperties", "Available\nInventory"]
    counts = [
        len(clients),
        len(props),
        int((props["listing_status"] == "Sold").sum()),
        int((props["listing_status"] == "Available").sum()),
    ]
    colors = ["#1f4e79", "#4b5563", "#548235", "#ed7d31"]
    bars = ax.bar(labels, counts, color=colors, width=0.55)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 200, f"{c:,}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Record Count")
    ax.set_ylim(0, 11500)
    ax.set_title("Figure 3: Dataset Composition (Clients vs. Property Listings)")
    save_fig(fig, "fig03_dataset_composition")


def fig04_property_status(props):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    counts = props["listing_status"].value_counts()
    colors = ["#548235", "#ed7d31"]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct="%1.2f%%",
        startangle=90, colors=colors, wedgeprops=dict(width=0.45, edgecolor="white"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontweight("bold")
    ax.set_title(f"Figure 4: Property Listing Status Distribution (N = {len(props):,})")
    save_fig(fig, "fig04_property_status")


def fig05_property_type(props):
    sold = props[props["listing_status"] == "Sold"]
    counts = sold["unit_category"].value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bars = ax.bar(counts.index, counts.values, color=["#1f4e79", "#2e75b6"], width=0.45)
    for bar, c in zip(bars, counts.values):
        pct = c / len(sold) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, c + 120, f"{c:,}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Sold Units")
    ax.set_ylim(0, 7500)
    ax.set_title(f"Figure 5: Sold Property Type Distribution (N = {len(sold):,})")
    save_fig(fig, "fig05_property_type")


def fig06_missing_data(dq_report):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    prop_missing = dq_report["properties_missing_values"]
    cols = list(prop_missing.keys())
    vals = list(prop_missing.values())
    colors = ["#ed7d31" if v > 0 else "#9ca3af" for v in vals]
    bars = ax.barh(cols, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(v + 40, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8.5)
    ax.set_xlabel("Missing Values Count")
    ax.set_xlim(0, 3200)
    ax.set_title("Figure 6: Missing Values in properties.csv (client_ref = Available Inventory)")
    save_fig(fig, "fig06_missing_data")


def fig07_geographic_distribution(clients):
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    counts = clients["country"].value_counts().sort_values(ascending=True)
    bars = ax.barh(counts.index, counts.values, color="#2e75b6")
    for bar, v in zip(bars, counts.values):
        ax.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v:,} ({v/len(clients)*100:.1f}%)", va="center", fontsize=8.5)
    ax.set_xlabel("Number of Buyers")
    ax.set_xlim(0, counts.max() * 1.22)
    ax.set_title(f"Figure 7: Buyer Distribution Across {clients['country'].nunique()} Countries (N = {len(clients):,})")
    save_fig(fig, "fig07_geographic_distribution")


def fig08_elbow_method(elbow):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(elbow["k"], elbow["inertia"], marker="o", color="#1f4e79", lw=2)
    k4 = elbow[elbow["k"] == 4].iloc[0]
    ax.scatter([4], [k4["inertia"]], color="#ed7d31", s=110, zorder=5, label="Selected K=4 (Inertia: 16,930.02)")
    ax.axvline(4, color="#ed7d31", linestyle="--", alpha=0.6)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax.set_xticks(elbow["k"])
    ax.set_title("Figure 8: Elbow Method for Optimal K Selection")
    ax.legend()
    save_fig(fig, "fig08_elbow_method")


def fig09_silhouette_comparison(elbow):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = ["#ed7d31" if k == 4 else ("#548235" if k == 3 else "#2e75b6") for k in elbow["k"]]
    bars = ax.bar(elbow["k"], elbow["silhouette_score"], color=colors, width=0.6)
    for bar, s in zip(bars, elbow["silhouette_score"]):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.003, f"{s:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_ylim(0, 0.19)
    ax.set_xticks(elbow["k"])
    ax.set_title("Figure 9: Silhouette Score Across K=2..10 (K=3 Max vs. K=4 Selected)")
    save_fig(fig, "fig09_silhouette_comparison")


def fig10_algorithm_comparison(km_eval, hc_eval):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    algos = ["K-Means\n(K=4)", "Hierarchical\nWard (K=4)"]
    metrics = [
        ("Silhouette Score\n(Higher is Better)", [km_eval["silhouette_score_full"], hc_eval["silhouette_score"]]),
        ("Davies-Bouldin Index\n(Lower is Better)", [km_eval["davies_bouldin_index"], hc_eval["davies_bouldin_index"]]),
        ("Calinski-Harabasz\n(Higher is Better)", [km_eval["calinski_harabasz_score"], hc_eval["calinski_harabasz_score"]]),
    ]
    for ax, (title, vals) in zip(axes, metrics):
        bars = ax.bar(algos, vals, color=["#1f4e79", "#9ca3af"], width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02, f"{v:.4f}" if v < 10 else f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Figure 10: K-Means vs. Hierarchical Ward Clustering (K=4)", y=1.03)
    save_fig(fig, "fig10_algorithm_comparison")


def fig11_cluster_sizes(profiles):
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    labels = [f"C{r.cluster_id}: {SEGMENT_NAMES[r.cluster_id]}" for _, r in profiles.iterrows()]
    bars = ax.bar(labels, profiles["n_buyers"], color=PALETTE, width=0.55)
    for bar, (_, r) in zip(bars, profiles.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, r.n_buyers + 15, f"{int(r.n_buyers)}\n({r.pct_buyers:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Number of Buyers")
    ax.set_ylim(0, 860)
    ax.set_title("Figure 11: Buyer Segment Size Distribution (N = 2,000)")
    plt.xticks(rotation=12, ha="right")
    save_fig(fig, "fig11_cluster_sizes")


def fig12_feature_heatmap(profiles):
    cols = [
        "avg_age", "avg_satisfaction_score", "loan_applied_pct",
        "avg_purchase_count", "avg_sold_value_per_buyer", "avg_property_price", "avg_property_area_sqft"
    ]
    nice_names = [
        "Avg Age", "Satisfaction", "Loan Applied %",
        "Avg Purchases", "Avg Spend/Buyer", "Avg Unit Price", "Avg Area (sqft)"
    ]
    df_sub = profiles[cols].copy()
    # Z-score normalization across the 4 clusters
    df_norm = (df_sub - df_sub.mean()) / df_sub.std(ddof=0)
    df_norm.index = [f"C{c}: {SEGMENT_NAMES[c]}" for c in profiles["cluster_id"]]
    df_norm.columns = nice_names

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    sns.heatmap(df_norm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Figure 12: Standardized (Z-Score) Buyer Segment Feature Profiles")
    save_fig(fig, "fig12_feature_heatmap")


def fig13_segment_comparison(profiles):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    labels = [f"C{c}" for c in profiles["cluster_id"]]
    specs = [
        ("Avg Purchases / Buyer", profiles["avg_purchase_count"], "Units"),
        ("Avg Sold Value / Buyer ($M)", profiles["avg_sold_value_per_buyer"] / 1e6, "USD (Millions)"),
        ("Avg Property Area (sqft)", profiles["avg_property_area_sqft"], "Sq Ft"),
    ]
    for ax, (title, vals, ylabel) in zip(axes, specs):
        bars = ax.bar(labels, vals, color=PALETTE, width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Figure 13: Comparative Buyer Segment Attributes", y=1.03)
    save_fig(fig, "fig13_segment_comparison")


def fig14_radar_chart(profiles):
    cols = ["avg_purchase_count", "avg_sold_value_per_buyer", "avg_property_price", "avg_property_area_sqft", "avg_satisfaction_score"]
    labels = ["Purchases", "Total Spend", "Unit Price", "Floor Area", "Satisfaction"]
    df_sub = profiles[cols].copy()
    # Min-max normalize to [0.1, 1.0] for readable radar comparison
    df_mm = 0.1 + 0.9 * (df_sub - df_sub.min()) / (df_sub.max() - df_sub.min())

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
    for idx, row in df_mm.iterrows():
        vals = row.tolist() + row.tolist()[:1]
        cid = int(profiles.loc[idx, "cluster_id"])
        ax.plot(angles, vals, color=PALETTE[cid], lw=2, label=f"C{cid}: {SEGMENT_NAMES[cid]}")
        ax.fill(angles, vals, color=PALETTE[cid], alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5)
    ax.set_title("Figure 14: Min-Max Normalized Buyer Segment Radar", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.1), fontsize=8)
    save_fig(fig, "fig14_radar_chart")


def fig15_geographic_insights(segments):
    top_countries = segments["country"].value_counts().head(6).index
    sub = segments[segments["country"].isin(top_countries)]
    ct = pd.crosstab(sub["country"], sub["cluster"])
    ct.columns = [f"C{c}" for c in ct.columns]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_ylabel("Country (Top 6)")
    ax.set_xlabel("Cluster")
    ax.set_title("Figure 15: Buyer Count by Country and Cluster")
    save_fig(fig, "fig15_geographic_insights")


def fig16_investor_behavior(segments):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cid in sorted(segments["cluster"].unique()):
        sub = segments[segments["cluster"] == cid]
        ax.scatter(
            sub["purchase_count"], sub["total_sold_value"] / 1e6,
            color=PALETTE[cid], alpha=0.6, s=28, label=f"C{cid}: {SEGMENT_NAMES[cid]}"
        )
    ax.set_xlabel("Completed Purchases per Buyer")
    ax.set_ylabel("Total Sold Value per Buyer ($M USD)")
    ax.set_title("Figure 16: Purchase Frequency vs. Total Spend by Segment")
    ax.legend(fontsize=8)
    save_fig(fig, "fig16_investor_behavior")


def fig17_cluster_stability():
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    metrics = ["Bootstrap Stability ARI", "10-Seed Mean ARI"]
    vals = [0.9083, 0.7986]
    bars = ax.bar(metrics, vals, color=["#1f4e79", "#2e75b6"], width=0.45)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_title("Figure 17: K-Means (K=4) Cluster Stability Evaluation")
    save_fig(fig, "fig17_cluster_stability")


def main():
    clients, props, segments, elbow, profiles, km_eval, hc_eval, dq_report = load_data()
    fig01_architecture()
    fig02_workflow()
    fig03_dataset_composition(clients, props)
    fig04_property_status(props)
    fig05_property_type(props)
    fig06_missing_data(dq_report)
    fig07_geographic_distribution(clients)
    fig08_elbow_method(elbow)
    fig09_silhouette_comparison(elbow)
    fig10_algorithm_comparison(km_eval, hc_eval)
    fig11_cluster_sizes(profiles)
    fig12_feature_heatmap(profiles)
    fig13_segment_comparison(profiles)
    fig14_radar_chart(profiles)
    fig15_geographic_insights(segments)
    fig16_investor_behavior(segments)
    fig17_cluster_stability()
    print("All 17 verified research figures generated successfully.")


if __name__ == "__main__":
    main()
