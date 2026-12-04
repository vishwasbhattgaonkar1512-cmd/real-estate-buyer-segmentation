"""End-to-end training pipeline for Real Estate Buyer Segmentation & Investment Profiling."""

import json
from pathlib import Path
from typing import Any, Dict

from src.clustering import compute_linkage_matrix, save_kmeans, train_hierarchical, train_kmeans
from src.data_cleaning import run_cleaning_pipeline
from src.data_loader import load_datasets
from src.evaluation import evaluate_cluster_stability, evaluate_kmeans_range
from src.feature_engineering import build_customer_property_features
from src.preprocessing import fit_transform_features, save_preprocessor
from src.profiling import profile_clusters


def run_full_training(
    base_dir: Path | str | None = None,
    n_clusters: int = 4,
    scaler_type: str = "standard",
) -> Dict[str, Any]:
    """Execute full ML pipeline: load -> clean -> engineer -> preprocess -> cluster -> evaluate -> save."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_clients, raw_properties = load_datasets(base_dir=root)
    clean_clients, clean_properties, dq_report = run_cleaning_pipeline(
        raw_clients, raw_properties, output_dir=data_dir
    )

    customer_df = build_customer_property_features(clean_clients, clean_properties)
    X, preprocessor, feature_names = fit_transform_features(
        customer_df, scaler_type=scaler_type
    )

    eval_df = evaluate_kmeans_range(X, k_range=range(2, 11), random_state=42)
    kmeans_model, kmeans_labels = train_kmeans(X, n_clusters=n_clusters, random_state=42)
    _, hier_labels = train_hierarchical(X, n_clusters=n_clusters)
    _ = compute_linkage_matrix(X, max_samples=500)
    stability_ari = evaluate_cluster_stability(X, n_clusters=n_clusters)

    customer_df["cluster"] = kmeans_labels
    customer_df["hierarchical_cluster"] = hier_labels

    profiles_df = profile_clusters(customer_df, cluster_col="cluster")
    label_map = dict(zip(profiles_df["cluster"], profiles_df["segment_name"]))
    customer_df["segment_name"] = customer_df["cluster"].map(label_map)

    customer_df.to_csv(data_dir / "processed" / "customer_segments.csv", index=False)
    profiles_df.to_csv(data_dir / "processed" / "cluster_profiles.csv", index=False)
    eval_df.to_csv(data_dir / "reports" / "cluster_evaluation.csv", index=False)

    save_preprocessor(preprocessor, models_dir / "preprocessing_pipeline.pkl")
    save_kmeans(kmeans_model, models_dir / "kmeans_model.pkl")

    metadata = {
        "n_clusters": n_clusters,
        "scaler_type": scaler_type,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "stability_ari": stability_ari,
        "data_quality_summary": dq_report["relationships"],
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = run_full_training()
    print("Training complete:", json.dumps(meta, indent=2))
