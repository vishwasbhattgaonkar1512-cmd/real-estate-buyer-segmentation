"""Cluster evaluation: Elbow Method, Silhouette Score, and Stability Analysis."""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score


def evaluate_kmeans_range(
    X: np.ndarray, k_range: range = range(2, 11), random_state: int = 42
) -> pd.DataFrame:
    """Evaluate K-Means across a range of K using Inertia (Elbow) and Silhouette Score."""
    results: List[Dict[str, Any]] = []
    for k in k_range:
        if k >= len(X):
            break
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else 0.0
        results.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(results)


def compute_silhouette_details(X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Compute overall and per-sample silhouette scores."""
    overall = float(silhouette_score(X, labels))
    samples = silhouette_samples(X, labels)
    return {"overall_score": round(overall, 4), "sample_scores": samples}


def evaluate_cluster_stability(
    X: np.ndarray, n_clusters: int = 4, seeds: List[int] | None = None
) -> float:
    """Measure K-Means cluster stability across random seeds using Adjusted Rand Index."""
    if seeds is None:
        seeds = [42, 0, 123, 456, 789]
    base_labels = KMeans(n_clusters=n_clusters, random_state=seeds[0], n_init=10).fit_predict(X)
    ari_scores = []
    for seed in seeds[1:]:
        other_labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(X)
        ari_scores.append(adjusted_rand_score(base_labels, other_labels))
    return round(float(np.mean(ari_scores)), 4) if ari_scores else 1.0
