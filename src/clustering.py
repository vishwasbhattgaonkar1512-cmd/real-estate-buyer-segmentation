"""Unsupervised clustering models: K-Means and Hierarchical Agglomerative Clustering."""

from pathlib import Path
from typing import Tuple
import joblib
import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans


def train_kmeans(
    X: np.ndarray, n_clusters: int = 4, random_state: int = 42, n_init: int = 10
) -> Tuple[KMeans, np.ndarray]:
    """Train K-Means clustering model with reproducible random state."""
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(X)
    return model, labels


def predict_kmeans(model: KMeans, X: np.ndarray) -> np.ndarray:
    """Assign clusters to new data using a fitted K-Means model."""
    return model.predict(X)


def get_cluster_centroids(model: KMeans) -> np.ndarray:
    """Return cluster centroids from a fitted K-Means model."""
    return model.cluster_centers_


def save_kmeans(model: KMeans, filepath: Path | str) -> None:
    """Persist trained K-Means model to disk."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)


def load_kmeans(filepath: Path | str) -> KMeans:
    """Load trained K-Means model from disk."""
    return joblib.load(filepath)


def train_hierarchical(
    X: np.ndarray,
    n_clusters: int = 4,
    metric: str = "euclidean",
    linkage_method: str = "ward",
) -> Tuple[AgglomerativeClustering, np.ndarray]:
    """Train Agglomerative Hierarchical Clustering model."""
    model = AgglomerativeClustering(
        n_clusters=n_clusters, metric=metric, linkage=linkage_method
    )
    labels = model.fit_predict(X)
    return model, labels


def compute_linkage_matrix(
    X: np.ndarray, method: str = "ward", metric: str = "euclidean", max_samples: int = 500
) -> np.ndarray:
    """Compute hierarchical linkage matrix (subsampled if dataset exceeds max_samples)."""
    if len(X) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X
    return linkage(X_sample, method=method, metric=metric)
