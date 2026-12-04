# Cluster Stability Report

- **Bootstrap Stability ARI (`src/evaluation.py`)**: `0.9083`
- **10-Seed K-Means Stability (`random_state` in `[0, 1, 7, 13, 21, 42, 99, 123, 2024, 2025]`)**: Mean ARI = `0.7986` (`reports/advanced_clustering_evaluation.json`).
- **Cluster 2 (`n=48`) Investigation**: Highest per-cluster silhouette (`0.3205` vs `0.0944–0.1266` for others), representing genuine high-frequency buyers (`purchase_count` 6–13 vs population mean `3.65`). It is a meaningful niche segment, not a random artifact.
- **Interpretation**: High ARI confirms partition reproducibility, not supervised classification accuracy.
