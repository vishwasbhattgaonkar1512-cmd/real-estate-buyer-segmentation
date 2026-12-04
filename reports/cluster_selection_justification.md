# Cluster Selection Justification

- **Selected Algorithm**: K-Means (`K=4`, `StandardScaler`, `random_state=42`).
- **Comparison vs Hierarchical (Ward, K=4)**:
  - K-Means: Silhouette `0.1203`, Davies-Bouldin `1.9911`, Calinski-Harabasz `306.5292`.
  - Hierarchical (Ward): Silhouette `0.0875`, Davies-Bouldin `1.9607`, Calinski-Harabasz `250.2543`.
- **Why K=4**: Elbow curve (`reports/elbow_method_results.csv`) shows diminishing inertia reductions beyond `K=4`, and `K=4` yields four distinct, interpretable buyer profiles with high bootstrap stability (`ARI = 0.9083`).
- **Limitations**: Modest Silhouette (`0.1203`) reflects overlapping buyer behavior in 84-dimensional space; segments are exploratory business profiles, not sharply separated spherical clusters.
