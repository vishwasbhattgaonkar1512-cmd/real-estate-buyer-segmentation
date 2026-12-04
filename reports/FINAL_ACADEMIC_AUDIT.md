# Final Academic Audit

## 1. Implementation & Metric Verification (VERIFIED)
- **Dataset**: `2,000` clients (`0` duplicates); `10,000` property listings (`7,305` `Sold`, `2,695` `Available`, `0` orphan `client_ref`s).
- **Features**: `84` transformed features (`10` numerical, `74` one-hot encoded categorical).
- **K-Means (`K=4`)**: Inertia `16,930.02`, Silhouette `0.1203`, Davies-Bouldin `1.9911`, Calinski-Harabasz `306.5292`, Bootstrap Stability ARI `0.9083`, 10-Seed Mean ARI `0.7986`.
- **Hierarchical (Ward, `K=4`)**: Silhouette `0.0875`, Davies-Bouldin `1.9607`, Calinski-Harabasz `250.2543`.

## 2. K=4 Selection Transparency (VERIFIED)
- `K=3` has a slightly higher Silhouette Score (`0.1604` vs `0.1203`), which is transparently documented.
- `K=4` is retained because it isolates **Cluster 2 (`High-Frequency Multi-Property Investors`, `n=48`, `sil_mean=0.3205`)** while preserving distinct commercial/mixed-use (`560`), high-value residential (`728`), and standard apartment (`664`) segments.

## 3. Segment Interpretation & Ethical Rigor (VERIFIED)
- All 4 segment names are grounded in observed behavioral/transactional statistics; transaction spend is explicitly distinguished from personal income/wealth.
- Academic references in `research/research_paper.md` are genuine (Pedregosa et al., 2011; Rousseeuw, 1987; Ward, 1963).
