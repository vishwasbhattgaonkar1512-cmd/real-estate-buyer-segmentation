# Research Paper Audit Report

## 1. Summary of Enhancements
- **Structure:** Upgraded `research/research_paper.md` to 40 structured academic sections with numbered IEEE references (`[1]`–`[10]`), mathematical formulations, and 14 verified tables.
- **Visualizations:** Created `research/scripts/generate_figures.py` generating 17 publication-quality 300 DPI PNG figures in `research/figures/` and indexed in `research/FIGURE_INDEX.md`.
- **PDF Generation:** Created `research/scripts/build_pdf.py` to compile `research/research_paper.pdf` in A4 format with a Title Page, running headers/footers, page numbers, styled tables, and embedded figures.

## 2. Verified Statistics & Metrics
- **Clients:** `2,000` (`0` duplicate IDs), `10` countries, `57` regions.
- **Properties:** `10,000` (`7,305` `Sold` — `6,225` Apartments, `1,080` Offices; `2,695` `Available` with `2,695` missing `client_ref`; `0` orphan `client_ref`).
- **K-Means (`K=4`, `84` features):** Silhouette `0.1203` (vs. `0.1604` for `K=3`), Davies-Bouldin `1.9911`, Calinski-Harabasz `306.5292`, Inertia `16,930.02`, Bootstrap ARI `0.9083`, 10-seed mean ARI `0.7986`.
- **Segments:** Cluster 0 (`560`, `28.00%`), Cluster 1 (`728`, `36.40%`), Cluster 2 (`48`, `2.40%`), Cluster 3 (`664`, `33.20%`).

## 3. Known Limitations
- Modest Silhouette Score (`0.1203`) due to 84D one-hot sparsity.
- No income, net-worth, or credit capacity data; financial metrics reflect observed transaction spend only.
- Small sample size for Cluster 2 (`n=48`, `2.40%`).
