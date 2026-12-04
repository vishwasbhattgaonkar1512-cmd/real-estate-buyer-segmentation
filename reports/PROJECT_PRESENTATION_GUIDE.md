# Project Presentation Guide

## 5-Minute Executive Pitch
1. **Problem**: 2,000 buyers and 10,000 property listings (`7,305` Sold, `2,695` Available) needed buyer-level segmentation.
2. **Solution**: `Sold`-only feature engineering (84 features) + K-Means (`K=4`, Stability ARI `0.9083`).
3. **Result**: 4 actionable segments surfaced in a 4-page interactive Streamlit BI dashboard.

## Likely Evaluator Questions & Answers
- **Why K=4?** Elbow curve shows diminishing inertia returns after `K=4`, with high bootstrap stability (`ARI = 0.9083`).
- **Why is Silhouette 0.1203?** 74 of 84 features are sparse one-hot encoded regional/categorical columns, diluting Euclidean distances.
- **Why does Cluster 2 have 48 buyers?** It is the most cohesive cluster (`sil_mean=0.3205`), capturing high-frequency repeat buyers (`6–13` purchases).
- **Why exclude Available listings?** Available listings are unsold inventory and do not represent completed buyer purchases.
- **Why is transaction value not wealth?** The dataset has no income or net worth columns; spend reflects observed transactions only.
