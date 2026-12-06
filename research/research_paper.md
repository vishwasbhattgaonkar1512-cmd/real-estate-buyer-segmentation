# Machine Learning-Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

**Author:** Vishwas Bhattgaonkar  
**Organization Context:** Unified Mentor / Parcl Co. Limited  
**Repository:** [https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation)  
**Live Application:** [https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)

---

## 1. Title Page

- **Title:** Machine Learning-Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence
- **Short Name:** Real Estate Buyer Intelligence
- **Author:** Vishwas Bhattgaonkar
- **Program / Organization:** Unified Mentor / Parcl Co. Limited

---

## 2. Abstract

Real estate developers and brokerages manage heterogeneous buyer populations ranging from single-unit residential purchasers to high-frequency multi-property investors. This study presents an end-to-end unsupervised machine learning and business intelligence pipeline for segmenting real estate buyers and profiling their observed purchasing behavior. Using relational transaction records comprising `2,000` clients (`0` duplicate IDs) and `10,000` property listings (`7,305` `Sold` and `2,695` `Available`), we isolate completed transactions, engineer `84` standardized and one-hot encoded customer-level features, and evaluate K-Means clustering alongside Hierarchical Agglomerative Clustering (Ward linkage). The selected business-oriented K-Means (`K=4`) solution achieves a Silhouette Score of `0.1203`, Davies-Bouldin Index of `1.9911`, Calinski-Harabasz Score of `306.5292`, Inertia of `16,930.02`, Bootstrap Stability Adjusted Rand Index (ARI) of `0.9083`, and 10-seed mean ARI of `0.7986`. Although `K=3` yields a higher Silhouette Score (`0.1604`), `K=4` is retained because it isolates four actionable buyer segments: Commercial & Mixed-Use Buyers (`560`, `28.00%`), High-Value Residential Buyers (`728`, `36.40%`), High-Frequency Multi-Property Investors (`48`, `2.40%`), and Standard Apartment Buyers (`664`, `33.20%`). The validated pipeline powers a four-page interactive Streamlit dashboard.

---

## 3. Keywords

Real Estate Analytics; Buyer Segmentation; Unsupervised Machine Learning; K-Means Clustering; Hierarchical Clustering; Ward Linkage; Feature Engineering; Adjusted Rand Index; Business Intelligence; Streamlit.

---

## 4. Research Highlights

- **Strict Transaction Isolation:** Separates `7,305` completed (`Sold`) transactions from `2,695` unsold (`Available`) inventory listings, ensuring `0` orphan `client_ref` values.
- **High-Dimensional Buyer Representation:** Aggregates property-level records into `2,000` buyer profiles across `84` standardized numerical and one-hot encoded categorical features.
- **Reproducible Unsupervised Segmentation:** Demonstrates high partition stability for K-Means (`K=4`) with Bootstrap ARI `0.9083` and 10-seed mean ARI `0.7986`.
- **Transparent Trade-off Analysis:** Documents why `K=4` was selected for business interpretability despite `K=3` achieving a higher Silhouette Score (`0.1604` vs. `0.1203`).
- **Production-Ready Decision Support:** Deploys persisted model artifacts into a four-page Streamlit BI application with global filtering.

---

## 5. Introduction

Real estate markets exhibit substantial heterogeneity in buyer intent, transaction frequency, unit preference, and capital commitment [1], [2]. Developers and market analysts frequently rely on heuristic rules—such as sorting by total spend or filtering by `client_type`—that fail to capture multi-dimensional purchasing patterns. Unsupervised machine learning offers a systematic alternative by discovering latent structure directly from observed demographic and transactional attributes without requiring pre-labeled buyer classes [3], [4].

---

## 6. Background and Research Motivation

In enterprise real estate CRM systems, client records and property listings are stored in separate relational tables. Analysts must reconcile `Available` inventory with `Sold` transactions, normalize mixed-format dates and currency strings, and aggregate multiple purchases per buyer before any modeling can occur. This research is motivated by the need for a reproducible, end-to-end pipeline that bridges raw CRM data, rigorous clustering validation, and interactive executive reporting.

---

## 7. Problem Statement

Without structured customer-level aggregation and unsupervised segmentation, real estate organizations cannot systematically distinguish between commercial/mixed-use buyers, high-value residential purchasers, high-frequency multi-property investors, and standard apartment buyers. Furthermore, raw datasets lack customer income, net worth, or credit capacity; therefore, segmentation must rely strictly on observed demographic and `Sold` transaction attributes.

---

## 8. Research Objectives

1. **Data Integrity & Validation:** Verify `2,000` client records and `10,000` property listings with `0` duplicate IDs and `0` orphan `client_ref` values on `Sold` transactions.
2. **Feature Engineering:** Construct a clean `2,000 × 84` buyer-level feature matrix strictly from `Sold` transactions.
3. **Unsupervised Modeling:** Evaluate K-Means and Hierarchical Agglomerative Clustering (Ward linkage) across `K ∈ [2, 10]`.
4. **Statistical & Stability Validation:** Assess cluster cohesion, separation, and reproducibility using Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, and ARI.
5. **Interactive Deployment:** Deliver a four-page Streamlit dashboard backed by persisted `scikit-learn` artifacts.

---

## 9. Research Questions

- **RQ1:** How can raw relational client and property tables be validated and aggregated into a leakage-free buyer-level feature matrix?
- **RQ2:** How do K-Means and Hierarchical Ward clustering compare on internal validation metrics for this 84-dimensional buyer dataset?
- **RQ3:** What trade-off exists between statistical cluster separation (`K=3` vs. `K=4`) and business interpretability?
- **RQ4:** How stable are the resulting buyer segments under bootstrap resampling and multi-seed initialization?

---

## 10. Scope and Contributions

The study covers data ingestion, cleaning, feature engineering, unsupervised clustering, statistical evaluation, and interactive dashboard deployment. Key contributions include: (1) a modular Python pipeline (`src/`), (2) automated `pytest` verification (`tests/test_pipeline.py`), (3) a reproducible 17-figure visualization suite (`research/scripts/generate_figures.py`), and (4) a deployed Streamlit application.

---

## 11. Literature Review

### 11.1 Customer Segmentation & Clustering Foundations
Customer segmentation using RFM (Recency, Frequency, Monetary) and behavioral attributes is widely established in marketing analytics [1]. MacQueen [3] formalized K-Means clustering for partitioning observations into $K$ centroids, while Ward [4] introduced minimum-variance hierarchical agglomerative clustering. Evaluating unsupervised partitions without ground-truth labels relies on internal indices such as the Silhouette Coefficient (Rousseeuw [5]), Davies-Bouldin Index [6], and Calinski-Harabasz Index [7], alongside partition-agreement metrics such as the Adjusted Rand Index (Hubert & Arabie [8]). Pedregosa et al. [9] provide standardized implementations of these algorithms in `scikit-learn`.

### 11.2 Real Estate Analytics
In real estate market intelligence, clustering and hedonic/behavioral profiling have been applied to identify submarkets, investor cohorts, and pricing dynamics [2], [10].

---

## 12. Research Gap

Many applied real estate segmentation studies report cluster labels without documenting referential integrity checks, `Available` vs. `Sold` filtering, stability under resampling (ARI), or the trade-off between optimal internal validity (`K=3`) and actionable business granularity (`K=4`). This paper addresses those gaps directly.

---

## 13. Dataset Description

**Table 1: Dataset Overview**

| Dataset | Description | Records | Key Columns |
|---|---|---:|---|
| `data/raw/clients.csv` | Buyer demographics, location, intent, referral | 2,000 | `client_id`, `client_type`, `date_of_birth`, `gender`, `country`, `region`, `acquisition_purpose`, `satisfaction_score`, `loan_applied`, `referral_channel` |
| `data/raw/properties.csv` | Listing details, pricing, area, status, buyer ref | 10,000 | `listing_id`, `tower_number`, `transaction_date`, `unit_category`, `unit_number`, `floor_area_sqft`, `sale_price`, `listing_status`, `client_ref` |

![Dataset Composition](figures/fig03_dataset_composition.png)
*Figure 3: Dataset composition distinguishing client records (2,000) from property listings (10,000), Sold transactions (7,305), and Available inventory (2,695).*

---

## 14. Data Quality Assessment

**Table 2: Data Quality and Validation Summary**

| Check | Result |
|---|---:|
| Total clients (`clients.csv`) | 2,000 |
| Duplicate `client_id`s | 0 |
| Total property records (`properties.csv`) | 10,000 |
| Duplicate `listing_id`s | 0 |
| `Sold` properties | 7,305 (6,225 Apartments; 1,080 Offices) |
| `Available` properties | 2,695 |
| Missing `client_ref` values | 2,695 (1-to-1 with `Available` inventory) |
| Orphan `client_ref` values | 0 |
| Countries / Regions represented | 10 countries / 57 regions |

![Property Status Distribution](figures/fig04_property_status.png)
*Figure 4: Property listing status distribution showing 73.05% Sold transactions and 26.95% Available inventory.*

![Missing Data Analysis](figures/fig06_missing_data.png)
*Figure 6: Missing values in `properties.csv`; all 2,695 missing `client_ref` entries correspond to unsold `Available` inventory.*

---

## 15. Exploratory Data Analysis

Across `7,305` `Sold` transactions, `6,225` (`85.22%`) are Apartments and `1,080` (`14.78%`) are Offices, totaling `\$2,520,750,960.84` in observed transaction value and `8,336,084.96` sq ft of floor area.

![Property Type Distribution](figures/fig05_property_type.png)
*Figure 5: Distribution of Sold properties by unit category (Apartments vs. Offices).*

![Geographic Distribution](figures/fig07_geographic_distribution.png)
*Figure 7: Buyer distribution across the 10 represented countries (`N = 2,000`).*

---

## 16. Data Preprocessing

Implemented in `src/data_cleaning.py` and `src/preprocessing.py`:
- Currency strings (e.g., `"$300,385.62"`) are stripped and cast to `float`.
- Mixed-format dates (`MM-DD-YYYY`, `M/D/YYYY`) are parsed to `datetime` to compute buyer `age`.
- `Available` listings (`2,695`) are excluded prior to buyer-level aggregation.

---

## 17. Feature Engineering

**Table 3: Feature Engineering and Preprocessing Summary**

| Feature Group | Count | Features / Encoding |
|---|---:|---|
| Numerical (Standardized) | 10 | `age`, `satisfaction_score`, `loan_applied_binary`, `purchase_count`, `total_sold_value`, `avg_sold_value`, `total_sold_area`, `avg_sold_area`, `apartment_purchase_count`, `office_purchase_count` |
| Categorical (One-Hot) | 74 | `client_type`, `region` (57), `acquisition_purpose`, `referral_channel`, `country` (10) |
| **Total Feature Matrix** | **84** | **`2,000 × 84` standardized & encoded matrix** |

---

## 18. Mathematical and Theoretical Foundation

### 18.1 K-Means Objective Function
K-Means partitions observations $X = \{x_1, \dots, x_n\}$ into $K$ clusters $C = \{C_1, \dots, C_K\}$ by minimizing within-cluster sum of squares (Inertia):

$$J = \sum_{i=1}^{K} \sum_{x \in C_i} \|x - \mu_i\|^2$$

where $\mu_i$ is the centroid of cluster $C_i$.

### 18.2 Silhouette Coefficient
For sample $i$, let $a(i)$ be the mean intra-cluster distance and $b(i)$ be the mean nearest-cluster distance:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Values near $+1$ indicate well-separated clusters; values near $0$ indicate overlapping clusters.

### 18.3 Davies-Bouldin, Calinski-Harabasz, and ARI
Davies-Bouldin measures average similarity between each cluster and its most similar cluster (lower is better). Calinski-Harabasz measures the ratio of between-cluster dispersion to within-cluster dispersion (higher is better). Adjusted Rand Index (ARI) measures agreement between two clusterings adjusted for chance—it is a stability/agreement metric, **not** supervised classification accuracy.

---

## 19. Proposed System Architecture

![End-to-End Research Architecture](figures/fig01_architecture.png)
*Figure 1: End-to-end research architecture from raw CRM/listing tables to the 4-page Streamlit dashboard.*

---

## 20. Research Methodology

![Research Methodology Workflow](figures/fig02_workflow.png)
*Figure 2: Research methodology workflow covering ingestion, validation, feature engineering, modeling, evaluation, and deployment.*

---

## 21. K-Means Clustering

**Table 4: Clustering Algorithm Configuration**

| Parameter | K-Means | Hierarchical (Ward) |
|---|---|---|
| `n_clusters` | `4` | `4` |
| `random_state` / `n_init` | `42` / `10` | Deterministic (`linkage="ward"`) |
| `metric` | Euclidean (84D) | Euclidean (84D) |

---

## 22. Hierarchical Clustering

Hierarchical Agglomerative Clustering with Ward linkage (`linkage="ward"`, `metric="euclidean"`) was evaluated on the same `2,000 × 84` matrix to cross-check cluster structure.

---

## 23. Optimal Cluster Selection

**Table 5 & Table 6: Elbow Method and Silhouette Comparison (`K=2..10`)**

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 20,442.07 | 0.1582 |
| 3 | 18,200.97 | 0.1604 |
| **4 (Selected)** | **16,930.02** | **0.1203** |
| 5 | 15,909.43 | 0.1082 |
| 6 | 15,118.28 | 0.1133 |
| 7 | 14,549.16 | 0.1047 |
| 8 | 14,119.60 | 0.1033 |
| 9 | 13,756.85 | 0.0984 |
| 10 | 13,408.59 | 0.1004 |

![Elbow Method](figures/fig08_elbow_method.png)
*Figure 8: Elbow Method showing inertia across `K=2..10` with `K=4` highlighted.*

![Silhouette Score Comparison](figures/fig09_silhouette_comparison.png)
*Figure 9: Silhouette Score across `K=2..10`. `K=3` achieves the maximum (`0.1604`), while `K=4` (`0.1203`) is retained for business interpretability.*

---

## 24. Model Evaluation Metrics

All internal and stability metrics are computed on the full `2,000 × 84` matrix using `scikit-learn` (`silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`, `adjusted_rand_score`).

---

## 25. Experimental Setup

Experiments were executed in Python 3.11 (`scikit-learn >= 1.3.0`) with fixed `random_state=42` for reproducibility.

---

## 26. Experimental Results

**Table 7: K-Means (`K=4`) Evaluation Metrics**

| Metric | Value |
|---|---:|
| Silhouette Score | `0.1203` |
| Davies-Bouldin Index | `1.9911` |
| Calinski-Harabasz Score | `306.5292` |
| Inertia | `16,930.02` |
| Bootstrap Stability ARI | `0.9083` |
| 10-Seed Mean ARI | `0.7986` |

**Table 8: Hierarchical Ward (`K=4`) Evaluation Metrics**

| Metric | Value |
|---|---:|
| Silhouette Score | `0.0875` |
| Davies-Bouldin Index | `1.9607` |
| Calinski-Harabasz Score | `250.2543` |

![Cluster Stability Evaluation](figures/fig17_cluster_stability.png)
*Figure 17: K-Means (`K=4`) stability evaluation showing Bootstrap ARI (`0.9083`) and 10-Seed Mean ARI (`0.7986`).*

---

## 27. Comparative Evaluation

**Table 9: K-Means vs. Hierarchical Ward (`K=4`)**

| Algorithm | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) |
|---|---:|---:|---:|
| **K-Means (`K=4`)** | **0.1203** | 1.9911 | **306.5292** |
| Hierarchical Ward (`K=4`) | 0.0875 | **1.9607** | 250.2543 |

![Clustering Algorithm Comparison](figures/fig10_algorithm_comparison.png)
*Figure 10: Comparison of K-Means and Hierarchical Ward clustering at `K=4`.*

---

## 28. Buyer Segment Profiling

**Table 10: Buyer Segment Distribution**

| Cluster | Buyer Segment | Buyers | Percentage |
|---:|---|---:|---:|
| `0` | Commercial & Mixed-Use Buyers | 560 | 28.00% |
| `1` | High-Value Residential Buyers | 728 | 36.40% |
| `2` | High-Frequency Multi-Property Investors | 48 | 2.40% |
| `3` | Standard Apartment Buyers | 664 | 33.20% |

**Table 11: Detailed Buyer Segment Characteristics**

| Cluster | Avg Age | Satisfaction | Loan % | Avg Purchases | Avg Sold Value / Buyer | Avg Unit Price | Avg Area (sqft) | Apt / Office |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 56.90 | 2.85 | 37.68% | 3.57 | \$1,105,807.51 | \$311,641.36 | 1,032.26 | 1,312 / 687 |
| `1` | 54.66 | 3.11 | 37.91% | 3.63 | \$1,496,308.21 | \$416,269.71 | 1,366.98 | 2,296 / 347 |
| `2` | 63.97 | 3.50 | 31.25% | 7.38 | \$2,438,581.09 | \$333,492.79 | 1,104.45 | 311 / 43 |
| `3` | 54.92 | 3.05 | 35.24% | 3.48 | \$1,046,889.29 | \$302,121.61 | 1,007.11 | 2,306 / 3 |

![Cluster Size Distribution](figures/fig11_cluster_sizes.png)
*Figure 11: Buyer segment size distribution across all 2,000 buyers.*

![Standardized Feature Profiles](figures/fig12_feature_heatmap.png)
*Figure 12: Z-score standardized buyer segment feature profiles.*

![Comparative Buyer Segment Attributes](figures/fig13_segment_comparison.png)
*Figure 13: Comparison of average purchases, average spend per buyer, and average property area.*

![Min-Max Normalized Radar](figures/fig14_radar_chart.png)
*Figure 14: Min-max normalized (`[0.1, 1.0]`) radar chart of buyer segment profiles.*

---

## 29. Geographic Buyer Analysis

Buyers span `10` countries and `57` regions, with `USA` (predominantly `California`) representing the largest market across all four segments.

![Geographic Insights](figures/fig15_geographic_insights.png)
*Figure 15: Buyer count heatmap across the top 6 countries and 4 clusters.*

---

## 30. Investor Behavior Analysis

Cluster 2 (`n=48`, `2.40%`) exhibits the highest repeat purchase frequency (`7.38` units/buyer), lowest loan application rate (`31.25%`), and highest satisfaction (`3.50`). Cluster 1 drives the largest total revenue (`\$1.089B`), while Cluster 0 concentrates `63.6%` (`687` of `1,080`) of all office purchases.

![Investor Behavior Analysis](figures/fig16_investor_behavior.png)
*Figure 16: Purchase frequency vs. total sold value per buyer across segments.*

---

## 31. Business Interpretation and Recommendations

**Table 13: Potential Business Applications by Buyer Segment**

| Segment | Potential Application |
|---|---|
| **Cluster 0 (Commercial & Mixed-Use)** | Tailor commercial/office inventory outreach; investigate lower average satisfaction (`2.85`). |
| **Cluster 1 (High-Value Residential)** | Prioritize premium, larger-floor-plan residential listings (`1,366.98` sq ft avg). |
| **Cluster 2 (Multi-Property Investors)** | Offer early tower-launch access and portfolio/bulk incentives; monitor small-sample sensitivity (`n=48`). |
| **Cluster 3 (Standard Apartment)** | Focus on entry-to-mid-tier apartment inventory and financing/mortgage guidance. |

---

## 32. Dashboard Implementation

The Streamlit application (`dashboard/app.py`) provides global sidebar filters (`Country`, `Region`, `Acquisition Purpose`, `Client Type`) and four analytical pages:
1. `1_Buyer_Overview.py` — Buyer Segmentation Overview
2. `2_Investor_Behavior.py` — Investor Behavior Dashboard
3. `3_Geographic_Analysis.py` — Geographic Buyer Analysis
4. `4_Segment_Insights.py` — Segment Insights Panel

---

## 33. Discussion

The modest Silhouette Score (`0.1203`) reflects natural overlap in 84-dimensional space dominated by 74 one-hot encoded geographic/categorical indicators. Retaining `K=4` over `K=3` (`0.1604`) trades a small reduction in Silhouette Score for clear separation of the `48`-buyer multi-property investor cohort, while high Bootstrap ARI (`0.9083`) confirms structural reproducibility.

---

## 34. Limitations

**Table 14: Research Limitations and Future Improvements**

| Limitation | Description | Future Improvement |
|---|---|---|
| **Cluster Overlap** | 84D one-hot encoding yields Silhouette `0.1203` | Apply PCA/UMAP or Gower distance / K-Prototypes |
| **Missing Financial Capacity** | No income, net worth, or credit data | Integrate verified financial/mortgage attributes |
| **Small Investor Cluster** | Cluster 2 has `n=48` (`2.40%`), sensitive to outliers | Collect larger multi-year investor cohorts |
| **No External Validation** | Unsupervised task without ground-truth labels | Conduct A/B marketing campaign validation |

---

## 35. Threats to Validity

- **Construct Validity:** Observed transaction spend is not equivalent to personal wealth, income, or investment return.
- **Internal Validity:** Euclidean distance in 84D space is sensitive to one-hot sparsity.
- **External Validity:** Findings apply to this `2,000`-client, `10,000`-listing dataset and may not generalize without retraining.

---

## 36. Ethical Considerations and Data Privacy

All analysis uses anonymized client IDs (`client_id`) without exposing sensitive personal financial records. Segment labels are descriptive behavioral summaries, not prescriptive or discriminatory classifications.

---

## 37. Future Scope

Future work includes dimensionality reduction (PCA/UMAP), mixed-type clustering (Gower distance / K-Prototypes), time-series cohort analysis using `transaction_date`, and predictive repeat-purchase modeling.

---

## 38. Conclusion

This study demonstrates a reproducible, end-to-end machine learning pipeline that segments `2,000` real estate buyers across `7,305` completed transactions into four business-actionable profiles with Bootstrap Stability ARI `0.9083` and deploys the results in an interactive Streamlit BI platform.

---

## 39. References

[1] J. T. Wei, S. Y. Lin, and H. H. Wu, "A review of the application of RFM model," *African Journal of Business Management*, vol. 4, no. 19, pp. 4199–4206, 2010.  
[2] D. DiPasquale and W. C. Wheaton, *Urban Economics and Real Estate Markets*. Englewood Cliffs, NJ: Prentice Hall, 1996.  
[3] J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symp. Math. Statist. Probab.*, vol. 1, 1967, pp. 281–297.  
[4] J. H. Ward Jr., "Hierarchical grouping to optimize an objective function," *J. Amer. Statist. Assoc.*, vol. 58, no. 301, pp. 236–244, 1963.  
[5] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.  
[6] D. L. Davies and D. W. Bouldin, "A cluster separation measure," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-1, no. 2, pp. 224–227, 1979.  
[7] T. Caliński and J. Harabasz, "A dendrite method for cluster analysis," *Commun. Statist.*, vol. 3, no. 1, pp. 1–27, 1974.  
[8] L. Hubert and P. Arabie, "Comparing partitions," *J. Classification*, vol. 2, no. 1, pp. 193–218, 1985.  
[9] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.  
[10] S. Bourassa, E. Cantoni, and M. Hoesli, "Spatial dependence, housing submarkets, and house price prediction," *J. Real Estate Finance Econ.*, vol. 35, no. 2, pp. 143–160, 2007.

---

## 40. Appendix

- **Visualization Script:** `research/scripts/generate_figures.py`
- **Figure Index:** `research/FIGURE_INDEX.md`
- **Audit Report:** `research/RESEARCH_PAPER_AUDIT.md`
- **Automated Tests:** `python -m pytest -v` (`6 passed, 0 failed, 0 skipped`)
