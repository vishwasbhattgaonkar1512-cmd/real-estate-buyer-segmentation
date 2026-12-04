# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

## 1. Abstract
This study presents an end-to-end machine learning and business intelligence pipeline for segmenting real estate buyers and profiling their investment behavior. Using actual transaction records comprising 2,000 clients and 10,000 property listings (7,305 Sold; 2,695 Available), we engineer 84 customer-level features (10 numerical, 74 one-hot encoded categorical) and apply K-Means clustering ($K=4$) alongside Hierarchical Agglomerative Clustering (Ward linkage). The K-Means model achieves a Silhouette Score of `0.1203`, Davies-Bouldin Index of `1.9911`, Calinski-Harabasz Score of `306.5292`, and bootstrap Stability ARI of `0.9083`, revealing four distinct buyer segments: Commercial & Mixed-Use Buyers (28.0%), High-Value Residential Buyers (36.4%), High-Frequency Multi-Property Investors (2.4%), and Standard Apartment Buyers (33.2%).

## 2. Introduction
Real estate developers and brokerages manage diverse buyer populations ranging from single-unit residential purchasers to repeat multi-property investors. Understanding these behavioral segments enables targeted inventory allocation, financing guidance, and relationship management.

## 3. Problem Statement
Raw real estate CRM and listing tables separate client demographics from property transactions and mix `Sold` and `Available` listings. Without rigorous customer-level aggregation and unsupervised segmentation, organizations cannot systematically distinguish high-frequency investors from standard residential or commercial buyers.

## 4. Objectives
1. Validate and clean raw client and property datasets while enforcing referential integrity.
2. Engineer customer-level behavioral and financial features strictly from `Sold` transactions.
3. Evaluate K-Means and Hierarchical Agglomerative Clustering using standard internal validation metrics.
4. Profile the resulting segments with evidence-based business interpretations.
5. Deliver an interactive Streamlit dashboard backed by persisted model artifacts.

## 5. Dataset Description
- **Clients (`data/raw/clients.csv`)**: `2,000` rows, `12` columns (`client_id`, `client_type`, `first_name`, `last_name`, `date_of_birth`, `gender`, `country`, `region`, `acquisition_purpose`, `satisfaction_score`, `loan_applied`, `referral_channel`). Zero duplicate `client_id` values.
- **Properties (`data/raw/properties.csv`)**: `10,000` rows, `9` columns (`listing_id`, `tower_number`, `transaction_date`, `unit_category`, `unit_number`, `floor_area_sqft`, `sale_price`, `listing_status`, `client_ref`). Zero duplicate `listing_id` values; `7,305` `Sold` and `2,695` `Available` (`0` invalid statuses; `2,695` missing `client_ref` values correspond 1-to-1 with `Available` listings).
- **Referential Integrity**: All `2,000` clients have at least one `Sold` property (`0` clients without sold properties; `0` orphan `client_ref` values).

## 6. Data Preprocessing
- Currency strings (e.g., `"$300,385.62"`) are parsed into numeric floats.
- Mixed-format dates (`MM-DD-YYYY`, `M/D/YYYY`) are parsed to `datetime`, and buyer `age` is computed relative to a fixed reference date.
- Only `Sold` listings are aggregated into completed purchase metrics; `Available` listings are excluded from buyer spend and area totals.

## 7. Exploratory Data Analysis
Across the 2,000 buyers, completed transactions total `7,305` units (`6,225` Apartments and `1,080` Offices), with a combined sold transaction value of `\$2,520,750,960.84` and total sold area of `8,336,084.96 sqft`.

## 8. Feature Engineering
Customer-level aggregation (`src/feature_engineering.py`) produces 10 numerical features (`age`, `satisfaction_score`, `loan_applied_binary`, `purchase_count`, `total_sold_value`, `avg_sold_value`, `total_sold_area`, `avg_sold_area`, `apartment_purchase_count`, `office_purchase_count`) and 7 categorical attributes (`client_type`, `region`, `acquisition_purpose`, `referral_channel`, `country`, etc.).

## 9. Encoding and Scaling
A `ColumnTransformer` (`src/preprocessing.py`) applies `SimpleImputer(strategy="median")` + `StandardScaler` to numerical features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` to categorical features, yielding an `84`-dimensional feature matrix (`2000 x 84`).

## 10. K-Means Clustering
K-Means (`n_clusters=4`, `random_state=42`, `n_init=10`) was trained on the 84-dimensional standardized matrix (`models/kmeans_model.pkl`), achieving inertia `16,930.02` and bootstrap Stability ARI `0.9083`.

## 11. Hierarchical Clustering
Agglomerative Clustering (`n_clusters=4`, `linkage="ward"`, `metric="euclidean"`) was evaluated on the same 2,000-sample matrix, yielding Silhouette Score `0.0875`, Davies-Bouldin Index `1.9607`, and Calinski-Harabasz Score `250.2543`.

## 12. Elbow Method
Inertia and Silhouette Score were evaluated for $K \in [2, 10]$ (`reports/elbow_method_results.csv`, `reports/elbow_method.png`):
- $K=2$: Inertia `20,442.07`, Silhouette `0.1582`
- $K=3$: Inertia `18,200.97`, Silhouette `0.1604`
- $K=4$: Inertia `16,930.02`, Silhouette `0.1203`
- $K=5$: Inertia `15,909.43`, Silhouette `0.1082`
- $K=6$: Inertia `15,118.28`, Silhouette `0.1133`

The inertia curve shows diminishing marginal reductions after $K=4$, supporting $K=4$ as a practical balance between granularity and stability.

## 13. Silhouette Score
The full-dataset K-Means Silhouette Score for $K=4$ is `0.1203` (compared to `0.0875` for Ward Hierarchical clustering). This modest positive value reflects natural overlap in high-dimensional (84-feature) mixed demographic/transactional space rather than sharply separated spherical clusters.

## 14. Cluster Evaluation Summary
| Algorithm | K | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|
| K-Means | 4 | 0.1203 | 1.9911 | 306.5292 |
| Hierarchical (Ward) | 4 | 0.0875 | 1.9607 | 250.2543 |

## 15. Buyer Segment Profiles
| Cluster | Segment Name | Buyers | % | Avg Purchases | Avg Sold Value / Buyer | Avg Unit Price | Avg Area (sqft) | Apt / Office |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Commercial & Mixed-Use Buyers | 560 | 28.0% | 3.57 | \$1,105,807.51 | \$311,641.36 | 1,032.26 | 1,312 / 687 |
| 1 | High-Value Residential Buyers | 728 | 36.4% | 3.63 | \$1,496,308.21 | \$416,269.71 | 1,366.98 | 2,296 / 347 |
| 2 | High-Frequency Multi-Property Investors | 48 | 2.4% | 7.38 | \$2,438,581.09 | \$333,492.79 | 1,104.45 | 311 / 43 |
| 3 | Standard Apartment Buyers | 664 | 33.2% | 3.48 | \$1,046,889.29 | \$302,121.61 | 1,007.11 | 2,306 / 3 |

## 16. Geographic Analysis
Buyers span 10+ countries with `USA` (predominantly `California`) as the largest market across all four segments. Regional breakdowns are surfaced interactively in the Streamlit dashboard without fabricated coordinates.

## 17. Investor Behavior
Cluster 2 (`n=48`) exhibits the highest repeat purchase frequency (`7.38` units/buyer), lowest loan application rate (`31.25%`), and highest satisfaction (`3.50`). Cluster 1 drives the largest total revenue (`\$1.089B`), while Cluster 0 concentrates `63.6%` of all office purchases.

## 18. Business Recommendations
- **Cluster 0**: Target with commercial/mixed-use inventory and investigate lower satisfaction (`2.85`).
- **Cluster 1**: Prioritize premium, larger-floor-plan residential listings.
- **Cluster 2**: Offer early tower-launch access and portfolio/bulk incentives.
- **Cluster 3**: Focus on entry-to-mid-tier apartment listings and digital mortgage guidance.

## 19. Limitations
1. High dimensionality (84 features, mostly one-hot encoded regions) dilutes Euclidean distances, resulting in a modest Silhouette Score (`0.1203`).
2. Income and net worth are not present in the dataset; financial profiling reflects observed transaction spend only.
3. Cluster 2 is small (`n=48`, `2.4%`), making its averages sensitive to individual buyers.

## 20. Future Scope
- Dimensionality reduction (PCA/UMAP) or Gower distance for mixed-type clustering.
- Time-series cohort analysis using `transaction_date`.

## 21. Conclusion
The validated pipeline segments 2,000 real estate buyers into four business-actionable profiles (`560`, `728`, `48`, and `664` buyers) with bootstrap clustering stability ARI `0.9083` (10-seed mean ARI `0.7986`). Note that ARI measures partition agreement/stability rather than supervised classification accuracy, and `K=4` is a business-oriented segmentation choice rather than the statistically highest-Silhouette solution (`K=3` achieves `0.1604` vs `0.1203` for `K=4`).

## 22. References
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *JASA*, 58(301), 236–244.
