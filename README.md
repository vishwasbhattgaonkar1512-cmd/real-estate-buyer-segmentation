# Real Estate Buyer Intelligence

### Machine Learning-Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)
[![Tests](https://img.shields.io/badge/Pytest-6%20Passed-brightgreen.svg)](#20-testing-and-validation)

An end-to-end unsupervised machine learning, statistical evaluation, and interactive business intelligence platform that segments real estate buyers using customer demographics and completed (`Sold`) property transactions.

---

## Quick Access

- **Live Application:** [Launch Live Streamlit Application](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)
- **Research Paper:** [Read Research Paper (PDF)](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/research_paper.pdf) | [View Research Paper (Markdown)](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/research_paper.md)
- **Source Code:** [Explore GitHub Repository](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation)

---

## 1. Project Overview

**Real Estate Buyer Intelligence** is a machine learning and business intelligence solution developed under the **Unified Mentor / Parcl Co. Limited** internship context. It analyzes customer records and property transaction histories to group real estate buyers into distinct, interpretable behavioral segments.

The platform combines data validation, buyer-level feature engineering, unsupervised clustering (K-Means and Hierarchical Agglomerative Clustering), statistical stability evaluation, and a multi-page Streamlit dashboard. Business stakeholders, marketing teams, and real estate analysts can use the dashboard to explore purchasing patterns, geographic demand, and investor behavior without writing code.

---

## 2. Problem Statement

Real estate businesses often manage thousands of customer records alongside thousands of property listings. Without structured segmentation, it is difficult to distinguish between different types of buyers—such as:

- **Residential buyers** purchasing standard apartments for personal use.
- **Commercial property buyers** acquiring office or mixed-use units.
- **High-value buyers** spending significantly more per transaction.
- **Multi-property investors** completing frequent purchases across multiple units.

Grouping buyers by observed purchasing patterns enables targeted marketing, tailored inventory recommendations, and clearer portfolio insights. Note that the system relies strictly on observed transaction and demographic records; it does **not** have access to customer income, net worth, or external financial capacity.

---

## 3. Proposed Solution

The project implements an end-to-end pipeline:

1. **Client and Property Data Analysis:** Load and inspect raw client and property datasets.
2. **Data Cleaning and Validation:** Enforce schemas, parse mixed-format dates and currency strings, check for duplicates, and isolate completed (`Sold`) transactions from `Available` inventory.
3. **Feature Engineering:** Aggregate property-level transactions to the buyer level (`client_id = client_ref`) and compute behavioral metrics.
4. **Numerical Scaling and Categorical Encoding:** Standardize numerical features and one-hot encode categorical attributes into an 84-feature matrix.
5. **Unsupervised Clustering:** Apply K-Means clustering (`K=4`) and compare against Hierarchical Agglomerative Clustering (Ward linkage).
6. **Model Evaluation:** Evaluate cluster quality and stability using Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, Inertia, and Bootstrap / Multi-Seed Adjusted Rand Index (ARI).
7. **Buyer Segment Interpretation:** Profile each cluster's observed averages and assign business-interpretable segment names.
8. **Interactive Streamlit Dashboard:** Deploy a 4-page executive BI application with global filters and live buyer profile prediction.

---

## 4. Project Objectives

- Validate 100% of client (`2,000` records) and property (`10,000` records) data with zero orphan `client_ref` values on `Sold` transactions.
- Engineer a clean, buyer-level feature matrix (`2,000` buyers × `84` features) using only completed (`Sold`) property transactions.
- Evaluate and compare unsupervised clustering solutions (`K=2` through `K=10`) to balance statistical separation with business interpretability.
- Verify cluster reproducibility using Bootstrap Stability ARI and 10-seed ARI.
- Deliver an interactive, deployed Streamlit dashboard with global filtering across `Country`, `Region`, `Acquisition Purpose`, and `Client Type`.

---

## 5. Dataset Description

The project uses two relational CSV datasets located in `data/raw/`:

| Dataset | Description | Number of Records | Important Fields |
|---|---|---:|---|
| `data/raw/clients.csv` | Customer demographics, location, acquisition intent, and referral source | 2,000 | `client_id`, `client_type`, `date_of_birth`, `gender`, `country`, `region`, `acquisition_purpose`, `satisfaction_score`, `loan_applied`, `referral_channel` |
| `data/raw/properties.csv` | Property listing details, pricing, floor area, status, and buyer reference | 10,000 | `listing_id`, `tower_number`, `transaction_date`, `unit_category`, `unit_number`, `floor_area_sqft`, `sale_price`, `listing_status`, `client_ref` |

### Verified Data Integrity Figures

- **Total clients:** `2,000` (`2,000` unique `client_id`s, `0` duplicates)
- **Total property records:** `10,000` (`10,000` unique `listing_id`s, `0` invalid statuses)
- **Sold properties:** `7,305` (`6,225` Apartments, `1,080` Offices)
- **Available properties:** `2,695` (`2,695` missing `client_ref` values, corresponding 1-to-1 with `Available` listings)
- **Orphan `client_ref` values:** `0`

> **Important:** `Available` properties (`2,695` listings) represent unsold inventory, not completed purchases. All buyer segmentation and spend calculations are strictly restricted to `Sold` transactions (`7,305` listings).

---

## 6. Exploratory Data Analysis

Exploratory analysis confirmed:
- All `2,000` clients have at least one completed (`Sold`) property purchase, with `0` clients having zero `Sold` transactions.
- `Sold` transactions span two unit categories: `Apartment` (`6,225`) and `Office` (`1,080`).
- Transaction dates and currency strings (`sale_price`) required normalization during cleaning.
- Cluster count exploration across `K=2` to `K=10` was conducted using the Elbow Method and Silhouette Score:

![Elbow Method and Silhouette Score](reports/elbow_method.png)

---

## 7. End-to-End Workflow

```mermaid
flowchart LR
    A[Data Sources<br/>clients.csv & properties.csv] --> B[Data Validation<br/>Schema & Integrity Checks]
    B --> C[Data Cleaning<br/>Dates, Currency & Sold Filter]
    C --> D[Feature Engineering<br/>Buyer-Level Aggregation]
    D --> E[Preprocessing<br/>StandardScaler & One-Hot Encoding]
    E --> F[Clustering<br/>K-Means & Hierarchical Ward]
    F --> G[Evaluation<br/>Silhouette, DB, CH & ARI]
    G --> H[Buyer Profiling<br/>4 Interpretable Segments]
    H --> I[Streamlit Dashboard<br/>4-Page BI Application]
```

---

## 8. Data Preprocessing and Feature Engineering

Implemented in `src/data_cleaning.py`, `src/feature_engineering.py`, and `src/preprocessing.py`:

- **Missing-Value Validation:** Verified zero missing values across all `clients.csv` columns and all non-`client_ref` columns in `properties.csv`.
- **Duplicate Checks:** Confirmed `0` duplicate rows and `0` duplicate IDs in both datasets.
- **Data Type Handling:** Parsed mixed-format `date_of_birth` and `transaction_date` values, derived buyer `age`, and converted formatted `sale_price` strings into numeric floats.
- **Buyer-Level Aggregation:** Filtered to `Sold` properties (`7,305` records) and aggregated per `client_id` to compute `purchase_count`, `total_sold_value`, `avg_sold_value`, `total_sold_area`, `avg_sold_area`, `apartment_purchase_count`, and `office_purchase_count`.
- **Scaling & Encoding:** Applied `StandardScaler` to numerical features and `OneHotEncoder` to categorical features (`client_type`, `region`, `acquisition_purpose`, `referral_channel`, `country`), producing the final **84-feature** matrix (`2,000 × 84`).

---

## 9. Machine Learning Methodology

### K-Means Clustering
K-Means partitions the 2,000 buyers into `K` distinct groups by minimizing within-cluster variance (inertia) in the 84-dimensional standardized feature space. Each buyer is assigned to the cluster with the nearest centroid.

### Hierarchical Clustering
Hierarchical Agglomerative Clustering with **Ward linkage** was used as a comparative unsupervised approach to cross-check cluster structure and validate that the identified buyer groupings are not artifacts of a single algorithm.

### Choosing the Number of Clusters
Both the **Elbow Method** (tracking inertia reduction) and **Silhouette Score** (measuring cohesion vs. separation) were evaluated across `K=2` through `K=10`. Because this is an unsupervised learning task, no ground-truth labels were supplied to the model.

---

## 10. Model Evaluation and Results

The final production model uses **K-Means (`K=4`)**. The verified evaluation metrics are:

| Metric | Value (`K=4`) | Interpretation |
|---|---:|---|
| **Silhouette Score** | `0.1203` | Modest separation; indicates natural overlap between buyer groups in 84D space |
| **Davies-Bouldin Index** | `1.9911` | Lower values indicate better cluster separation |
| **Calinski-Harabasz Score** | `306.5292` | Ratio of between-cluster to within-cluster dispersion |
| **Inertia** | `16,930.02` | Sum of squared distances to cluster centroids |
| **Bootstrap Stability ARI** | `0.9083` | High assignment agreement across resampled datasets |
| **10-Seed Mean ARI** | `0.7986` | Consistent cluster assignments across 10 random initializations |

### Why `K=4` Was Selected Over `K=3`
- `K=3` achieved a higher Silhouette Score (`0.1604` vs. `0.1203` for `K=4`).
- However, `K=4` was retained because it separates out the small, distinct **High-Frequency Multi-Property Investors** segment (`48` buyers) alongside commercial, high-value residential, and standard apartment buyers—providing four actionable business categories.
- **Note on ARI:** Adjusted Rand Index (ARI) measures agreement between cluster assignments across runs/resamples, **not** supervised classification accuracy.

---

## 11. Buyer Segmentation Results

| Cluster | Buyer Segment | Buyers | Percentage | Avg Purchases | Avg Sold Value / Buyer |
|---:|---|---:|---:|---:|---:|
| `0` | Commercial & Mixed-Use Buyers | 560 | 28.00% | 3.57 | \$1,105,807.51 |
| `1` | High-Value Residential Buyers | 728 | 36.40% | 3.63 | \$1,496,308.21 |
| `2` | High-Frequency Multi-Property Investors | 48 | 2.40% | 7.38 | \$2,438,581.09 |
| `3` | Standard Apartment Buyers | 664 | 33.20% | 3.48 | \$1,046,889.29 |

*Cluster names are business interpretations of observed buyer profiles, not labels supplied to the unsupervised model.*

- **Cluster 0 — Commercial & Mixed-Use Buyers (560 buyers, 28.00%):** Account for the highest concentration of office purchases (`687` office units alongside `1,312` apartments).
- **Cluster 1 — High-Value Residential Buyers (728 buyers, 36.40%):** The largest segment, characterized by higher average property prices (\$416,269.71) and larger average floor areas (`1,366.98` sq ft).
- **Cluster 2 — High-Frequency Multi-Property Investors (48 buyers, 2.40%):** Repeat buyers averaging `7.38` purchases and \$2,438,581.09 in total spend. *Because this segment is small (`n = 48`), its averages may be sensitive to individual buyers.*
- **Cluster 3 — Standard Apartment Buyers (664 buyers, 33.20%):** Primarily apartment-focused buyers (`2,306` apartments, only `3` offices) with lower average spend per buyer (\$1,046,889.29).

---

## 12. Streamlit Dashboard

**Live Application:** [Launch Live Streamlit Application](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)

The Streamlit application (`dashboard/app.py`) includes an executive summary, interactive buyer-profile prediction, and four dedicated analytical pages:

1. **Buyer Segmentation Overview** (`dashboard/pages/1_Buyer_Overview.py`): Segment distribution, KPI metrics, and demographic breakdowns.
2. **Investor Behavior Dashboard** (`dashboard/pages/2_Investor_Behavior.py`): Purchase frequency, spend concentration, and apartment vs. office acquisition patterns.
3. **Geographic Buyer Analysis** (`dashboard/pages/3_Geographic_Analysis.py`): Country and regional demand distribution across buyer segments.
4. **Segment Insights Panel** (`dashboard/pages/4_Segment_Insights.py`): Detailed cluster profiles and business recommendations.

All pages support **global sidebar filters** for `Country`, `Region`, `Acquisition Purpose`, and `Client Type`.

---

## 13. Technology Stack

Verified from `requirements.txt` and project source code:

| Category | Technologies |
|---|---|
| **Language** | Python 3.11 |
| **Data Processing** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn`, `scipy`, `joblib` |
| **Visualization** | `matplotlib`, `seaborn`, `plotly` |
| **Web Application** | `streamlit` |
| **Testing** | `pytest` |
| **Version Control** | Git, GitHub |

---

## 14. Project Architecture

```text
RealEstate-Buyer-Intelligence/
├── dashboard/                  # Streamlit multi-page application
│   ├── app.py                  # Main entry point & executive summary
│   ├── components/             # Data access, global filters & KPI metrics
│   └── pages/                  # 4 analytical dashboard pages
├── data/
│   ├── raw/                    # Raw clients.csv & properties.csv
│   ├── processed/              # Cleaned datasets & customer_segments.csv
│   └── reports/                # Data quality & cluster evaluation CSV/JSON
├── models/                     # Saved K-Means model, preprocessor & metadata
├── notebooks/                  # Exploratory notebooks
├── reports/                    # Evaluation reports, charts & audit docs
├── research/                   # Research paper (MD, PDF) & audit report
├── src/                        # Modular ETL, ML, evaluation & profiling code
├── tests/                      # Automated pytest suite (test_pipeline.py)
├── README.md
└── requirements.txt
```

---

## 15. Installation and Local Execution

Run the following commands in **Windows PowerShell**:

```powershell
# 1. Clone the repository
git clone https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation.git
cd real-estate-buyer-segmentation

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated tests
python -m pytest -v

# 5. Launch the Streamlit dashboard
streamlit run dashboard/app.py
```

> **Note:** Pre-trained model artifacts (`models/kmeans_model.pkl`, `models/preprocessing_pipeline.pkl`) and processed datasets (`data/processed/customer_segments.csv`) are already included in the repository. You only need to run `python -m src.train_pipeline` if you want to retrain from `data/raw/`.

---

## 16. Deployment

The application is deployed on **Streamlit Community Cloud** and is publicly accessible at:

[https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)

---

## 17. Research Paper and Submission Resources

- **Research Paper (PDF):** [research/research_paper.pdf](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/research_paper.pdf)
- **Research Paper (Markdown):** [research/research_paper.md](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/research_paper.md)
- **Research Paper Audit:** [research/RESEARCH_PAPER_AUDIT.md](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/RESEARCH_PAPER_AUDIT.md)
- **GitHub Repository:** [https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation)
- **Live Streamlit Application:** [https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/)

### Unified Mentor Submission Checklist

| Deliverable | Status / Link |
|---|---|
| **1. GitHub Repository Link** | [https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation) |
| **2. Research Paper Link** | [research/research_paper.pdf](https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation/blob/main/research/research_paper.pdf) |
| **3. Deployed Project Link** | [https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/](https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/) |
| **4. Project Explanation Video Link** | Pending — add the public video URL after uploading. |
| **5. Internship Experience and Feedback Video Link** | Pending — add the public video URL after uploading. |

---

## 18. Limitations

- **Modest Cluster Separation:** High-dimensional one-hot encoding (`84` features) results in a modest Silhouette Score (`0.1203`), indicating overlap between buyer groups.
- **No Income or Net-Worth Data:** The dataset does not include customer income, net worth, or credit capacity. Observed transaction spend is not equivalent to personal wealth or investment return.
- **Small Investor Segment:** Cluster 2 (`High-Frequency Multi-Property Investors`) contains `48` buyers (`2.40%`), meaning its summary averages are more sensitive to individual outliers.

---

## 19. Future Scope

- **Dimensionality Reduction & Mixed-Type Clustering:** Explore PCA, UMAP, or Gower distance / K-Prototypes to improve cluster separation across mixed numerical and categorical features.
- **Richer Buyer & Market Features:** Incorporate financing terms, property appreciation, and time-between-purchases to deepen investment profiling.
- **Predictive Analytics:** Add churn, repeat-purchase propensity, or next-unit-category recommendation models.
- **Enhanced Geographic Intelligence:** Add interactive choropleth maps and regional price-per-sqft benchmarking.

---

## 20. Testing and Validation

Automated pipeline tests are implemented in `tests/test_pipeline.py` and verified with `pytest`:

```powershell
python -m pytest -v
```

**Latest Verified Result:** `6 passed, 0 failed, 0 skipped`

---

## 21. Author and Acknowledgements

**Developer:** Vishwas Bhattgaonkar  
**Organization Context:** Unified Mentor / Parcl Co. Limited
