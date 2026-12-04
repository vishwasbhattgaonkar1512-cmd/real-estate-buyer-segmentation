# RealEstate Buyer Intelligence

**Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence**

An end-to-end machine learning, statistical evaluation, and Streamlit business intelligence platform that segments real estate buyers using customer demographics and completed (`Sold`) property transactions.

---

## Key Features
- **Data Integrity & Cleaning**: Validates schemas, parses mixed-format dates and currency strings, enforces `clients.client_id = properties.client_ref`, and isolates `Sold` transactions from `Available` inventory.
- **Customer-Level Feature Engineering**: Aggregates 84 standardized/one-hot-encoded features across 2,000 buyers.
- **Unsupervised Clustering & Evaluation**: K-Means (`K=4`) and Hierarchical Agglomerative Clustering (Ward linkage) evaluated via Elbow Method, Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, and Bootstrap Stability ARI.
- **Interactive Streamlit Dashboard**: 4-page executive BI application with global sidebar filters (`Country`, `Region`, `Acquisition Purpose`, `Client Type`).

## Dataset Summary
- `data/raw/clients.csv`: `2,000` clients (`0` duplicate IDs)
- `data/raw/properties.csv`: `9,244` listings (`7,315` `Sold`, `1,929` `Available`, `0` orphan `client_ref`s)

## Clustering Results (K-Means, K=4)
| Metric | Value |
|---|---:|
| Silhouette Score | `0.1203` |
| Davies-Bouldin Index | `1.9911` |
| Calinski-Harabasz Score | `306.5292` |
| Bootstrap Stability ARI | `0.9083` |
| Inertia | `16,930.02` |

### Buyer Segments
| Cluster | Segment Name | Buyers | % | Avg Purchases | Avg Sold Value / Buyer |
|---:|---|---:|---:|---:|---:|
| 0 | Commercial & Mixed-Use Buyers | 560 | 28.0% | 3.57 | \$1,105,807.51 |
| 1 | High-Value Residential Buyers | 728 | 36.4% | 3.63 | \$1,496,308.21 |
| 2 | High-Frequency Multi-Property Investors | 48 | 2.4% | 7.38 | \$2,438,581.09 |
| 3 | Standard Apartment Buyers | 664 | 33.2% | 3.48 | \$1,046,889.29 |

## Project Structure
```text
RealEstate-Buyer-Intelligence/
├── dashboard/              # Streamlit multi-page app & filters
├── data/raw/               # clients.csv & properties.csv
├── models/                 # Persisted K-Means, preprocessor, metadata
├── reports/                # Generated validation, evaluation & profile reports
├── research/               # Academic research paper (research_paper.md)
├── src/                    # Modular ETL, ML, evaluation & profiling code
├── tests/                  # Automated pytest suite
├── README.md
└── requirements.txt
```

## Installation & Execution (Windows)
```powershell
pip install -r requirements.txt
python -m src.train_pipeline
python -m pytest -v
streamlit run dashboard/app.py
```

## Research & Audit Documentation
- [Research Paper (Markdown)](research/research_paper.md)
- [Research Paper (PDF)](research/research_paper.pdf)
- [Research Paper Audit](research/RESEARCH_PAPER_AUDIT.md)

## Limitations & Future Scope
- High-dimensional one-hot encoding (84 features) yields a modest Silhouette Score (`0.1203`); PCA/UMAP or Gower distance could improve cluster separation.
- Income/net worth is not present in the dataset; financial metrics reflect observed transaction spend only.
