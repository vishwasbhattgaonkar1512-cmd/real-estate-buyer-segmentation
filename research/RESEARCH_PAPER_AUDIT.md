# Research Paper Academic Audit

## 1. Original Inconsistencies Found & Corrected
- **Property Record Count**: Earlier drafts cited `9,244` property listings (`7,315` Sold, `1,929` Available, `6,235` Apartments). Direct inspection of `data/raw/properties.csv` confirmed **`10,000`** raw/cleaned rows (`7,305` `Sold`, `2,695` `Available`, `0` invalid/other statuses, `6,225` `Sold` Apartments, `1,080` `Sold` Offices).
- **Geographic Counts**: Verified `10` unique countries and `57` unique regions in `data/raw/clients.csv`.

## 2. Verified Dataset Statistics (`data/raw/clients.csv`, `data/raw/properties.csv`)
- Clients: `2,000` rows, `2,000` unique `client_id`s, `0` missing values, `0` duplicates.
- Properties: `10,000` rows, `10,000` unique `listing_id`s, `2,695` missing `client_ref`s (1-to-1 with `Available`), `0` orphan `client_ref`s, `0` clients without `Sold` properties.
- Completed `Sold` Aggregates: `7,305` transactions, `\$2,520,750,960.84` total sold value, `8,336,084.96 sqft` total sold area.

## 3. Verified ML Evaluation Metrics
- **K-Means (`K=4`, `StandardScaler`, 84 features)**: Silhouette `0.1203`, Davies-Bouldin `1.9911`, Calinski-Harabasz `306.5292`, Inertia `16,930.02`, Bootstrap Stability ARI `0.9083`, 10-Seed Mean ARI `0.7986`.
- **Hierarchical (Ward, `K=4`)**: Silhouette `0.0875`, Davies-Bouldin `1.9607`, Calinski-Harabasz `250.2543`.
- **K=3 Comparison**: `K=3` Silhouette is `0.1604` (higher than `K=4`'s `0.1203`), transparently documented as a trade-off for isolating `Cluster 2` (`n=48`, `sil_mean=0.3205`).

## 4. Remaining Limitations
- Modest Silhouette (`0.1203`) due to 74 sparse one-hot encoded categorical/regional features.
- No personal income or net worth columns exist in the dataset; financial metrics reflect observed transaction spend only.
- Dataset provenance/licensing is not independently documented beyond the Unified Mentor / Parcl Co. Limited project context.
