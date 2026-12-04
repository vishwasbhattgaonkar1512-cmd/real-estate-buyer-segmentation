# Feature Engineering Report

## 1. Aggregation Logic
- **Grain**: One row per unique buyer (`client_id`, `n=2,000`).
- **Transaction Filter**: Only `listing_status == "Sold"` properties (`7,305` rows) are aggregated into purchase metrics. `Available` listings (`2,695` rows) are excluded.
- **Identifier Exclusion**: `client_id`, `first_name`, `last_name`, and `listing_id` are excluded from the clustering feature matrix.

## 2. Engineered Features
- **Numerical (10)**: `age` (from `date_of_birth` vs reference date), `satisfaction_score`, `loan_applied_binary`, `purchase_count`, `total_sold_value`, `avg_sold_value`, `total_sold_area`, `avg_sold_area`, `apartment_purchase_count`, `office_purchase_count`.
- **Categorical (5)**: `client_type`, `country`, `region`, `acquisition_purpose`, `referral_channel`.
- **Total Transformed Features**: `84` (10 numerical + 74 one-hot encoded categorical).

## 3. Limitations
- No income or net worth columns exist in raw data; `total_sold_value` and `avg_sold_value` represent observed transaction spend only.
- Full feature metadata is recorded in `reports/feature_dictionary.csv`.
