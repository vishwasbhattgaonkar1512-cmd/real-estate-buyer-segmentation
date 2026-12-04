# Feature Selection Report

- **Selected Features**: 10 numerical + 5 categorical = 84 post-encoding features.
- **Excluded Columns**: `client_id`, `first_name`, `last_name`, `date_of_birth` (replaced by `age`), `gender` (excluded from clustering), `loan_applied` (replaced by `loan_applied_binary`).
- **Trade-off**: Retaining `region` (57 categories) and `country` (10 categories) preserves geographic signal but expands dimensionality to 84, which explains the modest Euclidean Silhouette Score (`0.1203`).
