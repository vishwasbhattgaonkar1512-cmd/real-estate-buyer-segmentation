"""Feature engineering for Real Estate Buyer Segmentation & Investment Profiling."""

import pandas as pd


def build_customer_property_features(
    clients_df: pd.DataFrame, properties_df: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate Sold property transactions to the customer level and merge with clients."""
    sold = properties_df[properties_df["listing_status"] == "Sold"].copy()

    sold["is_apartment"] = (sold["unit_category"] == "Apartment").astype(int)
    sold["is_office"] = (sold["unit_category"] == "Office").astype(int)

    agg = (
        sold.groupby("client_ref", as_index=False)
        .agg(
            purchase_count=("listing_id", "count"),
            total_sold_value=("sale_price_numeric", "sum"),
            avg_sold_value=("sale_price_numeric", "mean"),
            total_sold_area=("floor_area_sqft", "sum"),
            avg_sold_area=("floor_area_sqft", "mean"),
            apartment_purchase_count=("is_apartment", "sum"),
            office_purchase_count=("is_office", "sum"),
        )
        .rename(columns={"client_ref": "client_id"})
    )

    merged = clients_df.merge(agg, on="client_id", how="left")

    fill_zero_cols = [
        "purchase_count",
        "total_sold_value",
        "avg_sold_value",
        "total_sold_area",
        "avg_sold_area",
        "apartment_purchase_count",
        "office_purchase_count",
    ]
    for col in fill_zero_cols:
        merged[col] = merged[col].fillna(0)

    merged["purchase_count"] = merged["purchase_count"].astype(int)
    merged["apartment_purchase_count"] = merged["apartment_purchase_count"].astype(int)
    merged["office_purchase_count"] = merged["office_purchase_count"].astype(int)

    # Binary encoding for loan_applied (Yes=1, No=0)
    merged["loan_applied_binary"] = (
        merged["loan_applied"].astype(str).str.strip().str.title() == "Yes"
    ).astype(int)

    return merged


def prepare_new_buyer_features(
    raw_clients_df: pd.DataFrame,
    raw_properties_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Prepare buyer-level features for new-data inference from raw or pre-engineered CSVs."""
    from src.data_cleaning import clean_clients, clean_properties
    from src.data_loader import CLIENT_REQUIRED_COLUMNS, PROPERTY_REQUIRED_COLUMNS, validate_columns
    from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    required_engineered = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    if required_engineered.issubset(raw_clients_df.columns):
        return raw_clients_df.copy()

    validate_columns(raw_clients_df, CLIENT_REQUIRED_COLUMNS, "uploaded clients")
    clients_clean, _ = clean_clients(raw_clients_df)

    if raw_properties_df is not None:
        validate_columns(raw_properties_df, PROPERTY_REQUIRED_COLUMNS, "uploaded properties")
        props_clean, _ = clean_properties(raw_properties_df)
    else:
        props_clean = pd.DataFrame(
            columns=PROPERTY_REQUIRED_COLUMNS + ["transaction_date_parsed", "sale_price_numeric"]
        )

    return build_customer_property_features(clients_clean, props_clean)

