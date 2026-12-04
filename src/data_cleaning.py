"""Data cleaning, validation, and data-quality reporting for Real Estate Buyer Intelligence."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


REFERENCE_DATE = pd.Timestamp("2025-12-31")


def parse_currency(series: pd.Series) -> pd.Series:
    """Convert formatted currency strings (e.g., '$300,385.62') to numeric floats."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date formats (e.g., MM-DD-YYYY and M/D/YYYY) consistently."""
    return pd.to_datetime(series, format="mixed", dayfirst=False, errors="coerce")


def compute_age(dob_series: pd.Series, ref_date: pd.Timestamp = REFERENCE_DATE) -> pd.Series:
    """Compute customer age in years relative to a consistent reference date."""
    age = (ref_date - dob_series).dt.days / 365.25
    return age.round(1)


def detect_outliers_iqr(series: pd.Series) -> Dict[str, Any]:
    """Detect outliers using the 1.5 * IQR rule."""
    valid = series.dropna()
    if valid.empty:
        return {"count": 0, "lower_bound": None, "upper_bound": None}
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = valid[(valid < lower) | (valid > upper)]
    return {
        "count": int(len(outliers)),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
    }


def clean_clients(df: pd.DataFrame, ref_date: pd.Timestamp = REFERENCE_DATE) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean and validate the clients dataset."""
    raw_rows = len(df)
    cleaned = df.copy()

    # Strip whitespace from string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["nan", "None", ""]), col] = np.nan

    # Remove duplicate client_id entries
    dup_id_count = int(cleaned.duplicated(subset=["client_id"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["client_id"], keep="first")

    # Parse dates and compute age
    cleaned["date_of_birth_parsed"] = parse_mixed_dates(cleaned["date_of_birth"])
    invalid_dob_count = int(cleaned["date_of_birth_parsed"].isna().sum())
    cleaned["age"] = compute_age(cleaned["date_of_birth_parsed"], ref_date=ref_date)

    # Validate age range (18 to 105)
    invalid_age_mask = (cleaned["age"] < 18) | (cleaned["age"] > 105)
    invalid_age_count = int(invalid_age_mask.sum())
    if invalid_age_count > 0:
        median_age = cleaned.loc[~invalid_age_mask, "age"].median()
        cleaned.loc[invalid_age_mask, "age"] = median_age

    # Normalize categorical labels while preserving original values
    cleaned["client_type"] = cleaned["client_type"].str.title()
    cleaned["acquisition_purpose"] = cleaned["acquisition_purpose"].str.title()
    cleaned["loan_applied"] = cleaned["loan_applied"].str.title()
    cleaned["referral_channel"] = cleaned["referral_channel"].str.title()
    cleaned["gender"] = cleaned["gender"].str.upper()

    # Documented semantic mapping (PRD: Corporate/Personal use vs Dataset: Company/Home)
    cleaned["client_type_prd"] = cleaned["client_type"].replace({"Company": "Corporate"})
    cleaned["acquisition_purpose_prd"] = cleaned["acquisition_purpose"].replace(
        {"Home": "Personal use"}
    )

    # Validate satisfaction_score (expected 1-5)
    cleaned["satisfaction_score"] = pd.to_numeric(
        cleaned["satisfaction_score"], errors="coerce"
    )
    invalid_sat = int(
        ((cleaned["satisfaction_score"] < 1) | (cleaned["satisfaction_score"] > 5)).sum()
    )

    report = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(cleaned),
        "columns": list(cleaned.columns),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_client_ids_removed": dup_id_count,
        "unique_client_ids": int(cleaned["client_id"].nunique()),
        "invalid_birth_dates": invalid_dob_count,
        "invalid_ages_imputed": invalid_age_count,
        "invalid_satisfaction_scores": invalid_sat,
        "age_outliers_iqr": detect_outliers_iqr(cleaned["age"]),
    }
    return cleaned, report


def clean_properties(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean and validate the properties dataset."""
    raw_rows = len(df)
    cleaned = df.copy()

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["nan", "None", ""]), col] = np.nan

    dup_listing_count = int(cleaned.duplicated(subset=["listing_id"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["listing_id"], keep="first")

    cleaned["transaction_date_parsed"] = parse_mixed_dates(cleaned["transaction_date"])
    invalid_tx_dates = int(cleaned["transaction_date_parsed"].isna().sum())

    cleaned["sale_price_numeric"] = parse_currency(cleaned["sale_price"])
    invalid_prices = int(cleaned["sale_price_numeric"].isna().sum())

    cleaned["floor_area_sqft"] = pd.to_numeric(
        cleaned["floor_area_sqft"], errors="coerce"
    )
    cleaned["listing_status"] = cleaned["listing_status"].str.title()
    cleaned["unit_category"] = cleaned["unit_category"].str.title()

    sold_count = int((cleaned["listing_status"] == "Sold").sum())
    available_count = int((cleaned["listing_status"] == "Available").sum())
    missing_client_ref = int(cleaned["client_ref"].isna().sum())

    report = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(cleaned),
        "columns": list(cleaned.columns),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_listing_ids_removed": dup_listing_count,
        "unique_listing_ids": int(cleaned["listing_id"].nunique()),
        "invalid_transaction_dates": invalid_tx_dates,
        "invalid_sale_prices": invalid_prices,
        "sold_listings": sold_count,
        "available_listings": available_count,
        "missing_client_ref": missing_client_ref,
        "sale_price_outliers_iqr": detect_outliers_iqr(cleaned["sale_price_numeric"]),
        "floor_area_outliers_iqr": detect_outliers_iqr(cleaned["floor_area_sqft"]),
    }
    return cleaned, report


def validate_relationships(
    clients_df: pd.DataFrame, properties_df: pd.DataFrame
) -> Dict[str, Any]:
    """Validate client_id <-> client_ref relationship between clients and properties."""
    client_ids = set(clients_df["client_id"].dropna())
    sold_refs = set(
        properties_df.loc[properties_df["listing_status"] == "Sold", "client_ref"].dropna()
    )
    all_refs = set(properties_df["client_ref"].dropna())

    orphan_refs = sorted(all_refs - client_ids)
    clients_without_sold = sorted(client_ids - sold_refs)

    return {
        "total_clients": len(client_ids),
        "clients_with_sold_properties": len(client_ids & sold_refs),
        "clients_without_sold_properties": len(clients_without_sold),
        "orphan_client_refs_in_properties": len(orphan_refs),
    }


def run_cleaning_pipeline(
    clients_df: pd.DataFrame,
    properties_df: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full cleaning and validation pipeline and optionally save outputs."""
    clean_c, c_report = clean_clients(clients_df)
    clean_p, p_report = clean_properties(properties_df)
    rel_report = validate_relationships(clean_c, clean_p)

    full_report = {
        "clients": c_report,
        "properties": p_report,
        "relationships": rel_report,
    }

    if output_dir:
        out = Path(output_dir)
        (out / "processed").mkdir(parents=True, exist_ok=True)
        (out / "reports").mkdir(parents=True, exist_ok=True)
        clean_c.to_csv(out / "processed" / "clients_cleaned.csv", index=False)
        clean_p.to_csv(out / "processed" / "properties_cleaned.csv", index=False)
        with open(out / "reports" / "data_quality_report.json", "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)

    return clean_c, clean_p, full_report
