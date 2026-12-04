"""Unit and integration tests for Real Estate Buyer Segmentation & Investment Profiling."""

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    load_kmeans,
    predict_kmeans,
    save_kmeans,
    train_hierarchical,
    train_kmeans,
)
from src.data_cleaning import clean_clients, clean_properties, parse_currency, parse_mixed_dates
from src.data_loader import validate_columns
from src.evaluation import evaluate_cluster_stability, evaluate_kmeans_range
from src.feature_engineering import build_customer_property_features
from src.preprocessing import fit_transform_features, load_preprocessor, save_preprocessor, transform_new_data
from src.profiling import profile_clusters


def _sample_clients() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "client_id": "C0001",
                "client_type": "Individual",
                "first_name": "Alice",
                "last_name": "Smith",
                "date_of_birth": "05-11-1980",
                "gender": "F",
                "country": "USA",
                "region": "California",
                "acquisition_purpose": "Home",
                "satisfaction_score": 4,
                "loan_applied": "Yes",
                "referral_channel": "Website",
            },
            {
                "client_id": "C0002",
                "client_type": "Company",
                "first_name": "Acme",
                "last_name": "Co",
                "date_of_birth": "11/26/1975",
                "gender": "M",
                "country": "UK",
                "region": "England",
                "acquisition_purpose": "Investment",
                "satisfaction_score": 5,
                "loan_applied": "No",
                "referral_channel": "Agency",
            },
            {
                "client_id": "C0002",  # Duplicate
                "client_type": "Company",
                "first_name": "Acme",
                "last_name": "Co",
                "date_of_birth": "11/26/1975",
                "gender": "M",
                "country": "UK",
                "region": "England",
                "acquisition_purpose": "Investment",
                "satisfaction_score": 5,
                "loan_applied": "No",
                "referral_channel": "Agency",
            },
            {
                "client_id": "C0003",
                "client_type": "Individual",
                "first_name": "Bob",
                "last_name": "Lee",
                "date_of_birth": "8/19/1990",
                "gender": "M",
                "country": "Canada",
                "region": "Ontario",
                "acquisition_purpose": "Home",
                "satisfaction_score": 2,
                "loan_applied": "Yes",
                "referral_channel": "Client",
            },
            {
                "client_id": "C0004",
                "client_type": "Individual",
                "first_name": "Clara",
                "last_name": "Zone",
                "date_of_birth": "01-01-1965",
                "gender": "F",
                "country": "USA",
                "region": "Nevada",
                "acquisition_purpose": "Investment",
                "satisfaction_score": 5,
                "loan_applied": "No",
                "referral_channel": "Website",
            },
        ]
    )


def _sample_properties() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "listing_id": 1001,
                "tower_number": 1,
                "transaction_date": "01-01-2024",
                "unit_category": "Apartment",
                "unit_number": 12,
                "floor_area_sqft": 1000.0,
                "sale_price": "$300,000.00",
                "listing_status": "Sold",
                "client_ref": "C0001",
            },
            {
                "listing_id": 1002,
                "tower_number": 2,
                "transaction_date": "02-01-2024",
                "unit_category": "Office",
                "unit_number": 5,
                "floor_area_sqft": 1500.0,
                "sale_price": "$500,000.00",
                "listing_status": "Sold",
                "client_ref": "C0002",
            },
            {
                "listing_id": 1003,
                "tower_number": 3,
                "transaction_date": "03-01-2024",
                "unit_category": "Apartment",
                "unit_number": 8,
                "floor_area_sqft": 800.0,
                "sale_price": "$250,000.00",
                "listing_status": "Available",
                "client_ref": None,
            },
        ]
    )


def test_currency_and_date_parsing():
    prices = parse_currency(pd.Series(["$300,385.62", "$1,200.00", "invalid"]))
    assert prices.iloc[0] == pytest.approx(300385.62)
    assert prices.iloc[1] == pytest.approx(1200.0)
    assert np.isnan(prices.iloc[2])

    dates = parse_mixed_dates(pd.Series(["05-11-1968", "11/26/1962", "bad-date"]))
    assert pd.notna(dates.iloc[0])
    assert pd.notna(dates.iloc[1])
    assert pd.isna(dates.iloc[2])


def test_validate_columns_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        validate_columns(df, ["a", "b"], "test_df")


def test_cleaning_and_feature_engineering():
    c_clean, c_rep = clean_clients(_sample_clients())
    p_clean, p_rep = clean_properties(_sample_properties())

    assert c_rep["duplicate_client_ids_removed"] == 1
    assert len(c_clean) == 4
    assert p_rep["sold_listings"] == 2
    assert p_rep["available_listings"] == 1

    merged = build_customer_property_features(c_clean, p_clean)
    assert len(merged) == 4
    # C0003 has no sold properties -> 0
    c3 = merged[merged["client_id"] == "C0003"].iloc[0]
    assert c3["purchase_count"] == 0
    assert c3["total_sold_value"] == 0.0


def test_preprocessing_clustering_and_persistence(tmp_path):
    c_clean, _ = clean_clients(_sample_clients())
    p_clean, _ = clean_properties(_sample_properties())
    merged = build_customer_property_features(c_clean, p_clean)

    X, preproc, _ = fit_transform_features(merged, scaler_type="standard")
    assert X.shape[0] == 4

    kmeans, k_labels = train_kmeans(X, n_clusters=2, random_state=42)
    _, h_labels = train_hierarchical(X, n_clusters=2)
    assert len(k_labels) == 4
    assert len(h_labels) == 4

    eval_df = evaluate_kmeans_range(X, k_range=range(2, 4))
    assert not eval_df.empty
    ari = evaluate_cluster_stability(X, n_clusters=2)
    assert 0.0 <= ari <= 1.0

    # Persistence & prediction with unknown category
    pre_path = tmp_path / "pre.pkl"
    km_path = tmp_path / "km.pkl"
    save_preprocessor(preproc, pre_path)
    save_kmeans(kmeans, km_path)

    loaded_pre = load_preprocessor(pre_path)
    loaded_km = load_kmeans(km_path)

    new_row = merged.iloc[[0]].copy()
    new_row["country"] = "UnknownCountry"
    X_new = transform_new_data(new_row, loaded_pre)
    preds = predict_kmeans(loaded_km, X_new)
    assert len(preds) == 1

    merged["cluster"] = k_labels
    prof = profile_clusters(merged)
    assert len(prof) == 2


def test_prepare_new_buyer_features_and_saved_artifacts():
    from pathlib import Path
    from src.feature_engineering import prepare_new_buyer_features
    from src.preprocessing import NUMERIC_FEATURES, CATEGORICAL_FEATURES, load_preprocessor, transform_new_data
    from src.clustering import load_kmeans, predict_kmeans

    raw_c = _sample_clients()
    raw_p = _sample_properties()

    # Edge cases: buyer with no sold properties (C0004), missing/invalid date, missing loan_applied, unknown category
    raw_c.loc[raw_c["client_id"] == "C0002", "date_of_birth"] = "not-a-date"
    raw_c.loc[raw_c["client_id"] == "C0003", "loan_applied"] = None
    raw_c.loc[raw_c["client_id"] == "C0001", "country"] = "UnknownLand"

    # Multi-property buyer: add second sold property for C0001
    extra_prop = raw_p.iloc[[0]].copy()
    extra_prop["listing_id"] = 9999
    extra_prop["unit_category"] = "Office"
    extra_prop["sale_price"] = "$200,000.00"
    extra_prop["floor_area_sqft"] = 800.0
    raw_p_multi = pd.concat([raw_p, extra_prop], ignore_index=True)

    feat = prepare_new_buyer_features(raw_c, raw_p_multi)
    expected_nine = [
        "age", "apartment_purchase_count", "avg_sold_area", "avg_sold_value",
        "loan_applied_binary", "office_purchase_count", "purchase_count",
        "total_sold_area", "total_sold_value",
    ]
    for col in expected_nine:
        assert col in feat.columns

    # Multi-property buyer check
    c1 = feat[feat["client_id"] == "C0001"].iloc[0]
    assert c1["purchase_count"] == 2
    assert c1["apartment_purchase_count"] == 1
    assert c1["office_purchase_count"] == 1
    assert c1["total_sold_value"] == 500000.0

    # Buyer with no sold properties
    c4 = feat[feat["client_id"] == "C0004"].iloc[0]
    assert c4["purchase_count"] == 0
    assert c4["total_sold_value"] == 0.0

    # Predict using actual saved artifacts if present
    pre_path = Path("models/preprocessing_pipeline.pkl")
    km_path = Path("models/kmeans_model.pkl")
    if pre_path.exists() and km_path.exists():
        pre = load_preprocessor(pre_path)
        km = load_kmeans(km_path)
        X_new = transform_new_data(feat, pre)
        assert X_new.shape[1] == km.n_features_in_
        preds = predict_kmeans(km, X_new)
        assert len(preds) == len(feat)

    # Clients-only (no properties uploaded)
    feat_no_props = prepare_new_buyer_features(raw_c, None)
    assert (feat_no_props["purchase_count"] == 0).all()

    # Invalid file / missing join key
    bad_clients = raw_c.drop(columns=["client_id"])
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_new_buyer_features(bad_clients, raw_p)


def test_canonical_segment_mapping():
    from src.profiling import CANONICAL_SEGMENT_NAMES, assign_segment_name

    assert len(CANONICAL_SEGMENT_NAMES) == 4
    assert len(set(CANONICAL_SEGMENT_NAMES.values())) == 4
    for cid, expected_name in CANONICAL_SEGMENT_NAMES.items():
        prof = {
            "cluster": cid,
            "dominant_client_type": "Individual",
            "dominant_acquisition_purpose": "Home",
            "loan_applied_pct": 35.0,
            "avg_age": 55.0,
            "avg_purchase_count": 3.5,
        }
        assert assign_segment_name(prof) == expected_name


