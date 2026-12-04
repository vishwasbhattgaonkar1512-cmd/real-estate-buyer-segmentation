"""Preprocessing pipeline with ColumnTransformer, SimpleImputer, OneHotEncoder, and Scalers."""

from pathlib import Path
from typing import List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "age",
    "satisfaction_score",
    "loan_applied_binary",
    "purchase_count",
    "total_sold_value",
    "avg_sold_value",
    "total_sold_area",
    "avg_sold_area",
    "apartment_purchase_count",
    "office_purchase_count",
]

CATEGORICAL_FEATURES: List[str] = [
    "client_type",
    "region",
    "acquisition_purpose",
    "referral_channel",
    "country",
]


def build_preprocessing_pipeline(scaler_type: str = "standard") -> ColumnTransformer:
    """Build a reusable scikit-learn ColumnTransformer for numeric and categorical features."""
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError("scaler_type must be 'standard' or 'minmax'")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def fit_transform_features(
    df: pd.DataFrame, scaler_type: str = "standard"
) -> Tuple[np.ndarray, ColumnTransformer, List[str]]:
    """Fit preprocessing pipeline on training data and return transformed matrix."""
    preprocessor = build_preprocessing_pipeline(scaler_type=scaler_type)
    X = preprocessor.fit_transform(df)
    feature_names = list(preprocessor.get_feature_names_out())
    return X, preprocessor, feature_names


def transform_new_data(df: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    """Transform new customer data using an already-fitted preprocessing pipeline."""
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"New data is missing required feature columns: {missing}")
    return preprocessor.transform(df)


def save_preprocessor(preprocessor: ColumnTransformer, filepath: Path | str) -> None:
    """Persist fitted preprocessing pipeline to disk."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, filepath)


def load_preprocessor(filepath: Path | str) -> ColumnTransformer:
    """Load fitted preprocessing pipeline from disk."""
    return joblib.load(filepath)
