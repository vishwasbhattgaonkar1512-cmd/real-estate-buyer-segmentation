"""Data loading utilities for Real Estate Buyer Segmentation & Investment Profiling."""

from pathlib import Path
from typing import Tuple
import pandas as pd

CLIENT_REQUIRED_COLUMNS = [
    "client_id",
    "client_type",
    "first_name",
    "last_name",
    "date_of_birth",
    "gender",
    "country",
    "region",
    "acquisition_purpose",
    "satisfaction_score",
    "loan_applied",
    "referral_channel",
]

PROPERTY_REQUIRED_COLUMNS = [
    "listing_id",
    "tower_number",
    "transaction_date",
    "unit_category",
    "unit_number",
    "floor_area_sqft",
    "sale_price",
    "listing_status",
    "client_ref",
]


def resolve_data_path(filename: str, base_dir: Path | str | None = None) -> Path:
    """Resolve path to a raw data file, checking data/raw/ and workspace root."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    candidates = [root / "data" / "raw" / filename, root / filename]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}' in {[str(c) for c in candidates]}"
    )


def validate_columns(df: pd.DataFrame, required_columns: list[str], name: str) -> None:
    """Validate that a DataFrame contains all required columns."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_clients(
    filepath: Path | str | None = None, base_dir: Path | str | None = None
) -> pd.DataFrame:
    """Load and validate the raw clients dataset."""
    path = Path(filepath) if filepath else resolve_data_path("clients.csv", base_dir)
    df = pd.read_csv(path)
    validate_columns(df, CLIENT_REQUIRED_COLUMNS, "clients.csv")
    return df


def load_properties(
    filepath: Path | str | None = None, base_dir: Path | str | None = None
) -> pd.DataFrame:
    """Load and validate the raw properties dataset."""
    path = Path(filepath) if filepath else resolve_data_path("properties.csv", base_dir)
    df = pd.read_csv(path)
    validate_columns(df, PROPERTY_REQUIRED_COLUMNS, "properties.csv")
    return df


def load_datasets(
    base_dir: Path | str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both clients and properties datasets."""
    return load_clients(base_dir=base_dir), load_properties(base_dir=base_dir)
