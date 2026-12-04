"""Shared data and model loading helpers for Streamlit pages."""

import json
from pathlib import Path
from typing import Tuple
import pandas as pd
import streamlit as st

from src.clustering import load_kmeans
from src.preprocessing import load_preprocessor

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


@st.cache_data
def load_segmented_data() -> pd.DataFrame:
    path = ROOT_DIR / "data" / "processed" / "customer_segments.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_cluster_profiles() -> pd.DataFrame:
    path = ROOT_DIR / "data" / "processed" / "cluster_profiles.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_evaluation_metrics() -> pd.DataFrame:
    path = ROOT_DIR / "data" / "reports" / "cluster_evaluation.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_saved_models() -> Tuple[object, object, dict]:
    preprocessor = load_preprocessor(ROOT_DIR / "models" / "preprocessing_pipeline.pkl")
    kmeans = load_kmeans(ROOT_DIR / "models" / "kmeans_model.pkl")
    with open(ROOT_DIR / "models" / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return preprocessor, kmeans, metadata
