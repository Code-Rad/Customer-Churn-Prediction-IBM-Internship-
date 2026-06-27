"""
Cached data loading utilities for the Streamlit dashboard.

All functions use @st.cache_data or @st.cache_resource so data is loaded
once per session and shared across all dashboard pages.

Artefacts loaded (all from data/processed/):
    evaluation_report.json  — scalar metrics per model
    model_comparison.csv    — summary table sorted by ROC-AUC
    test_predictions.csv    — risk-tiered predictions on the test set
    shap_summary.json       — global SHAP feature importance
    shap_values.npy         — full SHAP values matrix (n_samples × n_features)
    shap_feature_names.json — feature name list
    roc_curves.json         — ROC/PR curve coordinates per model
    pipeline_meta.json      — best model name + threshold
    preprocessors.joblib    — fitted FeatureEngineer + ColumnTransformers
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Resolve project root relative to this file's location
_ROOT = Path(__file__).parent.parent
_PROCESSED = _ROOT / "data" / "processed"
_MODELS_DIR = _ROOT / "data" / "models"


def _p(filename: str) -> Path:
    return _PROCESSED / filename


@st.cache_data
def load_evaluation_report() -> dict:
    with open(_p("evaluation_report.json")) as f:
        return json.load(f)


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(_p("model_comparison.csv"))


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(_p("test_predictions.csv"))


@st.cache_data
def load_shap_summary() -> dict:
    with open(_p("shap_summary.json")) as f:
        return json.load(f)


@st.cache_data
def load_shap_values() -> tuple[np.ndarray, list[str]]:
    """Returns (shap_values matrix, feature_names list)."""
    shap_vals = np.load(_p("shap_values.npy"))
    with open(_p("shap_feature_names.json")) as f:
        feat_names = json.load(f)
    return shap_vals, feat_names


@st.cache_data
def load_roc_curves() -> dict:
    with open(_p("roc_curves.json")) as f:
        return json.load(f)


@st.cache_data
def load_pipeline_meta() -> dict:
    with open(_p("pipeline_meta.json")) as f:
        return json.load(f)


@st.cache_resource
def load_preprocessors() -> dict:
    return joblib.load(_p("preprocessors.joblib"))


@st.cache_resource
def load_best_model():
    meta = load_pipeline_meta()
    best = meta["best_model"]
    return joblib.load(_MODELS_DIR / f"{best}_best.joblib")


def load_config_obj():
    """Load the project config (not cached — cheap and avoids stale reads)."""
    import sys
    sys.path.insert(0, str(_ROOT))
    from src.utils.config import load_config
    return load_config()


# ---------------------------------------------------------------------------
# Derived helpers used across multiple pages
# ---------------------------------------------------------------------------

def tier_color_map() -> dict[str, str]:
    return {
        "Low": "#2ECC71",       # green
        "Medium": "#F39C12",    # amber
        "High": "#E74C3C",      # red
        "Critical": "#8B0000",  # dark red
    }


def format_currency(value: float, currency: str = "USD") -> str:
    symbol = "$" if currency == "USD" else currency
    return f"{symbol}{value:,.0f}"
