"""
Universal dataset profiler.

Scans any pandas DataFrame and classifies every column automatically.
Returns a profile dict used by the preprocessor and dashboard.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _classify_column(
    series: pd.Series,
    n_rows: int,
    id_unique_threshold: float,
    high_missing_threshold: float,
    max_onehot_cardinality: int,
    id_column_hints: list | None = None,
    id_range_magnitude_threshold: float = 1000.0,
) -> str:
    """
    Classify a single column into one of these types:
        constant         — only one unique value → drop
        high_missing     — >60% missing → drop
        id               — nearly unique per row (IDs) → drop
        numeric          — continuous numeric
        binary_numeric   — exactly 2 unique numeric values
        binary_text      — exactly 2 unique text/object values
        categorical_low  — few unique text values (≤ max_onehot_cardinality)
        categorical_high — moderate unique text values (16–100)
        datetime         — parseable as dates
        text             — >100 unique string values → drop

    Column classification order (critical for correctness):
        1. constant / high_missing checks
        2. Name-hint fast-path → id  (explicit known ID column names)
        3. Float dtype → numeric     (before ID uniqueness check — float features
                                      like transaction_amount are never "id")
        4. Integer dtype             (with magnitude discriminator to distinguish
                                      financial integers from sequential IDs)
        5. Object/string branch      (numeric coerce → datetime → ID → categorical)
    """
    n_unique = series.nunique(dropna=True)
    missing_rate = series.isna().mean()

    if n_unique <= 1:
        return "constant"

    if missing_rate > high_missing_threshold:
        return "high_missing"

    # Name-hint fast-path: columns whose names are known ID identifiers are
    # always classified as "id" regardless of dtype. Checked before all other
    # dtype tests so that a customerid stored as int never becomes "numeric".
    if id_column_hints:
        col_lower = str(series.name).lower() if series.name is not None else ""
        for hint in id_column_hints:
            if hint.lower() == col_lower:
                return "id"

    # Float → always numeric. This check MUST precede the ID uniqueness test
    # because continuous floats (e.g. transaction_amount, income, lat/lon)
    # routinely have n_unique ≈ n_rows and would be wrongly dropped as IDs.
    if pd.api.types.is_float_dtype(series):
        return "numeric"

    # Integer dtype
    if pd.api.types.is_integer_dtype(series):
        if n_unique == 2:
            return "binary_numeric"
        if n_unique <= max_onehot_cardinality:
            return "categorical_low"
        # Range-magnitude discriminator:
        #   Financial integers (annual_spend: 500–2,000,000) have col_min > 1
        #   and a large max/min ratio → classify as numeric.
        #   Sequential ID integers (1..N) always have col_min == 1 → fall
        #   through to the ID uniqueness check below.
        col_vals = series.dropna()
        if len(col_vals) > 0:
            col_min = float(col_vals.min())
            col_max = float(col_vals.max())
            if col_min > 1 and col_max > 0 and (col_max / col_min) > id_range_magnitude_threshold:
                return "numeric"
        # Sequential integer ID check (e.g. row index 1..N)
        if n_rows > 20 and n_unique >= id_unique_threshold * n_rows:
            return "id"
        return "numeric"

    # Object / string dtype
    # Try coercing to numeric — handles string-encoded numbers (e.g. "1234.5")
    # and columns with a few blank/whitespace values (like IBM Telco TotalCharges)
    non_null = series.dropna()
    try:
        test = non_null.astype(str).str.strip()
        test = test[test != ""]
        if len(test) > 0:
            coerced = pd.to_numeric(test, errors="coerce")
            if coerced.notna().mean() >= 0.90:
                return "numeric"
    except Exception:
        pass

    # Try datetime BEFORE the ID uniqueness check. Without this ordering,
    # a datetime column with high cardinality (one unique timestamp per row)
    # would be dropped as "id" instead of kept as "datetime".
    sample = non_null.head(20)
    try:
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            pd.to_datetime(sample, errors="raise")
        return "datetime"
    except Exception:
        pass

    # ID-like string: nearly every row is unique (e.g., "cust-abc123" UUIDs)
    if n_rows > 20 and n_unique >= id_unique_threshold * n_rows:
        return "id"

    # Binary text
    if n_unique == 2:
        return "binary_text"

    # Categorical text
    if n_unique <= max_onehot_cardinality:
        return "categorical_low"

    if n_unique <= 100:
        return "categorical_high"

    # Too many unique string values — likely free text
    return "text"


def profile_dataset(
    df: pd.DataFrame,
    id_unique_threshold: float = 0.95,
    high_missing_threshold: float = 0.60,
    max_onehot_cardinality: int = 15,
    id_column_hints: list | None = None,
    id_range_magnitude_threshold: float = 1000.0,
) -> dict:
    """
    Profile every column in a DataFrame.

    Args:
        df: Raw DataFrame from the CSV loader.
        id_unique_threshold: Fraction of rows that triggers 'id' classification.
        high_missing_threshold: Missing rate above which a column is dropped.
        max_onehot_cardinality: Max unique values before switching from OHE
            to TargetEncoder.
        id_column_hints: Column names (case-insensitive) that are always
            classified as 'id' regardless of dtype. Passed from config
            intelligence.id_column_hints.
        id_range_magnitude_threshold: Integer columns with col_min > 1 and
            max/min > this threshold are classified as 'numeric' (not 'id').
            Catches financial integers like annual_spend. Default 1000.0.

    Returns:
        dict with keys:
            n_rows          — int
            n_cols          — int
            col_types       — dict {col_name: type_string}
            missing_rates   — dict {col_name: float} for cols with any missing
            kept_cols       — list of columns that will be used as features
            dropped_cols    — list of columns that will be dropped
            numeric_cols    — list
            binary_cols     — list (both binary_numeric and binary_text)
            low_cat_cols    — list
            high_cat_cols   — list
            datetime_cols   — list
    """
    n_rows = len(df)
    col_types: dict[str, str] = {}

    for col in df.columns:
        col_types[col] = _classify_column(
            df[col],
            n_rows=n_rows,
            id_unique_threshold=id_unique_threshold,
            high_missing_threshold=high_missing_threshold,
            max_onehot_cardinality=max_onehot_cardinality,
            id_column_hints=id_column_hints,
            id_range_magnitude_threshold=id_range_magnitude_threshold,
        )

    drop_types = {"constant", "high_missing", "id", "text"}
    dropped_cols = [c for c, t in col_types.items() if t in drop_types]
    kept_cols = [c for c, t in col_types.items() if t not in drop_types]

    missing_rates = {
        col: round(float(df[col].isna().mean()), 4)
        for col in df.columns
        if df[col].isna().any()
    }

    profile = {
        "n_rows": n_rows,
        "n_cols": len(df.columns),
        "col_types": col_types,
        "missing_rates": missing_rates,
        "kept_cols": kept_cols,
        "dropped_cols": dropped_cols,
        "numeric_cols": [c for c, t in col_types.items() if t == "numeric"],
        "binary_cols": [c for c, t in col_types.items()
                        if t in ("binary_numeric", "binary_text")],
        "low_cat_cols": [c for c, t in col_types.items() if t == "categorical_low"],
        "high_cat_cols": [c for c, t in col_types.items() if t == "categorical_high"],
        "datetime_cols": [c for c, t in col_types.items() if t == "datetime"],
    }

    logger.info(
        f"Profile: {n_rows} rows, {len(df.columns)} cols | "
        f"kept={len(kept_cols)}, dropped={len(dropped_cols)} "
        f"({', '.join(dropped_cols[:5])}{'...' if len(dropped_cols) > 5 else ''})"
    )

    return profile
