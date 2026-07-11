"""
Auto-detects the churn target column in any customer dataset.

Scoring criteria (highest score wins):
  1. Column name matches known churn-related hints
  2. Column is binary (exactly 2 unique values)
  3. Positive rate falls in the typical churn range (5%–60%)
  4. Values look like Yes/No, True/False, 1/0, churned/active, etc.
"""

from __future__ import annotations

import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

_POSITIVE_VALUE_HINTS = {
    "yes", "true", "y", "1", "t", "churned", "left", "cancelled",
    "canceled", "lapsed", "attrited", "exited", "defected",
}


def _positive_rate(series: pd.Series) -> float:
    """Estimate the positive (churn=True) rate for a binary column."""
    counts = series.value_counts(normalize=True, dropna=True)
    if len(counts) != 2:
        return -1.0

    # Pick the value most likely to mean "churned = True"
    for val in counts.index:
        if str(val).strip().lower() in _POSITIVE_VALUE_HINTS:
            return float(counts[val])

    # If no clear positive label, return the smaller fraction
    return float(counts.min())


def detect_churn_column(
    df: pd.DataFrame,
    hints: list[str] | None = None,
    churn_rate_min: float = 0.05,
    churn_rate_max: float = 0.60,
) -> str | None:
    """
    Find the most likely churn indicator column in a DataFrame.

    Args:
        df: Raw DataFrame (before any processing).
        hints: List of substrings that suggest a churn column name
               (case-insensitive). Falls back to default list if None.
        churn_rate_min: Minimum plausible churn rate.
        churn_rate_max: Maximum plausible churn rate.

    Returns:
        Column name string, or None if no confident candidate found.
    """
    if hints is None:
        hints = [
            "churn", "churned", "attrition", "left", "cancel",
            "cancelled", "dropout", "exit", "lapsed", "defect",
        ]

    candidates: list[tuple[float, str]] = []

    for col in df.columns:
        series = df[col].dropna()
        if len(series) == 0:
            continue

        n_unique = series.nunique()
        if n_unique != 2:
            continue

        score = 0.0

        # Name hint match
        col_lower = col.lower()
        for hint in hints:
            if hint in col_lower:
                score += 3.0
                break

        # Positive rate in plausible range
        rate = _positive_rate(series)
        if churn_rate_min <= rate <= churn_rate_max:
            score += 2.0
        elif rate > churn_rate_max:
            score -= 1.0

        # Values look like churn indicators
        for val in series.unique():
            if str(val).strip().lower() in _POSITIVE_VALUE_HINTS:
                score += 1.5
                break

        if score > 0:
            candidates.append((score, col))

    if not candidates:
        logger.warning("No churn column detected automatically.")
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_col = candidates[0]

    logger.info(
        f"Churn column detected: '{best_col}' "
        f"(score={best_score:.1f}, "
        f"positive_rate={_positive_rate(df[best_col].dropna()):.3f})"
    )
    return best_col


def detect_id_column(
    df: pd.DataFrame,
    hints: list[str] | None = None,
    id_unique_threshold: float = 0.95,
) -> str | None:
    """
    Find the most likely customer ID column.

    Args:
        df: Raw DataFrame.
        hints: Substrings that suggest an ID column name.
        id_unique_threshold: Fraction of rows that are unique to qualify as ID.

    Returns:
        Column name string, or None if no candidate found.
    """
    if hints is None:
        hints = [
            "id", "customerid", "userid", "customer_id", "user_id",
            "account_id", "client_id", "memberid",
        ]

    n_rows = len(df)
    candidates: list[tuple[float, str]] = []

    for col in df.columns:
        series = df[col].dropna()
        n_unique = series.nunique()

        score = 0.0

        col_lower = col.lower().replace(" ", "").replace("_", "")
        for hint in hints:
            hint_clean = hint.lower().replace("_", "")
            if hint_clean in col_lower or col_lower == hint_clean:
                score += 3.0
                break

        if n_unique >= id_unique_threshold * n_rows:
            score += 2.0

        if score > 0:
            candidates.append((score, col))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_col = candidates[0]
    logger.info(f"ID column detected: '{best_col}'")
    return best_col


def encode_target(series: pd.Series) -> pd.Series:
    """
    Convert a churn column to binary int (1 = churned, 0 = stayed).

    Handles: Yes/No, True/False, 1/0, churned/active, etc.
    """
    cleaned = series.dropna().astype(str).str.strip().str.lower()
    unique_vals = cleaned.unique()

    for val in unique_vals:
        if val in _POSITIVE_VALUE_HINTS:
            mapping = {v: (1 if v in _POSITIVE_VALUE_HINTS else 0) for v in unique_vals}
            return series.astype(str).str.strip().str.lower().map(mapping)

    # Fall back: sort unique values, map larger → 1
    sorted_vals = sorted(unique_vals)
    mapping = {sorted_vals[0]: 0, sorted_vals[-1]: 1}
    return series.astype(str).str.strip().str.lower().map(mapping)
