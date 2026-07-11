"""
Universal data validator.

Runs quality checks on any loaded DataFrame and returns a report.
No hardcoded column names — works with any dataset.
"""

from __future__ import annotations

import pandas as pd
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_data(df: pd.DataFrame, cfg: _DotDict) -> dict:
    """
    Run data quality checks on any DataFrame.

    Args:
        df:  Raw DataFrame.
        cfg: Project configuration object.

    Returns:
        dict with keys:
            row_count (int), col_count (int), duplicate_count (int),
            churn_rate (float|None), churn_count (int|None),
            stay_count (int|None), missing_rates (dict),
            quality_score (float 0–1 — higher is better)
    """
    report: dict = {}
    report["row_count"] = len(df)
    report["col_count"] = len(df.columns)
    report["duplicate_count"] = int(df.duplicated().sum())

    target = cfg.dataset.target_column
    if target in df.columns:
        from src.intelligence.churn_detector import encode_target
        y = encode_target(df[target])
        valid_mask = y.notna()
        report["churn_rate"] = round(float(y[valid_mask].mean()), 4)
        report["churn_count"] = int(y[valid_mask].sum())
        report["stay_count"] = int((y[valid_mask] == 0).sum())
    else:
        report["churn_rate"] = None
        report["churn_count"] = None
        report["stay_count"] = None

    missing = df.isnull().mean()
    report["missing_rates"] = {
        col: round(float(rate), 4)
        for col, rate in missing.items()
        if rate > 0
    }

    # Quality score: penalise high missing rates and duplicates
    avg_missing = float(missing.mean())
    dup_rate = report["duplicate_count"] / max(len(df), 1)
    report["quality_score"] = round(max(0.0, 1.0 - avg_missing - dup_rate), 4)

    logger.info(
        f"Validation — rows={report['row_count']}, cols={report['col_count']}, "
        f"churn_rate={report.get('churn_rate', 'N/A')}, "
        f"duplicates={report['duplicate_count']}, "
        f"quality={report['quality_score']}"
    )
    return report
