"""
Data validation for the Customer Churn Prediction System.

Validates the raw DataFrame against expected schema, checks for nulls,
duplicates, class distribution, and known data quality issues specific
to the IBM Telco dataset (e.g. TotalCharges blank rows).
"""

import pandas as pd
from src.utils.config import _DotDict
from src.utils.logger import get_logger
from src.data.loader import EXPECTED_COLUMNS

logger = get_logger(__name__)


def validate_data(df: pd.DataFrame, cfg: _DotDict) -> dict:
    """
    Run data quality checks and return a validation report.

    Checks performed:
        - Schema: all 21 expected columns present
        - Duplicate rows
        - Null values per column
        - Target class distribution
        - Blank TotalCharges rows (known issue: 11 rows contain whitespace)

    Args:
        df:  Raw DataFrame from load_raw_data().
        cfg: Project configuration object from load_config().

    Returns:
        dict: Validation report with keys:
            schema_ok (bool), missing_columns (list), row_count (int),
            duplicate_count (int), churn_rate (float), churn_count (int),
            stay_count (int), null_counts (dict), blank_total_charges (int).
    """
    report: dict = {}

    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    report["schema_ok"] = len(missing_cols) == 0
    report["missing_columns"] = list(missing_cols)
    report["row_count"] = len(df)
    report["duplicate_count"] = int(df.duplicated().sum())

    target = cfg.dataset.target_column
    if target in df.columns:
        churn_rate = (df[target] == "Yes").mean()
        report["churn_rate"] = round(float(churn_rate), 4)
        report["churn_count"] = int((df[target] == "Yes").sum())
        report["stay_count"] = int((df[target] == "No").sum())

    null_counts = df.isnull().sum()
    report["null_counts"] = null_counts[null_counts > 0].to_dict()

    # Known issue: 11 rows have TotalCharges as whitespace (not NaN)
    blank_total_charges = int(
        (df["TotalCharges"].astype(str).str.strip() == "").sum()
    )
    report["blank_total_charges"] = blank_total_charges

    logger.info(
        f"Validation: schema_ok={report['schema_ok']}, "
        f"rows={report['row_count']}, "
        f"churn_rate={report.get('churn_rate', 'N/A')}, "
        f"blank_TotalCharges={blank_total_charges}, "
        f"duplicates={report['duplicate_count']}"
    )
    return report
