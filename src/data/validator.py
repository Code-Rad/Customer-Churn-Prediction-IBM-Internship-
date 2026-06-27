import pandas as pd
from src.utils.config import _DotDict
from src.utils.logger import get_logger
from src.data.loader import EXPECTED_COLUMNS

logger = get_logger(__name__)


def validate_data(df: pd.DataFrame, cfg: _DotDict) -> dict:
    report = {}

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

    blank_total_charges = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
    report["blank_total_charges"] = blank_total_charges

    logger.info(f"Validation: schema_ok={report['schema_ok']}, "
                f"rows={report['row_count']}, churn_rate={report.get('churn_rate', 'N/A')}, "
                f"blank_TotalCharges={blank_total_charges}")
    return report
