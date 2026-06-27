"""
Raw data loader for the Customer Churn Prediction System.

Reads the IBM Telco Customer Churn CSV from the path specified in config.yaml.
The raw file is never modified — all transformations happen downstream.
"""

import pandas as pd
from pathlib import Path
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_COLUMNS: list[str] = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def load_raw_data(cfg: _DotDict) -> pd.DataFrame:
    """
    Load the raw dataset CSV into a DataFrame.

    Args:
        cfg: Project configuration object from load_config().

    Returns:
        pd.DataFrame: Raw dataset with all 21 original columns intact.

    Raises:
        FileNotFoundError: If the CSV path in config does not exist.
    """
    root = Path(__file__).parent.parent.parent
    path = root / cfg.dataset.path
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Download WA_Fn-UseC_-Telco-Customer-Churn.csv and place it in data/raw/."
        )
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df
