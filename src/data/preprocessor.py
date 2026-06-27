"""
Preprocessing pipeline for the Customer Churn Prediction System.

Implements a strict split-first protocol to guarantee zero data leakage:
    1. Train/test split happens BEFORE any fitting
    2. All preprocessing steps are fit on training data only
    3. Test data is only transformed, never used to fit anything

Two preprocessor variants are provided:
    - build_preprocessor()    : for tree-based models (no scaling needed)
    - build_nn_preprocessor() : for Neural Network (adds RobustScaler)

Known data issues fixed here:
    - TotalCharges: stored as string with 11 blank rows →
      cast to float, impute blanks as tenure × MonthlyCharges
    - SeniorCitizen: stored as 0/1 integer → standardised to "No"/"Yes"
      so it is treated consistently with other binary Yes/No columns
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Column groups used by both preprocessor variants and feature engineer
NUMERIC_COLS: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLS: list[str] = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def _fix_known_issues(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known data quality issues in the raw IBM Telco dataset.

    Issues fixed:
        - TotalCharges: whitespace strings → float, blanks imputed as
          tenure × MonthlyCharges (domain-correct imputation)
        - SeniorCitizen: int 0/1 → string "No"/"Yes" for consistent encoding

    Args:
        df: Raw DataFrame from load_raw_data().

    Returns:
        pd.DataFrame: Cleaned copy with issues resolved.
    """
    df = df.copy()

    # Fix TotalCharges: cast to numeric, impute 11 blank rows
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    blank_mask = df["TotalCharges"].isna()
    df.loc[blank_mask, "TotalCharges"] = (
        df.loc[blank_mask, "tenure"] * df.loc[blank_mask, "MonthlyCharges"]
    )
    logger.info(f"Fixed {blank_mask.sum()} blank TotalCharges rows")

    # Standardise SeniorCitizen to Yes/No string
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    return df


def split_data(
    df: pd.DataFrame, cfg: _DotDict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Clean the raw data and perform stratified train/test split.

    The split is performed BEFORE any preprocessing to guarantee that
    no test-set information leaks into the fitted preprocessor.

    Args:
        df:  Raw DataFrame from load_raw_data().
        cfg: Project configuration object from load_config().

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) where:
            - X_train / X_test: DataFrames without target or ID columns
            - y_train / y_test: Binary int Series (1=churned, 0=stayed)
    """
    df = _fix_known_issues(df)

    target = cfg.dataset.target_column
    id_col = cfg.dataset.customer_id_column

    y = (df[target] == "Yes").astype(int)
    X = df.drop(columns=[target, id_col], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.preprocessing.test_size,
        stratify=y,
        random_state=cfg.preprocessing.random_state,
    )

    logger.info(
        f"Split — train: {len(X_train)} rows ({y_train.mean():.3f} churn), "
        f"test: {len(X_test)} rows ({y_test.mean():.3f} churn)"
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(cfg: _DotDict) -> ColumnTransformer:
    """
    Build the preprocessing pipeline for tree-based models.

    Numeric columns are passed through unchanged (trees do not need scaling).
    Categorical columns are one-hot encoded with unknown category handling.

    The returned ColumnTransformer must be fit only on training data.

    Args:
        cfg: Project configuration object (used for future extensibility).

    Returns:
        ColumnTransformer: Unfitted sklearn preprocessor.
    """
    numeric_pipe = Pipeline([("passthrough", "passthrough")])
    categorical_pipe = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_nn_preprocessor(cfg: _DotDict) -> ColumnTransformer:
    """
    Build the preprocessing pipeline for the Neural Network (MLP).

    Identical to build_preprocessor() but adds RobustScaler on numeric
    columns. RobustScaler uses median and IQR — robust to outliers in
    MonthlyCharges and TotalCharges.

    Args:
        cfg: Project configuration object.

    Returns:
        ColumnTransformer: Unfitted sklearn preprocessor with scaling.
    """
    numeric_pipe = Pipeline([("scaler", RobustScaler())])
    categorical_pipe = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """
    Extract ordered feature names from a fitted ColumnTransformer.

    Args:
        preprocessor: A fitted ColumnTransformer instance.

    Returns:
        list[str]: Feature names in the same order as the transformed array.
    """
    cat_encoder = preprocessor.named_transformers_["cat"]["ohe"]
    cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    return NUMERIC_COLS + cat_names
