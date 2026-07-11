"""
Universal preprocessing pipeline.

Handles any DataFrame with any mix of column types:
    - numeric columns       → median imputation (+ optional RobustScaler)
    - binary_numeric (0/1)  → pass through as numeric
    - binary_text (Yes/No)  → mapped to 0/1
    - categorical_low (few unique values) → OneHotEncoder
    - categorical_high (many unique values) → TargetEncoder
    - datetime columns      → days_since, cyclic month/dow, quarter, is_weekend

All transformers are fit on TRAINING DATA ONLY.
transform() works on any data (test, new uploads) without refitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from category_encoders import TargetEncoder

from src.utils.logger import get_logger

logger = get_logger(__name__)

_POSITIVE_VALUE_HINTS = {
    "yes", "true", "y", "1", "t", "male", "m",
    "positive", "churned", "left", "cancelled",
}


class UniversalPreprocessor(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible universal preprocessor for any customer CSV.

    Parameters
    ----------
    scale_numeric : bool
        If True, apply RobustScaler to numeric columns (use for Neural Network).
        Default False (tree models do not need scaling).
    max_onehot_cardinality : int
        Columns with ≤ this many unique values use OneHotEncoder.
        Columns above this threshold use TargetEncoder.
    id_unique_threshold : float
        Fraction of rows that triggers ID-column detection.
    high_missing_threshold : float
        Columns with more missing values than this fraction are dropped.
    reference_date : str
        Fixed ISO-format date used as the origin for days_since computation.
        Using a fixed date keeps the feature stationary across train and score time.
    target_encoder_smoothing : float
        TargetEncoder smoothing toward the global mean. Higher = more regularization.
    target_encoder_min_samples_leaf : int
        Minimum samples before TargetEncoder diverges from the global mean.
    """

    def __init__(
        self,
        scale_numeric: bool = False,
        max_onehot_cardinality: int = 15,
        id_unique_threshold: float = 0.95,
        high_missing_threshold: float = 0.60,
        reference_date: str = "2000-01-01",
        target_encoder_smoothing: float = 10.0,
        target_encoder_min_samples_leaf: int = 20,
    ) -> None:
        self.scale_numeric = scale_numeric
        self.max_onehot_cardinality = max_onehot_cardinality
        self.id_unique_threshold = id_unique_threshold
        self.high_missing_threshold = high_missing_threshold
        self.reference_date = reference_date
        self.target_encoder_smoothing = target_encoder_smoothing
        self.target_encoder_min_samples_leaf = target_encoder_min_samples_leaf

    # ------------------------------------------------------------------
    # Column classification
    # ------------------------------------------------------------------

    def _classify_column(self, series: pd.Series, n_rows: int) -> str:
        n_unique = series.nunique(dropna=True)
        missing_rate = series.isna().mean()

        if n_unique <= 1:
            return "constant"
        if missing_rate > self.high_missing_threshold:
            return "high_missing"
        # Detect datetime for string-like columns BEFORE the id check — date columns
        # have naturally high cardinality (one date per row) and would otherwise
        # be mis-classified as id columns and dropped. Use numeric check (not dtype==object)
        # because Python 3.14 / pandas 2.x may use StringDtype instead of object dtype.
        if not (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)):
            non_null = series.dropna()
            try:
                import warnings as _w
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    pd.to_datetime(non_null.head(20), errors="raise")
                return "datetime"
            except Exception:
                pass
        if n_rows > 20 and n_unique >= self.id_unique_threshold * n_rows:
            return "id"
        if pd.api.types.is_float_dtype(series):
            return "numeric"
        if pd.api.types.is_integer_dtype(series):
            if n_unique == 2:
                return "binary_numeric"
            return "categorical_low" if n_unique <= self.max_onehot_cardinality else "numeric"
        # Object / string
        # Handles string-encoded numbers and columns with blank strings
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
        try:
            import warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                pd.to_datetime(non_null.head(20), errors="raise")
            return "datetime"
        except Exception:
            pass
        if n_unique == 2:
            return "binary_text"
        if n_unique <= self.max_onehot_cardinality:
            return "categorical_low"
        if n_unique <= 100:
            return "categorical_high"
        return "text"

    @staticmethod
    def _build_binary_map(unique_vals: np.ndarray) -> dict:
        """Map two binary values to {val: 0, val: 1}."""
        str_vals = [str(v).strip().lower() for v in unique_vals]
        for i, sv in enumerate(str_vals):
            if sv in _POSITIVE_VALUE_HINTS:
                return {unique_vals[i]: 1, unique_vals[1 - i]: 0}
        # Fall back: sort and map index 0 → 0, index 1 → 1
        sorted_pairs = sorted(zip(str_vals, unique_vals), key=lambda x: x[0])
        return {sorted_pairs[0][1]: 0, sorted_pairs[1][1]: 1}

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y=None) -> "UniversalPreprocessor":
        """
        Fit all transformers on training data.

        Args:
            X: Training feature DataFrame (without target column).
            y: Optional target array for TargetEncoder (high-cardinality cols).
               Pass y whenever available — it improves encoding quality.

        Returns:
            self
        """
        n_rows = len(X)
        self.fitted_cols_ = list(X.columns)

        # 1. Classify columns
        _drop_types = {"constant", "high_missing", "id", "text"}
        self.col_types_: dict[str, str] = {
            col: self._classify_column(X[col], n_rows) for col in X.columns
        }

        self.numeric_cols_: list[str] = [
            c for c, t in self.col_types_.items() if t in ("numeric", "binary_numeric")
        ]
        self.binary_cols_: list[str] = [
            c for c, t in self.col_types_.items() if t == "binary_text"
        ]
        self.low_cat_cols_: list[str] = [
            c for c, t in self.col_types_.items() if t == "categorical_low"
        ]
        # High-cardinality cols only usable when y is available
        self.high_cat_cols_: list[str] = (
            [c for c, t in self.col_types_.items() if t == "categorical_high"]
            if y is not None else []
        )
        self.datetime_cols_: list[str] = [
            c for c, t in self.col_types_.items() if t == "datetime"
        ]
        self.drop_cols_: list[str] = [
            c for c, t in self.col_types_.items() if t in _drop_types
        ]

        logger.info(
            f"Column types — numeric:{len(self.numeric_cols_)}, "
            f"binary:{len(self.binary_cols_)}, "
            f"low_cat:{len(self.low_cat_cols_)}, "
            f"high_cat:{len(self.high_cat_cols_)}, "
            f"datetime:{len(self.datetime_cols_)}, "
            f"dropped:{len(self.drop_cols_)}"
        )

        # 2. Numeric: imputer (+ optional scaler)
        if self.numeric_cols_:
            self.numeric_imputer_: SimpleImputer = SimpleImputer(strategy="median")
            self.numeric_imputer_.fit(X[self.numeric_cols_].apply(
                pd.to_numeric, errors="coerce"
            ))
            if self.scale_numeric:
                X_num_imp = self.numeric_imputer_.transform(
                    X[self.numeric_cols_].apply(pd.to_numeric, errors="coerce")
                )
                self.scaler_: RobustScaler = RobustScaler()
                self.scaler_.fit(X_num_imp)

        # 3. Binary text: store per-column 0/1 mapping
        self.binary_maps_: dict[str, dict] = {}
        for col in self.binary_cols_:
            unique_vals = X[col].dropna().unique()
            self.binary_maps_[col] = self._build_binary_map(unique_vals)

        # 4. Low-cardinality categorical: imputer + OHE
        if self.low_cat_cols_:
            self.cat_imputer_: SimpleImputer = SimpleImputer(strategy="most_frequent")
            self.cat_imputer_.fit(X[self.low_cat_cols_].astype(str))
            X_cat_imp = pd.DataFrame(
                self.cat_imputer_.transform(X[self.low_cat_cols_].astype(str)),
                columns=self.low_cat_cols_,
            )
            self.ohe_: OneHotEncoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False
            )
            self.ohe_.fit(X_cat_imp)

        # 5. High-cardinality categorical: imputer + TargetEncoder
        if self.high_cat_cols_:
            self.high_cat_imputer_: SimpleImputer = SimpleImputer(
                strategy="most_frequent"
            )
            self.high_cat_imputer_.fit(X[self.high_cat_cols_].astype(str))
            X_hcat_imp = pd.DataFrame(
                self.high_cat_imputer_.transform(
                    X[self.high_cat_cols_].astype(str)
                ),
                columns=self.high_cat_cols_,
            )
            self.target_enc_: TargetEncoder = TargetEncoder(
                cols=self.high_cat_cols_,
                smoothing=self.target_encoder_smoothing,
                min_samples_leaf=self.target_encoder_min_samples_leaf,
            )
            self.target_enc_.fit(X_hcat_imp, y)

        # 6. Datetime: store fixed reference date for stationary days_since
        self.reference_date_ts_ = pd.Timestamp(self.reference_date)

        # 7. Build and store output feature names
        self.feature_names_out_: list[str] = self._build_feature_names()

        logger.info(f"UniversalPreprocessor fitted — {len(self.feature_names_out_)} output features")
        return self

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Apply fitted transformers to any DataFrame.

        Handles columns in different order, missing columns (filled with NaN),
        and extra columns (ignored silently).

        Args:
            X: Feature DataFrame (train, test, or new upload).

        Returns:
            np.ndarray: Transformed feature matrix, shape (n_rows, n_features).
        """
        n = len(X)
        parts: list[np.ndarray] = []

        def _get_col(col: str) -> pd.Series:
            return X[col] if col in X.columns else pd.Series(np.nan, index=X.index)

        # Numeric columns
        if self.numeric_cols_:
            X_num = pd.concat(
                [_get_col(c).rename(c) for c in self.numeric_cols_], axis=1
            ).apply(pd.to_numeric, errors="coerce")
            X_num_imp = self.numeric_imputer_.transform(X_num)
            if self.scale_numeric and hasattr(self, "scaler_"):
                X_num_imp = self.scaler_.transform(X_num_imp)
            parts.append(X_num_imp.astype(float))

        # Binary text columns
        for col in self.binary_cols_:
            bmap = self.binary_maps_[col]
            col_vals = _get_col(col).map(bmap).fillna(0).values.reshape(-1, 1)
            parts.append(col_vals.astype(float))

        # Low-cardinality categorical
        if self.low_cat_cols_:
            X_cat = pd.concat(
                [_get_col(c).rename(c) for c in self.low_cat_cols_], axis=1
            ).astype(str)
            X_cat_imp = pd.DataFrame(
                self.cat_imputer_.transform(X_cat),
                columns=self.low_cat_cols_,
            )
            X_ohe = self.ohe_.transform(X_cat_imp).astype(float)
            parts.append(X_ohe)

        # High-cardinality categorical (TargetEncoder)
        if self.high_cat_cols_ and hasattr(self, "target_enc_"):
            X_hcat = pd.concat(
                [_get_col(c).rename(c) for c in self.high_cat_cols_], axis=1
            ).astype(str)
            X_hcat_imp = pd.DataFrame(
                self.high_cat_imputer_.transform(X_hcat),
                columns=self.high_cat_cols_,
            )
            X_tenc = self.target_enc_.transform(X_hcat_imp)
            parts.append(X_tenc.values.astype(float))

        # Datetime columns — 7 features per column
        for col in self.datetime_cols_:
            parsed = pd.to_datetime(_get_col(col), errors="coerce")
            days_since = (parsed - self.reference_date_ts_).dt.days.fillna(0).values.reshape(-1, 1)
            month = parsed.dt.month.fillna(1)
            dow = parsed.dt.dayofweek.fillna(0)
            month_sin = np.sin(2 * np.pi * month / 12).values.reshape(-1, 1)
            month_cos = np.cos(2 * np.pi * month / 12).values.reshape(-1, 1)
            dow_sin = np.sin(2 * np.pi * dow / 7).values.reshape(-1, 1)
            dow_cos = np.cos(2 * np.pi * dow / 7).values.reshape(-1, 1)
            quarter = parsed.dt.quarter.fillna(1).values.reshape(-1, 1)
            is_weekend = (dow >= 5).astype(float).values.reshape(-1, 1)
            parts.extend([
                days_since.astype(float),
                month_sin.astype(float), month_cos.astype(float),
                dow_sin.astype(float), dow_cos.astype(float),
                quarter.astype(float), is_weekend,
            ])

        if not parts:
            return np.empty((n, 0), dtype=float)

        return np.hstack(parts)

    # ------------------------------------------------------------------
    # Feature names
    # ------------------------------------------------------------------

    def _build_feature_names(self) -> list[str]:
        names: list[str] = []

        names.extend(self.numeric_cols_)

        names.extend(self.binary_cols_)

        if self.low_cat_cols_ and hasattr(self, "ohe_"):
            ohe_names = self.ohe_.get_feature_names_out(self.low_cat_cols_).tolist()
            names.extend(ohe_names)

        names.extend(self.high_cat_cols_)

        for col in self.datetime_cols_:
            names.extend([
                f"{col}__days_since",
                f"{col}__month_sin", f"{col}__month_cos",
                f"{col}__dow_sin", f"{col}__dow_cos",
                f"{col}__quarter", f"{col}__is_weekend",
            ])

        return names

    def get_feature_names_out(self) -> list[str]:
        """Return the list of output feature names after fitting."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("Call fit() before get_feature_names_out().")
        return self.feature_names_out_

    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)
