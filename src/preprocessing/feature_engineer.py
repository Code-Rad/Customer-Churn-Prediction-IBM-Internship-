"""
Auto feature engineering — domain-agnostic.

Adds missing-value indicator columns for any column that had > 5% missing
values in the training set. These flags are often predictive because
"why is this field missing?" carries information about customer behaviour.

When a config object is provided, also detects spend, tenure, activity, and
support columns by name-hint matching and computes ratio interaction features:
  - spend_per_tenure   (price sensitivity relative to relationship length)
  - activity_per_tenure (engagement decay signal)
  - support_rate        (frustration intensity signal)

All column detection happens during fit() only — no leakage.
Fitted on training data only.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MISSING_FLAG_THRESHOLD = 0.05


class AutoFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds missing-flag columns and (optionally) interaction features.

    When cfg is None, behaves exactly as before: only missing flags.
    When cfg is provided and cfg.feature_engineering.enabled is True,
    also detects spend/tenure/activity/support columns and adds ratio features.

    Usage:
        fe = AutoFeatureEngineer()               # missing flags only (backward compat)
        fe = AutoFeatureEngineer(cfg=cfg)        # missing flags + interaction features

        X_train_fe = fe.fit_transform(X_train)
        X_test_fe  = fe.transform(X_test)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg

    def _detect_col(self, df: pd.DataFrame, hints: list) -> str | None:
        """Return first numeric column whose name contains any hint as a substring."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols_lower = [c.lower() for c in numeric_cols]
        for hint in hints:
            for i, col_lower in enumerate(cols_lower):
                if hint in col_lower:
                    return numeric_cols[i]
        return None

    def fit(self, X: pd.DataFrame, y=None) -> "AutoFeatureEngineer":
        # Existing missing-flag detection
        self.flag_cols_: list[str] = [
            col for col in X.columns
            if X[col].isna().mean() > _MISSING_FLAG_THRESHOLD
        ]
        if self.flag_cols_:
            logger.info(
                f"AutoFeatureEngineer: adding missing flags for {len(self.flag_cols_)} cols: "
                f"{self.flag_cols_}"
            )

        # Interaction feature column detection (only when cfg provided)
        if self.cfg is not None:
            fe_cfg = self.cfg.feature_engineering
            if fe_cfg.enabled:
                self.spend_col_    = self._detect_col(X, list(fe_cfg.spend_col_hints))
                self.tenure_col_   = self._detect_col(X, list(fe_cfg.tenure_col_hints))
                self.activity_col_ = self._detect_col(X, list(fe_cfg.activity_col_hints))
                self.support_col_  = self._detect_col(X, list(fe_cfg.support_col_hints))

                if self.tenure_col_ is not None:
                    self.tenure_floor_ = float(fe_cfg.tenure_min_value)
                else:
                    self.tenure_floor_ = 0.1

                detected = {
                    "spend":    self.spend_col_,
                    "tenure":   self.tenure_col_,
                    "activity": self.activity_col_,
                    "support":  self.support_col_,
                }
                found = {k: v for k, v in detected.items() if v is not None}
                if found:
                    logger.info(f"AutoFeatureEngineer: detected columns for interaction features: {found}")
                else:
                    logger.info("AutoFeatureEngineer: no interaction feature columns detected")
            else:
                self.spend_col_    = None
                self.tenure_col_   = None
                self.activity_col_ = None
                self.support_col_  = None
                self.tenure_floor_ = 0.1
        else:
            self.spend_col_    = None
            self.tenure_col_   = None
            self.activity_col_ = None
            self.support_col_  = None
            self.tenure_floor_ = 0.1

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "flag_cols_"):
            raise RuntimeError("Call fit() before transform().")
        X = X.copy()

        # Missing flags (existing behavior — always runs)
        for col in self.flag_cols_:
            flag_name = f"{col}__was_missing"
            if col in X.columns:
                X[flag_name] = X[col].isna().astype(int)
            else:
                X[flag_name] = 0

        # Interaction features (only when columns were detected during fit)
        fe_cfg = self.cfg.feature_engineering if self.cfg is not None else None

        # Feature 1: Spend per tenure — price sensitivity relative to relationship length
        if self.spend_col_ is not None and self.tenure_col_ is not None:
            if self.spend_col_ in X.columns and self.tenure_col_ in X.columns:
                suffix = fe_cfg.spend_per_tenure_suffix if fe_cfg else "__spend_per_tenure"
                col_name = f"{self.spend_col_}{suffix}"
                tenure_safe = X[self.tenure_col_].clip(lower=self.tenure_floor_)
                X[col_name] = (X[self.spend_col_] / tenure_safe).round(4)
                logger.debug(f"Added {col_name}")

        # Feature 2: Activity per tenure — engagement decay signal
        if self.activity_col_ is not None and self.tenure_col_ is not None:
            if self.activity_col_ in X.columns and self.tenure_col_ in X.columns:
                suffix = fe_cfg.activity_per_tenure_suffix if fe_cfg else "__activity_per_tenure"
                col_name = f"{self.activity_col_}{suffix}"
                tenure_safe = X[self.tenure_col_].clip(lower=self.tenure_floor_)
                X[col_name] = (X[self.activity_col_] / tenure_safe).round(4)
                logger.debug(f"Added {col_name}")

        # Feature 3: Support rate per tenure — frustration intensity signal
        if self.support_col_ is not None and self.tenure_col_ is not None:
            if self.support_col_ in X.columns and self.tenure_col_ in X.columns:
                suffix = fe_cfg.support_rate_suffix if fe_cfg else "__support_rate"
                col_name = f"{self.support_col_}{suffix}"
                tenure_safe = X[self.tenure_col_].clip(lower=self.tenure_floor_)
                X[col_name] = (X[self.support_col_] / tenure_safe).round(4)
                logger.debug(f"Added {col_name}")

        return X

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
