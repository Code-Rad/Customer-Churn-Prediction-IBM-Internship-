"""
SHAP-based explainability for the Customer Churn Prediction System.

Uses TreeExplainer, which is the correct and efficient explainer for
tree-based models (XGBoost, LightGBM). It computes exact Shapley values
via the tree structure — NOT the slow KernelExplainer approximation.

Critical design constraint:
    SHAP must be computed on the RAW XGBClassifier BEFORE wrapping it in
    CalibratedClassifierCV. The calibration wrapper hides the underlying
    tree structure from TreeExplainer, causing it to fall back to an
    approximation or raise an error.

    Correct order:
        1. Train raw XGBClassifier              → compute SHAP here
        2. Wrap with CalibratedClassifierCV     → use for predictions

This module provides:
    - Global feature importance (mean |SHAP| across all test samples)
    - Per-customer local explanation (SHAP values for one row)
    - Expected value (baseline prediction before any features are considered)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ShapAnalyzer:
    """
    Computes and stores SHAP values for a trained XGBoost model.

    Must be initialised with the raw (un-calibrated) XGBClassifier.
    Call fit() once on the test set; then use global_importance() and
    local_explanation() as many times as needed.

    Attributes:
        feature_names (list[str]): Feature names in the same order as the
            preprocessed array columns.
        shap_values (np.ndarray): SHAP values for all samples passed to fit().
            Shape: (n_samples, n_features).
        expected_value (float): SHAP base value (mean model output in log-odds
            or probability space depending on TreeExplainer config).
    """

    def __init__(self, model: XGBClassifier, feature_names: list[str]) -> None:
        """
        Args:
            model:         Fitted raw XGBClassifier (NOT CalibratedClassifierCV).
            feature_names: Ordered list of feature names matching the transformed
                           array columns (output of get_feature_names()).
        """
        self.model = model
        self.feature_names = feature_names
        self.explainer: shap.TreeExplainer | None = None
        self.shap_values: np.ndarray | None = None
        self.expected_value: float | None = None

    def fit(self, X: np.ndarray) -> "ShapAnalyzer":
        """
        Compute SHAP values for the given dataset.

        This is typically called once with the test set so that global
        importance reflects held-out performance, not training memorisation.

        Args:
            X: Preprocessed feature array (numpy), same column order as
               feature_names passed to __init__.

        Returns:
            self
        """
        logger.info(f"Computing SHAP values for {X.shape[0]} samples...")
        self.explainer = shap.TreeExplainer(self.model)
        shap_output = self.explainer(X)

        # shap_output is a shap.Explanation object
        # For binary classification, XGBoost outputs values for class 1 only
        vals = shap_output.values
        if vals.ndim == 3:
            # Some versions output (n_samples, n_features, n_classes) → take class 1
            vals = vals[:, :, 1]
        self.shap_values = vals

        # expected_value may be an array [base_neg, base_pos] for binary classifiers
        ev = self.explainer.expected_value
        if hasattr(ev, "__len__"):
            self.expected_value = float(ev[1])
        else:
            self.expected_value = float(ev)

        logger.info(
            f"SHAP complete — expected_value: {self.expected_value:.4f}, "
            f"feature_count: {self.shap_values.shape[1]}"
        )
        return self

    def global_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Compute global feature importance as mean absolute SHAP value.

        Args:
            top_n: Return only the top N most important features.

        Returns:
            pd.DataFrame with columns ['feature', 'mean_abs_shap'],
            sorted descending by mean_abs_shap.

        Raises:
            RuntimeError: If fit() has not been called yet.
        """
        if self.shap_values is None:
            raise RuntimeError("Call fit() before global_importance().")

        mean_abs = np.abs(self.shap_values).mean(axis=0)
        df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        return df.head(top_n)

    def local_explanation(self, sample_idx: int) -> pd.DataFrame:
        """
        Return the SHAP waterfall breakdown for a single customer.

        Args:
            sample_idx: Row index into the array passed to fit().

        Returns:
            pd.DataFrame with columns ['feature', 'shap_value', 'feature_value']
            sorted by |shap_value| descending (highest-impact features first).

        Raises:
            RuntimeError: If fit() has not been called yet.
            IndexError: If sample_idx is out of range.
        """
        if self.shap_values is None:
            raise RuntimeError("Call fit() before local_explanation().")
        if sample_idx >= self.shap_values.shape[0] or sample_idx < 0:
            raise IndexError(
                f"sample_idx {sample_idx} out of range "
                f"[0, {self.shap_values.shape[0] - 1}]"
            )

        shap_row = self.shap_values[sample_idx]
        df = pd.DataFrame({
            "feature": self.feature_names,
            "shap_value": shap_row,
        })
        df["abs_shap"] = df["shap_value"].abs()
        df = df.sort_values("abs_shap", ascending=False).drop(columns=["abs_shap"])
        df = df.reset_index(drop=True)
        return df

    def summary_dict(self) -> dict:
        """
        Return a JSON-serialisable summary of global SHAP analysis.

        Returns:
            dict with keys:
                expected_value  — baseline prediction
                top_features    — list of dicts [{feature, mean_abs_shap}, ...]
        """
        if self.shap_values is None:
            raise RuntimeError("Call fit() before summary_dict().")

        top = self.global_importance(top_n=15)
        return {
            "expected_value": self.expected_value,
            "top_features": top.to_dict(orient="records"),
        }
