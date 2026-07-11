"""
Inference module for the Customer Churn Prediction System.

Handles the complete prediction pipeline for new and test data:
    1. Probability calibration via CalibratedClassifierCV (isotonic)
    2. Batch prediction returning a structured DataFrame
    3. Risk tier assignment (Low / Medium / High / Critical)

Architecture note — SHAP before calibration:
    CalibratedClassifierCV with cv="prefit" wraps the raw_model without
    retraining. The raw model's weights are fully preserved.
    SHAP analysis is done on raw_model before calibration wrapping.
    Since calibration is a monotone transformation of raw scores,
    SHAP directions and feature rankings remain consistent with
    calibrated probabilities. The calibration holdout (15% of X_train)
    is split in pipeline.py before any model training.

Risk tiers are driven entirely by config/config.yaml thresholds:
    Low Risk     : prob < thresholds.low_risk   (default 0.25)
    Medium Risk  : prob < thresholds.medium_risk (default 0.50)
    High Risk    : prob < thresholds.high_risk   (default 0.75)
    Critical Risk: prob >= thresholds.high_risk
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Tier labels in order (used in assign_risk_tiers and the dashboard)
RISK_TIER_LABELS: list[str] = ["Low", "Medium", "High", "Critical"]


class _PreFitCalibratedClassifier:
    """
    Calibrates a pre-fitted model on a holdout set without retraining.

    Equivalent to CalibratedClassifierCV(cv='prefit', method='isotonic')
    which was removed in sklearn 1.6. The raw model's fitted weights are
    fully preserved. Isotonic regression maps raw scores to calibrated
    probabilities using only the calibration holdout (X_cal, y_cal).

    Attributes:
        estimator: The raw (un-calibrated) model — same object, not a clone.
        cv:        Always "prefit" — signals the calibration strategy used.
    """

    def __init__(self, estimator) -> None:
        self.estimator = estimator  # raw model reference — NOT cloned
        self._calibrator = None
        self.cv = "prefit"

    def fit(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "_PreFitCalibratedClassifier":
        from sklearn.isotonic import IsotonicRegression
        raw_probs = self.estimator.predict_proba(X_cal)[:, 1]
        self._calibrator = IsotonicRegression(out_of_bounds="clip")
        self._calibrator.fit(raw_probs, y_cal)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_probs = self.estimator.predict_proba(X)[:, 1]
        cal_probs = np.clip(self._calibrator.predict(raw_probs), 0.0, 1.0)
        return np.column_stack([1 - cal_probs, cal_probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def calibrate_model(
    raw_model,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    cfg: _DotDict,
) -> _PreFitCalibratedClassifier:
    """
    Calibrate an already-fitted model using a held-out calibration set.

    Uses cv="prefit" — the raw_model is NOT retrained. Its fitted weights
    are preserved exactly. Isotonic regression maps its raw scores to
    well-calibrated probabilities using X_cal/y_cal as the calibration
    holdout.

    The calibration holdout (X_cal, y_cal) must be data the raw_model
    has NEVER seen during training — it is split from X_train in pipeline.py
    BEFORE model training begins.

    Args:
        raw_model:  Already-fitted estimator. NOT modified. NOT cloned.
        X_cal:      Calibration holdout features (never seen during training).
        y_cal:      Calibration holdout labels.
        cfg:        Project configuration object.

    Returns:
        CalibratedClassifierCV: Fitted calibrated wrapper around raw_model.
    """
    logger.info(
        f"Calibrating model (cv=prefit): {type(raw_model).__name__} "
        f"on {len(y_cal)} calibration samples"
    )
    calibrated = _PreFitCalibratedClassifier(estimator=raw_model)
    calibrated.fit(X_cal, y_cal)
    logger.info("Calibration complete (raw model weights preserved)")
    return calibrated


def assign_risk_tiers(
    churn_probs: np.ndarray,
    cfg: _DotDict,
) -> np.ndarray:
    """
    Assign a risk tier label to each customer based on churn probability.

    Tier thresholds come from config (all configurable, no hardcoding):
        Low      : prob < cfg.thresholds.low_risk
        Medium   : cfg.thresholds.low_risk  ≤ prob < cfg.thresholds.medium_risk
        High     : cfg.thresholds.medium_risk ≤ prob < cfg.thresholds.high_risk
        Critical : prob ≥ cfg.thresholds.high_risk

    Args:
        churn_probs: Array of churn probabilities in [0, 1].
        cfg:         Project configuration object.

    Returns:
        np.ndarray of str: Risk tier label per customer.
    """
    low = cfg.thresholds.low_risk
    medium = cfg.thresholds.medium_risk
    high = cfg.thresholds.high_risk

    tiers = np.where(
        churn_probs < low, "Low",
        np.where(
            churn_probs < medium, "Medium",
            np.where(churn_probs < high, "High", "Critical")
        )
    )
    return tiers


def predict_batch(
    model,
    X: np.ndarray,
    cfg: _DotDict,
    threshold: float | None = None,
    customer_ids: list | None = None,
) -> pd.DataFrame:
    """
    Run batch prediction and return a structured results DataFrame.

    Args:
        model:        Fitted model (calibrated or raw) with predict_proba().
        X:            Preprocessed feature array for all customers to score.
        cfg:          Project configuration object.
        threshold:    Decision threshold for binary prediction. If None, uses
                      0.5 as a safe default (caller should pass the F1-optimal
                      or cost-optimal threshold from evaluator.py).
        customer_ids: Optional list of customer identifier strings. If provided,
                      added as the first column. Length must match X.shape[0].

    Returns:
        pd.DataFrame with columns:
            customer_id     (only if customer_ids provided)
            churn_probability — calibrated probability of churn
            churn_prediction  — binary 0/1 at the given threshold
            risk_tier         — Low / Medium / High / Critical
    """
    if threshold is None:
        threshold = 0.5

    probs = model.predict_proba(X)[:, 1]
    predictions = (probs >= threshold).astype(int)
    tiers = assign_risk_tiers(probs, cfg)

    result: dict = {
        "churn_probability": np.round(probs, 4),
        "churn_prediction": predictions,
        "risk_tier": tiers,
    }

    if customer_ids is not None:
        if len(customer_ids) != X.shape[0]:
            raise ValueError(
                f"customer_ids length ({len(customer_ids)}) must match "
                f"X.shape[0] ({X.shape[0]})"
            )
        result = {"customer_id": customer_ids, **result}

    df = pd.DataFrame(result)
    logger.info(
        f"Predicted {len(df)} customers — "
        f"churn rate at threshold {threshold}: "
        f"{predictions.mean():.3f} "
        f"({predictions.sum()} flagged)"
    )
    return df


def get_tier_summary(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate prediction results by risk tier.

    Args:
        predictions_df: DataFrame from predict_batch().

    Returns:
        pd.DataFrame with columns [risk_tier, count, pct, avg_churn_prob],
        sorted by tier severity (Critical first).
    """
    tier_order = ["Critical", "High", "Medium", "Low"]

    summary = (
        predictions_df
        .groupby("risk_tier")
        .agg(
            count=("churn_probability", "count"),
            avg_churn_prob=("churn_probability", "mean"),
        )
        .reindex(tier_order)
        .dropna()
        .reset_index()
    )
    summary["pct"] = (summary["count"] / summary["count"].sum() * 100).round(1)
    summary["avg_churn_prob"] = summary["avg_churn_prob"].round(4)
    return summary
