"""
Inference module for the Customer Churn Prediction System.

Handles the complete prediction pipeline for new and test data:
    1. Probability calibration via CalibratedClassifierCV (isotonic)
    2. Batch prediction returning a structured DataFrame
    3. Risk tier assignment (Low / Medium / High / Critical)

Architecture note — SHAP before calibration:
    CalibratedClassifierCV wraps the base estimator and makes it opaque
    to SHAP TreeExplainer. Therefore:
        - SHAP analysis must be done on the RAW model (see shap_analyzer.py)
        - Calibration is applied AFTER SHAP is computed
        - This module uses the calibrated model for all probability outputs

Risk tiers are driven entirely by config/config.yaml thresholds:
    Low Risk     : prob < thresholds.low_risk   (default 0.25)
    Medium Risk  : prob < thresholds.medium_risk (default 0.50)
    High Risk    : prob < thresholds.high_risk   (default 0.75)
    Critical Risk: prob >= thresholds.high_risk
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Tier labels in order (used in assign_risk_tiers and the dashboard)
RISK_TIER_LABELS: list[str] = ["Low", "Medium", "High", "Critical"]


def calibrate_model(
    raw_model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
) -> CalibratedClassifierCV:
    """
    Wrap a trained model with isotonic probability calibration.

    Clones the base estimator (preserving all hyperparameters but discarding
    fitted weights) and wraps it in CalibratedClassifierCV with cv=5. The
    cross-validation refits the clone during calibration without touching the
    original raw_model — SHAP can still be run safely on raw_model.

    Call this AFTER computing SHAP values on the raw model.

    Args:
        raw_model:  Fitted base estimator whose hyperparameters to inherit.
                    The raw model itself is NOT modified.
        X_train:    Training features for calibration cross-validation.
        y_train:    Training labels for calibration cross-validation.
        cfg:        Project configuration object.

    Returns:
        CalibratedClassifierCV: Fitted calibrated model.
    """
    logger.info(f"Calibrating model: {type(raw_model).__name__}")
    # Clone copies hyperparameters but resets fitted state — cv=5 refits it
    fresh = clone(raw_model)
    calibrated = CalibratedClassifierCV(
        estimator=fresh,
        method="isotonic",
        cv=cfg.models.cv_folds,
    )
    calibrated.fit(X_train, y_train)
    logger.info("Calibration complete")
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
