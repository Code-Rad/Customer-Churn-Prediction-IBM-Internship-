"""
Comprehensive model evaluation for the Customer Churn Prediction System.

Computes 12 metrics split into two categories:

ML Metrics (model quality):
    1.  ROC-AUC     — primary ranking metric
    2.  PR-AUC      — important under class imbalance (focuses on positive class)
    3.  F1-Score    — harmonic mean of precision and recall at optimal threshold
    4.  Precision   — of all predicted churners, how many actually churned
    5.  Recall      — of all actual churners, how many were caught
    6.  MCC         — Matthews Correlation Coefficient (balanced, single number)
    7.  KS Statistic — max separation between TPR and FPR curves (telecom standard)
    8.  Brier Score — probability calibration quality (lower is better)
    9.  Calibration — mean predicted vs. actual churn rate per decile

Business Metrics (dollar impact):
    10. Revenue at Risk     — total monthly revenue from predicted churners
    11. Retention ROI       — ROI if retention campaigns succeed on High/Critical tier
    12. Lift Curve          — how much better than random at each decile

Threshold strategy:
    - F1-optimal threshold: maximises F1 on the test set predictions
    - Cost-optimal threshold: minimises business cost
      (false negative = missed churner × full CLV loss;
       false positive = wasted retention spend × monthly value)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
)
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Threshold selection helpers
# ---------------------------------------------------------------------------

def find_f1_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Find the classification threshold that maximises F1-score.

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted churn probabilities (class=1).

    Returns:
        float: Threshold in [0, 1] that yields the highest F1.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve appends a point at recall=0 with no threshold
    f1_scores = np.where(
        (precision + recall) == 0,
        0.0,
        2 * precision * recall / (precision + recall),
    )
    best_idx = int(np.argmax(f1_scores[:-1]))  # last point has no threshold
    return float(thresholds[best_idx])


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cfg: _DotDict,
) -> float:
    """
    Find the classification threshold that minimises total business cost.

    Cost model:
        - False Negative (missed churner): customer leaves → lose 12 months CLV
          cost_fn = avg_monthly_value × 12
        - False Positive (unnecessary outreach): waste one retention campaign
          cost_fp = avg_monthly_value × 0.5   (half a month as offer cost)

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted churn probabilities (class=1).
        cfg:    Project configuration object (reads business.avg_customer_monthly_value).

    Returns:
        float: Threshold in [0, 1] that minimises total business cost.
    """
    monthly_val = cfg.business.avg_customer_monthly_value
    cost_fn = monthly_val * 12   # lose 12 months of revenue per missed churner
    cost_fp = monthly_val * 0.5  # half a month's revenue wasted on false outreach

    thresholds = np.linspace(0.01, 0.99, 200)
    costs = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        costs.append(fn * cost_fn + fp * cost_fp)

    best_idx = int(np.argmin(costs))
    return float(thresholds[best_idx])


# ---------------------------------------------------------------------------
# KS Statistic
# ---------------------------------------------------------------------------

def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Kolmogorov–Smirnov statistic: max separation between TPR and FPR curves.

    Industry target for telecom: 45–55.  Returned as a value in [0, 100].

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted churn probabilities.

    Returns:
        float: KS statistic × 100 (e.g., 52.3 means 52.3% separation).
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)) * 100)


# ---------------------------------------------------------------------------
# Calibration analysis
# ---------------------------------------------------------------------------

def calibration_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Compute calibration curve: compare mean predicted vs. actual churn rate
    per probability decile.

    Args:
        y_true:  Binary ground-truth labels.
        y_prob:  Predicted churn probabilities.
        n_bins:  Number of equal-width probability bins (default 10).

    Returns:
        dict with keys:
            mean_predicted  — list of mean predicted prob per bin
            fraction_positive — list of actual churn rate per bin
            bin_edges       — list of bin boundary values
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos = [], []

    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        mean_pred.append(float(y_prob[mask].mean()))
        frac_pos.append(float(y_true[mask].mean()))

    return {
        "mean_predicted": mean_pred,
        "fraction_positive": frac_pos,
        "bin_edges": bins.tolist(),
    }


# ---------------------------------------------------------------------------
# Business metrics
# ---------------------------------------------------------------------------

def revenue_at_risk(
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    cfg: _DotDict,
) -> float:
    """
    Estimate the total monthly revenue at risk from predicted churners.

    Args:
        y_pred: Binary predictions at chosen threshold.
        y_prob: Predicted churn probabilities.
        cfg:    Project configuration.

    Returns:
        float: Total monthly revenue at risk (USD).
    """
    monthly_val = cfg.business.avg_customer_monthly_value
    predicted_churners = int(y_pred.sum())
    return float(predicted_churners * monthly_val)


def retention_roi(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    cfg: _DotDict,
) -> dict:
    """
    Estimate the ROI of a retention campaign targeting all predicted churners.

    Campaign model:
        - Retention success rate: cfg.business.retention_success_rate (35%)
        - Revenue saved per retained customer: avg_monthly_value × 12
        - Campaign cost per customer: avg_monthly_value × 0.5

    Args:
        y_pred: Binary predictions at chosen threshold.
        y_true: Ground-truth labels.
        cfg:    Project configuration.

    Returns:
        dict with:
            true_positives   — actual churners we identified
            false_positives  — non-churners we targeted (wasted spend)
            revenue_saved    — estimated monthly revenue saved
            campaign_cost    — total campaign spend
            net_roi          — revenue_saved − campaign_cost
            roi_pct          — net_roi / campaign_cost × 100
    """
    monthly_val = cfg.business.avg_customer_monthly_value
    success_rate = cfg.business.retention_success_rate
    clv = monthly_val * 12
    campaign_cost_per = monthly_val * 0.5

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())

    revenue_saved = tp * success_rate * clv
    campaign_cost = (tp + fp) * campaign_cost_per
    net_roi = revenue_saved - campaign_cost
    roi_pct = (net_roi / campaign_cost * 100) if campaign_cost > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "revenue_saved": float(revenue_saved),
        "campaign_cost": float(campaign_cost),
        "net_roi": float(net_roi),
        "roi_pct": float(roi_pct),
    }


def lift_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_deciles: int = 10,
) -> dict:
    """
    Compute lift curve: how much better than random targeting at each decile.

    Sort customers by predicted churn probability (descending), then measure
    cumulative churn rate vs. the baseline (overall churn rate).

    Args:
        y_true:    Binary ground-truth labels.
        y_prob:    Predicted churn probabilities.
        n_deciles: Number of deciles (default 10).

    Returns:
        dict with:
            decile     — list of decile numbers [1..n_deciles]
            lift       — cumulative lift at each decile
            cum_gains  — cumulative % of churners captured at each decile
    """
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]

    n = len(y_sorted)
    baseline_rate = y_true.mean()
    decile_size = n // n_deciles

    deciles, lifts, cum_gains = [], [], []
    for i in range(1, n_deciles + 1):
        top_n = i * decile_size
        top_churn_rate = y_sorted[:top_n].mean()
        lifts.append(float(top_churn_rate / baseline_rate) if baseline_rate > 0 else 1.0)
        cum_gains.append(float(y_sorted[:top_n].sum() / y_true.sum()) if y_true.sum() > 0 else 0.0)
        deciles.append(i)

    return {
        "decile": deciles,
        "lift": lifts,
        "cum_gains": cum_gains,
    }


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cfg: _DotDict,
) -> dict:
    """
    Run the full 12-metric evaluation for one model.

    Computes both optimal thresholds, applies each, and returns a unified
    metrics dict suitable for logging, dashboard display, and JSON export.

    Args:
        model_name: Identifier string for logging.
        y_true:     Ground-truth labels (numpy array).
        y_prob:     Predicted churn probabilities for class=1.
        cfg:        Project configuration object.

    Returns:
        dict containing all 12 metrics plus threshold values and lift/calibration
        data structures for dashboard rendering.
    """
    logger.info(f"Evaluating {model_name}...")

    # --- Optimal thresholds ---
    thresh_f1 = find_f1_optimal_threshold(y_true, y_prob)
    thresh_cost = find_cost_optimal_threshold(y_true, y_prob, cfg)

    y_pred_f1 = (y_prob >= thresh_f1).astype(int)
    y_pred_cost = (y_prob >= thresh_cost).astype(int)

    # --- ML metrics (at F1-optimal threshold) ---
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred_f1, zero_division=0))
    precision = float(precision_score(y_true, y_pred_f1, zero_division=0))
    recall = float(recall_score(y_true, y_pred_f1, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred_f1))
    ks = ks_statistic(y_true, y_prob)
    brier = float(brier_score_loss(y_true, y_prob))
    calibration = calibration_analysis(y_true, y_prob)

    # --- Business metrics (at cost-optimal threshold) ---
    rev_at_risk = revenue_at_risk(y_pred_cost, y_prob, cfg)
    roi_data = retention_roi(y_pred_cost, y_true, cfg)
    lift_data = lift_curve(y_true, y_prob)

    metrics = {
        # Identifiers
        "model_name": model_name,
        # Thresholds
        "threshold_f1_optimal": round(thresh_f1, 4),
        "threshold_cost_optimal": round(thresh_cost, 4),
        # ML metrics
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1_score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mcc": round(mcc, 4),
        "ks_statistic": round(ks, 2),
        "brier_score": round(brier, 4),
        # Business metrics
        "revenue_at_risk": round(rev_at_risk, 2),
        "retention_roi": roi_data,
        # Data structures for visualisation
        "calibration": calibration,
        "lift_curve": lift_data,
    }

    logger.info(
        f"{model_name} — ROC-AUC: {roc_auc:.4f}, PR-AUC: {pr_auc:.4f}, "
        f"F1: {f1:.4f}, KS: {ks:.1f}, Brier: {brier:.4f}"
    )
    logger.info(
        f"{model_name} — Revenue@Risk: ${rev_at_risk:,.0f}, "
        f"Retention ROI: ${roi_data['net_roi']:,.0f} ({roi_data['roi_pct']:.1f}%)"
    )

    return metrics


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """
    Build a summary DataFrame from multiple model evaluation results.

    Args:
        results: Dict mapping model_name → metrics dict from evaluate_model().

    Returns:
        pd.DataFrame: One row per model, sorted by ROC-AUC descending.
    """
    rows = []
    scalar_keys = [
        "model_name", "roc_auc", "pr_auc", "f1_score",
        "precision", "recall", "mcc", "ks_statistic", "brier_score",
        "threshold_f1_optimal", "threshold_cost_optimal", "revenue_at_risk",
    ]
    for name, m in results.items():
        row = {k: m[k] for k in scalar_keys if k in m}
        row["retention_roi_net"] = m.get("retention_roi", {}).get("net_roi", 0.0)
        row["retention_roi_pct"] = m.get("retention_roi", {}).get("roi_pct", 0.0)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df
