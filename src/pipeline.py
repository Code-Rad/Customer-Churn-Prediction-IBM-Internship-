"""
End-to-end pipeline orchestrator for the Customer Churn Prediction System.

Runs the complete training and evaluation workflow in strict order:
    1.  Load raw CSV data
    2.  Validate data quality
    3.  Train/test split (FIRST — before any preprocessing fitting)
    4.  Feature engineering (fit on train only)
    5.  Build preprocessors (tree + Neural Network variants)
    6.  Preprocess train and test sets
    7.  Train all 5 individual models
    8.  Tune XGBoost with Optuna (150 trials)
    9.  Train tuned XGBoost + stacked ensemble
    10. Compute SHAP values on raw XGBoost (before calibration)
    11. Calibrate XGBoost (isotonic, cv=5)
    12. Evaluate all models (12 metrics each)
    13. Save models, evaluation report, and predictions

Outputs (all in data/processed/ and data/models/):
    - evaluation_report.json    — full metrics for all models
    - model_comparison.csv      — summary table sorted by ROC-AUC
    - test_predictions.csv      — risk-tiered predictions on the test set
    - shap_summary.json         — global SHAP feature importance
    - {model_name}_best.joblib  — best trained models (in data/models/)

Usage:
    python src/pipeline.py              # full training run
    python -c "from src.pipeline import run_pipeline; run_pipeline()"
"""

from __future__ import annotations

import json
import joblib
from pathlib import Path

import numpy as np

from src.data.loader import load_raw_data
from src.data.preprocessor import (
    build_nn_preprocessor,
    build_preprocessor,
    get_feature_names,
    split_data,
)
from src.data.validator import validate_data
from src.explainability.shap_analyzer import ShapAnalyzer
from src.features.engineer import FeatureEngineer
from src.models.evaluator import compare_models, evaluate_model
from src.models.predictor import calibrate_model, predict_batch
from src.models.trainer import (
    build_all_models,
    build_stacked_ensemble,
    save_model,
    train_model,
)
from src.models.tuner import build_tuned_xgboost, tune_xgboost
from sklearn.metrics import roc_curve as _sk_roc_curve, precision_recall_curve as _sk_pr_curve
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_pipeline(config_path: str | None = None) -> dict:
    """
    Execute the full training and evaluation pipeline.

    Args:
        config_path: Optional path to config.yaml. If None, uses the default
                     location (project root / config / config.yaml).

    Returns:
        dict: Evaluation results keyed by model name, each containing the
              full metrics dict from evaluator.evaluate_model().
    """
    cfg = load_config(config_path)
    root = Path(__file__).parent.parent
    processed_dir = root / cfg.paths.processed_data
    processed_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Step 1–2: Load and validate
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 1: Loading data")
    logger.info("=" * 60)
    df = load_raw_data(cfg)

    logger.info("STEP 2: Validating data")
    report = validate_data(df, cfg)
    logger.info(f"Validation: {report}")

    # ------------------------------------------------------------------ #
    # Step 3: Split FIRST (zero leakage protocol)
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 3: Train/test split")
    logger.info("=" * 60)
    X_train_raw, X_test_raw, y_train, y_test = split_data(df, cfg)

    # ------------------------------------------------------------------ #
    # Step 4: Feature engineering (fit on train only)
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 4: Feature engineering")
    logger.info("=" * 60)
    fe = FeatureEngineer(cfg)
    X_train_fe = fe.fit_transform(X_train_raw)
    X_test_fe = fe.transform(X_test_raw)

    # ------------------------------------------------------------------ #
    # Step 5–6: Preprocessing (fit on train only)
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 5-6: Preprocessing")
    logger.info("=" * 60)
    prep_tree = build_preprocessor(cfg)
    prep_nn = build_nn_preprocessor(cfg)

    X_train = prep_tree.fit_transform(X_train_fe)
    X_test = prep_tree.transform(X_test_fe)
    X_train_nn = prep_nn.fit_transform(X_train_fe)
    X_test_nn = prep_nn.transform(X_test_fe)

    feature_names = get_feature_names(prep_tree)
    y_train_np = y_train.values
    y_test_np = y_test.values

    logger.info(
        f"Train shape: {X_train.shape}, Test shape: {X_test.shape}, "
        f"Features: {len(feature_names)}"
    )

    # ------------------------------------------------------------------ #
    # Step 7: Train all 5 individual models
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 7: Training all 5 individual models")
    logger.info("=" * 60)
    base_models = build_all_models(cfg)
    trained = {}

    for name, model in base_models.items():
        X_tr = X_train_nn if name == "neural_network" else X_train
        trained[name] = train_model(model, X_tr, y_train_np, name)
        save_model(trained[name], name, cfg)

    # ------------------------------------------------------------------ #
    # Step 8: Tune XGBoost with Optuna
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 8: Optuna hyperparameter tuning (XGBoost)")
    logger.info("=" * 60)
    best_params = tune_xgboost(X_train, y_train_np, cfg)
    xgb_tuned_raw = build_tuned_xgboost(best_params)
    xgb_tuned_raw = train_model(xgb_tuned_raw, X_train, y_train_np, "xgboost_tuned")
    trained["xgboost_tuned"] = xgb_tuned_raw
    save_model(xgb_tuned_raw, "xgboost_tuned", cfg)

    # ------------------------------------------------------------------ #
    # Step 9: Stacked ensemble
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 9: Training stacked ensemble")
    logger.info("=" * 60)
    stack = build_stacked_ensemble(cfg)
    stack = train_model(stack, X_train, y_train_np, "stacked_ensemble")
    trained["stacked_ensemble"] = stack
    save_model(stack, "stacked_ensemble", cfg)

    # ------------------------------------------------------------------ #
    # Step 10: SHAP on raw tuned XGBoost (before calibration)
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 10: Computing SHAP values (raw XGBoost)")
    logger.info("=" * 60)
    shap_analyzer = ShapAnalyzer(xgb_tuned_raw, feature_names)
    shap_analyzer.fit(X_test)
    shap_summary = shap_analyzer.summary_dict()

    shap_path = processed_dir / "shap_summary.json"
    with open(shap_path, "w") as f:
        json.dump(shap_summary, f, indent=2)
    logger.info(f"SHAP summary saved -> {shap_path}")

    # ------------------------------------------------------------------ #
    # Step 11: Calibrate tuned XGBoost
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 11: Calibrating XGBoost")
    logger.info("=" * 60)
    xgb_calibrated = calibrate_model(xgb_tuned_raw, X_train, y_train_np, cfg)
    trained["xgboost_calibrated"] = xgb_calibrated
    save_model(xgb_calibrated, "xgboost_calibrated", cfg)

    # ------------------------------------------------------------------ #
    # Step 12: Evaluate all models
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 12: Evaluating all models")
    logger.info("=" * 60)
    eval_results: dict[str, dict] = {}

    for name, model in trained.items():
        X_te = X_test_nn if name == "neural_network" else X_test
        try:
            y_prob = model.predict_proba(X_te)[:, 1]
            metrics = evaluate_model(name, y_test_np, y_prob, cfg)
            eval_results[name] = metrics
        except Exception as exc:
            logger.warning(f"Evaluation failed for {name}: {exc}")

    # ------------------------------------------------------------------ #
    # Step 13: Save outputs
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("STEP 13: Saving outputs")
    logger.info("=" * 60)

    # Evaluation report JSON (scalar metrics only — strip non-serialisable data)
    serialisable_report = {}
    for name, m in eval_results.items():
        serialisable_report[name] = {
            k: v for k, v in m.items()
            if not isinstance(v, (dict, list, np.ndarray))
        }
        serialisable_report[name]["retention_roi"] = m.get("retention_roi", {})

    report_path = processed_dir / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(serialisable_report, f, indent=2)
    logger.info(f"Evaluation report -> {report_path}")

    # Model comparison CSV
    comparison_df = compare_models(eval_results)
    comparison_path = processed_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(f"Model comparison -> {comparison_path}")

    # ROC and PR curve coordinates for all models (dashboard needs these)
    roc_curves_data: dict = {}
    for name, model in trained.items():
        X_te = X_test_nn if name == "neural_network" else X_test
        try:
            y_prob = model.predict_proba(X_te)[:, 1]
            fpr, tpr, _ = _sk_roc_curve(y_test_np, y_prob)
            prec, rec, _ = _sk_pr_curve(y_test_np, y_prob)
            roc_curves_data[name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "precision": prec.tolist(),
                "recall": rec.tolist(),
            }
        except Exception as exc:
            logger.warning(f"Curve data failed for {name}: {exc}")

    roc_path = processed_dir / "roc_curves.json"
    with open(roc_path, "w") as f:
        json.dump(roc_curves_data, f)
    logger.info(f"ROC/PR curve data -> {roc_path}")

    # SHAP values matrix + feature names for per-customer dashboard
    shap_values_path = processed_dir / "shap_values.npy"
    np.save(shap_values_path, shap_analyzer.shap_values)
    shap_feat_path = processed_dir / "shap_feature_names.json"
    with open(shap_feat_path, "w") as f:
        json.dump(feature_names, f)
    logger.info(f"SHAP values matrix -> {shap_values_path}")

    # Save fitted preprocessors for score-new-customers page
    prep_bundle = {
        "feature_engineer": fe,
        "preprocessor_tree": prep_tree,
        "preprocessor_nn": prep_nn,
        "feature_names": feature_names,
    }
    prep_path = processed_dir / "preprocessors.joblib"
    joblib.dump(prep_bundle, prep_path)
    logger.info(f"Preprocessors -> {prep_path}")

    # Test set predictions from best calibrated model
    best_model_name = comparison_df.iloc[0]["model_name"]
    best_model = trained[best_model_name]
    X_best = X_test_nn if best_model_name == "neural_network" else X_test

    # Use cost-optimal threshold from the best model's evaluation
    best_threshold = eval_results[best_model_name].get("threshold_cost_optimal", 0.5)
    customer_ids = X_test_raw.index.astype(str).tolist()
    predictions_df = predict_batch(
        best_model, X_best, cfg,
        threshold=best_threshold,
        customer_ids=customer_ids,
    )
    # Also add y_true for dashboard filtering
    predictions_df["actual_churn"] = y_test_np
    predictions_path = processed_dir / "test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    logger.info(f"Test predictions -> {predictions_path}")

    # Save best model name for dashboard to know which model was primary
    meta = {"best_model": best_model_name, "threshold": best_threshold}
    with open(processed_dir / "pipeline_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best model: {best_model_name}")
    best_metrics = eval_results[best_model_name]
    logger.info(
        f"  ROC-AUC: {best_metrics['roc_auc']:.4f} | "
        f"PR-AUC: {best_metrics['pr_auc']:.4f} | "
        f"F1: {best_metrics['f1_score']:.4f} | "
        f"KS: {best_metrics['ks_statistic']:.1f}"
    )

    return eval_results


if __name__ == "__main__":
    run_pipeline()
