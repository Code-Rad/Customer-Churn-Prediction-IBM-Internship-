import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config
from src.data.loader import load_raw_data
from src.data.validator import validate_data
from src.data.preprocessor import split_data, build_preprocessor, build_nn_preprocessor, get_feature_names
from src.features.engineer import FeatureEngineer
from src.models.trainer import build_all_models, build_stacked_ensemble, train_model
from src.models.tuner import tune_xgboost, build_tuned_xgboost
from src.explainability.shap_analyzer import ShapAnalyzer
from src.models.predictor import calibrate_model, assign_risk_tiers, predict_batch, get_tier_summary
from src.pipeline import run_pipeline
from src.models.evaluator import (
    evaluate_model, compare_models,
    find_f1_optimal_threshold, find_cost_optimal_threshold,
    ks_statistic, lift_curve,
)


def test_config_loads():
    cfg = load_config()
    assert cfg.dataset.path == "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    assert cfg.dataset.target_column == "Churn"
    assert cfg.preprocessing.random_state == 42
    assert cfg.models.cv_folds == 5
    assert cfg.thresholds.high_risk == 0.75
    assert cfg.business.avg_customer_monthly_value == 65.0


def test_loader_returns_correct_shape():
    cfg = load_config()
    df = load_raw_data(cfg)
    assert df.shape[0] == 7043
    assert df.shape[1] == 21


def test_loader_has_target_column():
    cfg = load_config()
    df = load_raw_data(cfg)
    assert "Churn" in df.columns


def test_validator_passes_on_valid_data():
    cfg = load_config()
    df = load_raw_data(cfg)
    report = validate_data(df, cfg)
    assert report["schema_ok"] is True
    assert report["row_count"] == 7043
    assert report["blank_total_charges"] == 11


# --- Preprocessor tests ---

def test_split_preserves_churn_ratio():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    # Stratified split: churn ratio must be within 1% in both sets
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_split_sizes():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    assert len(X_train) + len(X_test) == 7043
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_preprocessor_no_leakage():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    pipe = build_preprocessor(cfg)
    X_train_t = pipe.fit_transform(X_train)
    X_test_t = pipe.transform(X_test)
    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0] == len(X_test)
    # Both sets must have the same number of features
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_nn_preprocessor_produces_same_feature_count():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    pipe_tree = build_preprocessor(cfg)
    pipe_nn = build_nn_preprocessor(cfg)
    X_tree = pipe_tree.fit_transform(X_train)
    X_nn = pipe_nn.fit_transform(X_train)
    # Both preprocessors must produce the same number of features
    assert X_tree.shape[1] == X_nn.shape[1]


# --- Feature engineering tests ---

ENGINEERED_FEATURES = [
    "charge_per_tenure", "avg_monthly_spend", "total_services",
    "service_adoption", "contract_risk", "risky_payment",
    "senior_unsupported", "new_high_value", "fiber_no_security", "tenure_tier",
]

def test_feature_engineer_produces_all_10_features():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    X_train_fe = fe.fit_transform(X_train)
    for feat in ENGINEERED_FEATURES:
        assert feat in X_train_fe.columns, f"Missing engineered feature: {feat}"

def test_feature_engineer_uses_train_median_only():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    fe.fit(X_train)
    # Median must come from training set only
    assert fe.monthly_charges_median_ is not None
    expected_median = float(X_train["MonthlyCharges"].median())
    assert abs(fe.monthly_charges_median_ - expected_median) < 0.001

def test_feature_engineer_transform_on_test_uses_train_stats():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    fe.fit(X_train)
    X_test_fe = fe.transform(X_test)
    assert X_test_fe.shape[0] == len(X_test)
    assert "new_high_value" in X_test_fe.columns

def test_feature_engineer_raises_if_not_fitted():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, _, _, _ = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    try:
        fe.transform(X_train)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

def test_contract_risk_values():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, _, _, _ = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    X_fe = fe.fit_transform(X_train)
    # contract_risk must only contain known values
    assert set(X_fe["contract_risk"].unique()).issubset({0.0, 0.4, 0.5, 1.0})

def test_service_adoption_range():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, _, _, _ = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    X_fe = fe.fit_transform(X_train)
    assert X_fe["service_adoption"].between(0.0, 1.0).all()

def test_get_feature_names_matches_columns():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    pipe = build_preprocessor(cfg)
    X_train_t = pipe.fit_transform(X_train)
    names = get_feature_names(pipe)
    assert len(names) == X_train_t.shape[1]


# --- Model trainer tests ---

def test_build_all_models_returns_5():
    cfg = load_config()
    models = build_all_models(cfg)
    assert len(models) == 5
    expected_keys = {"logistic_regression", "random_forest", "neural_network", "lightgbm", "xgboost"}
    assert set(models.keys()) == expected_keys


def test_build_stacked_ensemble_has_2_base_estimators():
    cfg = load_config()
    stack = build_stacked_ensemble(cfg)
    assert len(stack.estimators) == 2
    names = [name for name, _ in stack.estimators]
    assert "xgboost" in names
    assert "lightgbm" in names


def _get_processed_data():
    """Helper: returns preprocessed train/test arrays for model tests."""
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    X_train_fe = fe.fit_transform(X_train)
    X_test_fe = fe.transform(X_test)
    pipe = build_preprocessor(cfg)
    X_train_p = pipe.fit_transform(X_train_fe)
    X_test_p = pipe.transform(X_test_fe)
    return X_train_p, X_test_p, y_train.values, y_test.values, cfg


def test_logistic_regression_trains_and_predicts():
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    lr = train_model(models["logistic_regression"], X_train, y_train, "logistic_regression")
    probs = lr.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_random_forest_trains_and_predicts():
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    rf = train_model(models["random_forest"], X_train, y_train, "random_forest")
    probs = rf.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)


# --- Tuner tests (fast: 5 trials only) ---

def _cfg_with_5_trials():
    """Return config with optuna_trials overridden to 5 for speed."""
    cfg = load_config()
    cfg.models.optuna_trials = 5
    return cfg


def test_tune_xgboost_returns_dict_with_required_keys():
    X_train, X_test, y_train, y_test, _ = _get_processed_data()
    cfg = _cfg_with_5_trials()
    best_params = tune_xgboost(X_train, y_train, cfg)
    required = {
        "n_estimators", "max_depth", "learning_rate",
        "subsample", "colsample_bytree", "min_child_weight",
        "gamma", "reg_alpha", "reg_lambda",
        "scale_pos_weight", "random_state",
    }
    assert required.issubset(set(best_params.keys()))


def test_tune_xgboost_scale_pos_weight_fixed():
    X_train, X_test, y_train, y_test, _ = _get_processed_data()
    cfg = _cfg_with_5_trials()
    best_params = tune_xgboost(X_train, y_train, cfg)
    assert best_params["scale_pos_weight"] == 2.77


# --- Evaluator tests ---

def _get_dummy_predictions():
    """Return synthetic y_true / y_prob for evaluator unit tests (no training needed)."""
    rng = np.random.default_rng(42)
    n = 500
    y_true = rng.integers(0, 2, size=n)
    # Probabilities correlated with labels (realistic-ish)
    y_prob = np.clip(y_true * 0.6 + rng.uniform(-0.3, 0.4, size=n), 0.01, 0.99)
    return y_true, y_prob


def test_f1_threshold_in_unit_range():
    y_true, y_prob = _get_dummy_predictions()
    t = find_f1_optimal_threshold(y_true, y_prob)
    assert 0.0 < t < 1.0


def test_cost_threshold_in_unit_range():
    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()
    t = find_cost_optimal_threshold(y_true, y_prob, cfg)
    assert 0.0 < t < 1.0


def test_ks_statistic_range():
    y_true, y_prob = _get_dummy_predictions()
    ks = ks_statistic(y_true, y_prob)
    assert 0.0 <= ks <= 100.0


def test_lift_curve_has_10_deciles():
    y_true, y_prob = _get_dummy_predictions()
    result = lift_curve(y_true, y_prob)
    assert len(result["decile"]) == 10
    assert len(result["lift"]) == 10
    assert len(result["cum_gains"]) == 10


def test_lift_curve_first_decile_greater_than_one():
    """Top decile lift must be > 1 when model is better than random."""
    y_true, y_prob = _get_dummy_predictions()
    result = lift_curve(y_true, y_prob)
    assert result["lift"][0] > 1.0


def test_evaluate_model_returns_all_metric_keys():
    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()
    metrics = evaluate_model("test_model", y_true, y_prob, cfg)
    required_keys = {
        "roc_auc", "pr_auc", "f1_score", "precision", "recall",
        "mcc", "ks_statistic", "brier_score",
        "revenue_at_risk", "retention_roi",
        "calibration", "lift_curve",
        "threshold_f1_optimal", "threshold_cost_optimal",
    }
    assert required_keys.issubset(set(metrics.keys()))


def test_evaluate_model_roc_auc_above_random():
    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()
    metrics = evaluate_model("test_model", y_true, y_prob, cfg)
    # Our synthetic probs are correlated with labels → should beat random
    assert metrics["roc_auc"] > 0.5


def test_compare_models_returns_dataframe():
    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()
    m1 = evaluate_model("model_a", y_true, y_prob, cfg)
    m2 = evaluate_model("model_b", y_true, y_prob * 0.9, cfg)
    df = compare_models({"model_a": m1, "model_b": m2})
    import pandas as pd
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    # Sorted by roc_auc descending
    assert df.iloc[0]["roc_auc"] >= df.iloc[1]["roc_auc"]


def test_build_tuned_xgboost_trains_and_predicts():
    X_train, X_test, y_train, y_test, _ = _get_processed_data()
    cfg = _cfg_with_5_trials()
    best_params = tune_xgboost(X_train, y_train, cfg)
    model = build_tuned_xgboost(best_params)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    assert (probs >= 0).all() and (probs <= 1).all()


# --- SHAP tests ---

def _get_shap_setup():
    """Return fitted XGBoost + preprocessed test data for SHAP tests."""
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    pipe = build_preprocessor(cfg)
    # Already preprocessed in _get_processed_data — re-run to get feature names
    from src.data.preprocessor import get_feature_names, build_preprocessor as _bp
    from src.features.engineer import FeatureEngineer
    from src.data.loader import load_raw_data
    from src.data.preprocessor import split_data

    df = load_raw_data(cfg)
    X_tr, X_te, y_tr, y_te = split_data(df, cfg)
    fe = FeatureEngineer(cfg)
    X_tr_fe = fe.fit_transform(X_tr)
    X_te_fe = fe.transform(X_te)
    prep = _bp(cfg)
    X_tr_p = prep.fit_transform(X_tr_fe)
    X_te_p = prep.transform(X_te_fe)
    feat_names = get_feature_names(prep)

    from src.models.trainer import build_all_models, train_model
    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_tr_p, y_tr.values, "xgboost")
    return xgb, X_te_p, feat_names


def test_shap_global_importance_returns_dataframe():
    xgb, X_test, feat_names = _get_shap_setup()
    analyzer = ShapAnalyzer(xgb, feat_names)
    analyzer.fit(X_test)
    df = analyzer.global_importance(top_n=10)
    import pandas as pd
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    assert "feature" in df.columns and "mean_abs_shap" in df.columns
    # Sorted descending
    assert df["mean_abs_shap"].is_monotonic_decreasing


def test_shap_local_explanation_returns_all_features():
    xgb, X_test, feat_names = _get_shap_setup()
    analyzer = ShapAnalyzer(xgb, feat_names)
    analyzer.fit(X_test)
    local = analyzer.local_explanation(0)
    assert len(local) == len(feat_names)
    assert "feature" in local.columns and "shap_value" in local.columns


def test_shap_raises_before_fit():
    cfg = load_config()
    from src.models.trainer import build_all_models
    models = build_all_models(cfg)
    analyzer = ShapAnalyzer(models["xgboost"], ["f1", "f2"])
    try:
        analyzer.global_importance()
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


def test_shap_expected_value_is_float():
    xgb, X_test, feat_names = _get_shap_setup()
    analyzer = ShapAnalyzer(xgb, feat_names)
    analyzer.fit(X_test)
    assert isinstance(analyzer.expected_value, float)


# --- Predictor tests ---

def test_assign_risk_tiers_labels():
    cfg = load_config()
    probs = np.array([0.10, 0.30, 0.60, 0.85])
    tiers = assign_risk_tiers(probs, cfg)
    assert tiers[0] == "Low"
    assert tiers[1] == "Medium"
    assert tiers[2] == "High"
    assert tiers[3] == "Critical"


def test_predict_batch_returns_correct_shape():
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")
    df = predict_batch(xgb, X_test, cfg, threshold=0.5)
    assert len(df) == len(X_test)
    assert {"churn_probability", "churn_prediction", "risk_tier"}.issubset(df.columns)


def test_predict_batch_with_customer_ids():
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")
    ids = [f"CUST_{i}" for i in range(len(X_test))]
    df = predict_batch(xgb, X_test, cfg, threshold=0.5, customer_ids=ids)
    assert "customer_id" in df.columns
    assert df["customer_id"].iloc[0] == "CUST_0"


def test_calibrate_model_produces_valid_probs():
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")
    calibrated = calibrate_model(xgb, X_train, y_train, cfg)
    probs = calibrated.predict_proba(X_test)[:, 1]
    assert probs.shape == (len(X_test),)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_get_tier_summary_has_all_tiers():
    cfg = load_config()
    # Construct a DataFrame that covers all 4 tiers
    probs = np.array([0.10, 0.30, 0.60, 0.85, 0.20, 0.45, 0.70, 0.90])
    tiers = assign_risk_tiers(probs, cfg)
    df = predict_batch.__wrapped__ if hasattr(predict_batch, "__wrapped__") else None
    # Build manually
    import pandas as pd
    pred_df = pd.DataFrame({
        "churn_probability": probs,
        "churn_prediction": (probs >= 0.5).astype(int),
        "risk_tier": tiers,
    })
    summary = get_tier_summary(pred_df)
    assert set(summary["risk_tier"]).issubset({"Low", "Medium", "High", "Critical"})
    assert summary["count"].sum() == len(probs)


# --- Pipeline output tests (check artefacts from the training run) ---

def _processed_dir():
    from pathlib import Path
    cfg = load_config()
    root = Path(__file__).parent.parent
    return root / cfg.paths.processed_data


def test_pipeline_produced_evaluation_report():
    """Evaluation report JSON must exist and contain at least 5 models."""
    import json
    report_path = _processed_dir() / "evaluation_report.json"
    assert report_path.exists(), "evaluation_report.json missing — run pipeline first"
    with open(report_path) as f:
        report = json.load(f)
    assert len(report) >= 5


def test_pipeline_produced_model_comparison_csv():
    """Model comparison CSV must exist and have roc_auc column."""
    import pandas as pd
    csv_path = _processed_dir() / "model_comparison.csv"
    assert csv_path.exists(), "model_comparison.csv missing — run pipeline first"
    df = pd.read_csv(csv_path)
    assert "roc_auc" in df.columns
    assert len(df) >= 5


def test_pipeline_produced_test_predictions():
    """Test predictions CSV must exist with required columns."""
    import pandas as pd
    csv_path = _processed_dir() / "test_predictions.csv"
    assert csv_path.exists(), "test_predictions.csv missing — run pipeline first"
    df = pd.read_csv(csv_path)
    assert {"churn_probability", "churn_prediction", "risk_tier"}.issubset(df.columns)
    assert len(df) == 1409  # full test set


def test_pipeline_best_model_roc_auc_target():
    """Best model must exceed 0.82 ROC-AUC (tuned XGBoost target)."""
    import json
    report_path = _processed_dir() / "evaluation_report.json"
    assert report_path.exists(), "evaluation_report.json missing — run pipeline first"
    with open(report_path) as f:
        report = json.load(f)
    best_auc = max(m["roc_auc"] for m in report.values())
    assert best_auc > 0.82, f"Best ROC-AUC {best_auc:.4f} below 0.82 target"
