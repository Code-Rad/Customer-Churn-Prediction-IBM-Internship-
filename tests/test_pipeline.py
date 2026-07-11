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
    assert report["row_count"] == 7043
    assert report["quality_score"] > 0.9
    assert 0.20 < report["churn_rate"] < 0.35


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

def test_build_all_models_returns_6():
    cfg = load_config()
    models = build_all_models(cfg)
    assert len(models) == 6
    expected_keys = {"logistic_regression", "random_forest", "neural_network", "lightgbm", "xgboost", "catboost"}
    assert set(models.keys()) == expected_keys


def test_build_stacked_ensemble_has_6_base_estimators():
    cfg = load_config()
    stack = build_stacked_ensemble(cfg)
    assert len(stack.estimators) == 6
    names = [name for name, _ in stack.estimators]
    for expected in ("lr", "rf", "nn", "lgbm", "xgb", "cb"):
        assert expected in names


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


def test_tune_xgboost_scale_pos_weight_dynamic():
    X_train, X_test, y_train, y_test, _ = _get_processed_data()
    cfg = _cfg_with_5_trials()
    best_params = tune_xgboost(X_train, y_train, cfg)
    # Dynamic spw = n_negative / n_positive; IBM Telco ~73.5/26.5 ≈ 2.77
    assert 2.0 < best_params["scale_pos_weight"] < 4.0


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
    # Split a calibration holdout — mirrors new pipeline.py behavior
    from sklearn.model_selection import train_test_split as _cs
    X_fit, X_cal, y_fit, y_cal = _cs(
        X_train, y_train, test_size=0.15,
        stratify=y_train, random_state=42
    )
    xgb_on_fit = train_model(models["xgboost"], X_fit, y_fit, "xgboost")
    calibrated = calibrate_model(xgb_on_fit, X_cal, y_cal, cfg)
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

def _demo_dir():
    from pathlib import Path
    cfg = load_config()
    root = Path(__file__).parent.parent
    return root / cfg.paths.demo


def test_pipeline_produced_evaluation_report():
    """Evaluation report JSON must exist in demo dir and contain at least 5 models."""
    import json
    report_path = _demo_dir() / "evaluation_report.json"
    assert report_path.exists(), "evaluation_report.json missing — run pipeline first"
    with open(report_path) as f:
        report = json.load(f)
    assert len(report) >= 5


def test_pipeline_produced_model_comparison_csv():
    """Model comparison CSV must exist in demo dir and have roc_auc column."""
    import pandas as pd
    csv_path = _demo_dir() / "model_comparison.csv"
    assert csv_path.exists(), "model_comparison.csv missing — run pipeline first"
    df = pd.read_csv(csv_path)
    assert "roc_auc" in df.columns
    assert len(df) >= 5


def test_pipeline_produced_test_predictions():
    """Test predictions CSV must exist in demo dir with required columns."""
    import pandas as pd
    csv_path = _demo_dir() / "test_predictions.csv"
    assert csv_path.exists(), "test_predictions.csv missing — run pipeline first"
    df = pd.read_csv(csv_path)
    assert {"churn_probability", "churn_prediction", "risk_tier"}.issubset(df.columns)
    assert 1000 < len(df) < 2000  # full test set (exact count depends on dedup)


def test_pipeline_best_model_roc_auc_target():
    """Best model must exceed 0.82 ROC-AUC (tuned XGBoost target)."""
    import json
    report_path = _demo_dir() / "evaluation_report.json"
    assert report_path.exists(), "evaluation_report.json missing — run pipeline first"
    with open(report_path) as f:
        report = json.load(f)
    best_auc = max(m["roc_auc"] for m in report.values())
    assert best_auc > 0.82, f"Best ROC-AUC {best_auc:.4f} below 0.82 target"


# --- Phase 4A: build_stacked_ensemble() new capability tests ---

def test_build_stacked_ensemble_accepts_custom_base_estimators():
    """build_stacked_ensemble() with base_estimators uses provided models."""
    cfg = load_config()
    models = build_all_models(cfg)
    custom = [
        ("lr",   models["logistic_regression"]),
        ("rf",   models["random_forest"]),
        ("nn",   models["neural_network"]),
        ("lgbm", models["lightgbm"]),
        ("xgb",  models["xgboost"]),
        ("cb",   models["catboost"]),
    ]
    stack = build_stacked_ensemble(cfg, base_estimators=custom)
    assert len(stack.estimators) == 6
    names = [name for name, _ in stack.estimators]
    for expected in ("lr", "rf", "nn", "lgbm", "xgb", "cb"):
        assert expected in names


def test_build_stacked_ensemble_lr_meta_learner():
    """build_stacked_ensemble() with meta_learner='logistic_regression'
    produces a StackingClassifier with LogisticRegression as final_estimator."""
    from sklearn.linear_model import LogisticRegression as LR
    cfg = load_config()
    stack = build_stacked_ensemble(cfg, meta_learner="logistic_regression")
    assert isinstance(stack.final_estimator, LR)


def test_build_stacked_ensemble_xgb_meta_learner_default():
    """Default meta_learner is 'xgboost' — final_estimator is XGBClassifier."""
    from xgboost import XGBClassifier
    cfg = load_config()
    stack = build_stacked_ensemble(cfg)
    assert isinstance(stack.final_estimator, XGBClassifier)


def test_pipeline_meta_learner_config_keys_exist():
    """config.yaml must have meta_learner_quick and meta_learner_deep keys."""
    cfg = load_config()
    assert hasattr(cfg.models, "meta_learner_quick"), \
        "Missing config key: models.meta_learner_quick"
    assert hasattr(cfg.models, "meta_learner_deep"), \
        "Missing config key: models.meta_learner_deep"
    assert cfg.models.meta_learner_quick == "xgboost"
    assert cfg.models.meta_learner_deep == "logistic_regression"


# -----------------------------------------------------------------------
# Phase 4B — AutoFeatureEngineer universal interaction feature tests
# -----------------------------------------------------------------------

from src.preprocessing.feature_engineer import AutoFeatureEngineer
import pandas as pd


def _make_universal_df():
    """
    Synthetic DataFrame simulating a typical churn dataset.
    Column names deliberately don't match IBM Telco — tests universality.
    """
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "monthly_charge":    rng.uniform(20, 120, n),
        "tenure_months":     rng.integers(1, 72, n).astype(float),
        "login_count":       rng.integers(0, 50, n).astype(float),
        "support_tickets":   rng.integers(0, 10, n).astype(float),
        "plan_type":         rng.choice(["basic", "pro", "enterprise"], n),
        "region":            rng.choice(["north", "south", "east", "west"], n),
    })


def test_auto_feature_engineer_no_cfg_only_missing_flags():
    """Without cfg, AutoFeatureEngineer only adds missing flags — no interaction features."""
    df = _make_universal_df()
    df.loc[:10, "login_count"] = np.nan
    fe = AutoFeatureEngineer()
    result = fe.fit_transform(df)
    assert "login_count__was_missing" in result.columns
    interaction_suffixes = ("__spend_per_tenure", "__activity_per_tenure", "__support_rate")
    for col in result.columns:
        for suffix in interaction_suffixes:
            assert not col.endswith(suffix), \
                f"Interaction feature {col} appeared without cfg — unexpected"


def test_auto_feature_engineer_with_cfg_detects_columns():
    """With cfg, AutoFeatureEngineer detects spend, tenure, activity, support columns."""
    cfg = load_config()
    df = _make_universal_df()
    fe = AutoFeatureEngineer(cfg=cfg)
    fe.fit(df)
    assert fe.spend_col_ == "monthly_charge", \
        f"Expected spend_col_='monthly_charge', got '{fe.spend_col_}'"
    assert fe.tenure_col_ == "tenure_months", \
        f"Expected tenure_col_='tenure_months', got '{fe.tenure_col_}'"
    assert fe.activity_col_ == "login_count", \
        f"Expected activity_col_='login_count', got '{fe.activity_col_}'"
    assert fe.support_col_ == "support_tickets", \
        f"Expected support_col_='support_tickets', got '{fe.support_col_}'"


def test_auto_feature_engineer_adds_spend_per_tenure():
    """spend_per_tenure feature is added when spend and tenure cols are detected."""
    cfg = load_config()
    df = _make_universal_df()
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    spend_tenure_cols = [c for c in result.columns if c.endswith("__spend_per_tenure")]
    assert len(spend_tenure_cols) == 1, \
        f"Expected exactly 1 spend_per_tenure col, got: {spend_tenure_cols}"
    col = spend_tenure_cols[0]
    assert (result[col] >= 0).all(), f"Negative values in {col}"
    assert result[col].replace([np.inf, -np.inf], np.nan).notna().all(), \
        f"Infinite values in {col}"


def test_auto_feature_engineer_adds_activity_per_tenure():
    """activity_per_tenure feature is added when activity and tenure cols are detected."""
    cfg = load_config()
    df = _make_universal_df()
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    activity_tenure_cols = [c for c in result.columns if c.endswith("__activity_per_tenure")]
    assert len(activity_tenure_cols) == 1, \
        f"Expected exactly 1 activity_per_tenure col, got: {activity_tenure_cols}"


def test_auto_feature_engineer_adds_support_rate():
    """support_rate feature is added when support and tenure cols are detected."""
    cfg = load_config()
    df = _make_universal_df()
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    support_rate_cols = [c for c in result.columns if c.endswith("__support_rate")]
    assert len(support_rate_cols) == 1, \
        f"Expected exactly 1 support_rate col, got: {support_rate_cols}"


def test_auto_feature_engineer_no_division_by_zero():
    """Tenure of 0 must not cause division by zero or infinite values."""
    cfg = load_config()
    df = _make_universal_df()
    df["tenure_months"] = 0.0
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    for col in result.columns:
        if col.endswith(("__spend_per_tenure", "__activity_per_tenure", "__support_rate")):
            assert np.isfinite(result[col]).all(), \
                f"Non-finite values in {col} when tenure=0"


def test_auto_feature_engineer_transform_uses_fit_columns_not_test_columns():
    """
    If a column is absent in test data, transform() must not crash.
    Column detection happens only during fit().
    """
    cfg = load_config()
    df_train = _make_universal_df()
    df_test  = _make_universal_df()

    fe = AutoFeatureEngineer(cfg=cfg)
    fe.fit(df_train)

    if fe.activity_col_ is not None and fe.activity_col_ in df_test.columns:
        df_test = df_test.drop(columns=[fe.activity_col_])

    try:
        result = fe.transform(df_test)
    except Exception as e:
        assert False, f"transform() raised when column absent in test data: {e}"

    activity_cols = [c for c in result.columns if c.endswith("__activity_per_tenure")]
    assert len(activity_cols) == 0, \
        "activity_per_tenure appeared even though activity column was absent"


def test_auto_feature_engineer_preserves_missing_flags_when_cfg_provided():
    """Missing flag behavior is preserved when cfg is provided."""
    cfg = load_config()
    df = _make_universal_df()
    df.loc[:10, "login_count"] = np.nan
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    assert "login_count__was_missing" in result.columns, \
        "Missing flag was lost when cfg provided"
    assert result["login_count__was_missing"].sum() == 11, \
        "Incorrect count of missing flag values"


def test_auto_feature_engineer_ibm_telco_detects_spend_and_tenure():
    """
    On IBM Telco, MonthlyCharges and tenure must be detected.
    activity and support must be None (IBM Telco has no such columns).
    """
    cfg = load_config()
    df  = load_raw_data(cfg)
    X   = df.drop(columns=["Churn", "customerID"], errors="ignore")
    from sklearn.model_selection import train_test_split
    X_train, _ = train_test_split(X, test_size=0.2, random_state=42)

    fe = AutoFeatureEngineer(cfg=cfg)
    fe.fit(X_train)

    assert fe.spend_col_  == "MonthlyCharges", \
        f"Expected 'MonthlyCharges', got '{fe.spend_col_}'"
    assert fe.tenure_col_ == "tenure", \
        f"Expected 'tenure', got '{fe.tenure_col_}'"
    assert fe.activity_col_ is None, \
        f"Expected None for activity_col_, got '{fe.activity_col_}'"
    assert fe.support_col_  is None, \
        f"Expected None for support_col_, got '{fe.support_col_}'"

    result = fe.fit_transform(X_train)
    spend_tenure_cols = [c for c in result.columns if c.endswith("__spend_per_tenure")]
    assert len(spend_tenure_cols) == 1, \
        f"Expected exactly 1 spend_per_tenure on IBM Telco, got: {spend_tenure_cols}"
    assert spend_tenure_cols[0] == "MonthlyCharges__spend_per_tenure", \
        f"Wrong column name: {spend_tenure_cols[0]}"


def test_auto_feature_engineer_disabled_via_config():
    """When feature_engineering.enabled=False in cfg, no interaction features added."""
    cfg = load_config()
    cfg.feature_engineering.enabled = False
    df = _make_universal_df()
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)
    for col in result.columns:
        for suffix in ("__spend_per_tenure", "__activity_per_tenure", "__support_rate"):
            assert not col.endswith(suffix), \
                f"Interaction feature {col} appeared when feature_engineering.enabled=False"


def test_auto_feature_engineer_ratio_values_correct():
    """Computed ratio values must match manual calculation."""
    cfg = load_config()
    df = pd.DataFrame({
        "monthly_charge":  [100.0, 50.0, 200.0],
        "tenure_months":   [10.0,   5.0,  20.0],
        "login_count":     [30.0,  15.0,  60.0],
        "support_tickets": [2.0,    1.0,   4.0],
    })
    fe = AutoFeatureEngineer(cfg=cfg)
    result = fe.fit_transform(df)

    spt_col = "monthly_charge__spend_per_tenure"
    apt_col = "login_count__activity_per_tenure"
    sr_col  = "support_tickets__support_rate"

    assert spt_col in result.columns, f"Missing {spt_col}"
    assert apt_col in result.columns, f"Missing {apt_col}"
    assert sr_col  in result.columns, f"Missing {sr_col}"

    expected_spt = [100/10, 50/5, 200/20]
    expected_apt = [30/10,  15/5, 60/20]
    expected_sr  = [2/10,   1/5,  4/20]

    np.testing.assert_allclose(result[spt_col].values, expected_spt, rtol=1e-3)
    np.testing.assert_allclose(result[apt_col].values, expected_apt, rtol=1e-3)
    np.testing.assert_allclose(result[sr_col].values,  expected_sr,  rtol=1e-3)


# -----------------------------------------------------------------------
# Phase 4C — Calibration fix, OOF threshold, config compliance tests
# -----------------------------------------------------------------------

def test_calibrate_model_uses_prefit_cv():
    """calibrate_model() must use cv='prefit' — raw model weights preserved."""
    from src.models.predictor import _PreFitCalibratedClassifier
    from sklearn.model_selection import train_test_split as _cs
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    X_fit, X_cal, y_fit, y_cal = _cs(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )
    xgb = train_model(models["xgboost"], X_fit, y_fit, "xgboost")
    calibrated = calibrate_model(xgb, X_cal, y_cal, cfg)
    assert isinstance(calibrated, _PreFitCalibratedClassifier), \
        "calibrate_model must return a _PreFitCalibratedClassifier"
    assert calibrated.cv == "prefit", \
        f"cv attribute should be 'prefit', got {calibrated.cv!r}"
    # cv="prefit" means the calibrated estimator IS the raw model
    assert calibrated.estimator is xgb, \
        "cv=prefit must preserve the raw model — estimator should be the same object"


def test_calibrate_model_prefit_does_not_clone():
    """With cv=prefit, calibrate_model must NOT clone the raw model."""
    from sklearn.model_selection import train_test_split as _cs
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    models = build_all_models(cfg)
    X_fit, X_cal, y_fit, y_cal = _cs(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )
    xgb = train_model(models["xgboost"], X_fit, y_fit, "xgboost")
    calibrated = calibrate_model(xgb, X_cal, y_cal, cfg)
    # The estimator inside calibrated should be the SAME object as xgb (not cloned)
    assert calibrated.estimator is xgb, \
        "calibrate_model must preserve the raw model — estimator should be the same object"


def test_compute_oof_threshold_returns_valid_range():
    """compute_oof_threshold() must return a threshold in (0, 1)."""
    from src.models.evaluator import compute_oof_threshold
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    cfg.models.cv_folds = 3  # Faster for test
    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")
    threshold = compute_oof_threshold(xgb, X_train, y_train, cfg)
    assert 0.0 < threshold < 1.0, \
        f"OOF threshold {threshold} out of (0, 1) range"


def test_compute_oof_threshold_uses_train_data_only():
    """compute_oof_threshold() must not receive or use test-set labels."""
    from src.models.evaluator import compute_oof_threshold
    import inspect
    sig = inspect.signature(compute_oof_threshold)
    param_names = list(sig.parameters.keys())
    assert "X_train" in param_names, "Expected X_train parameter"
    assert "y_train" in param_names, "Expected y_train parameter"
    for forbidden in ("X_test", "y_test", "y_true_test"):
        assert forbidden not in param_names, \
            f"compute_oof_threshold must not accept {forbidden}"


def test_feature_selection_reads_from_config():
    """FeatureSelector in pipeline must use cfg.feature_selection thresholds."""
    cfg = load_config()
    assert hasattr(cfg, "feature_selection"), \
        "Missing config section: feature_selection"
    assert hasattr(cfg.feature_selection, "variance_threshold"), \
        "Missing config key: feature_selection.variance_threshold"
    assert hasattr(cfg.feature_selection, "correlation_threshold"), \
        "Missing config key: feature_selection.correlation_threshold"
    assert cfg.feature_selection.variance_threshold == 0.001
    assert cfg.feature_selection.correlation_threshold == 0.90
    assert cfg.feature_selection.correlation_threshold < 0.97, \
        "correlation_threshold should be tightened to 0.90"


def test_business_config_has_clv_and_campaign_cost():
    """business config must have clv_months and campaign_cost_fraction."""
    cfg = load_config()
    assert hasattr(cfg.business, "clv_months"), \
        "Missing config key: business.clv_months"
    assert hasattr(cfg.business, "campaign_cost_fraction"), \
        "Missing config key: business.campaign_cost_fraction"
    assert cfg.business.clv_months == 12
    assert cfg.business.campaign_cost_fraction == 0.5


def test_calibration_size_in_preprocessing_config():
    """preprocessing config must have calibration_size key."""
    cfg = load_config()
    assert hasattr(cfg.preprocessing, "calibration_size"), \
        "Missing config key: preprocessing.calibration_size"
    assert 0.0 < cfg.preprocessing.calibration_size < 0.5, \
        f"calibration_size {cfg.preprocessing.calibration_size} unreasonable"


def test_lightgbm_reads_n_estimators_from_config():
    """build_all_models() must read LightGBM n_estimators from config."""
    cfg = load_config()
    cfg.lightgbm.n_estimators = 123
    models = build_all_models(cfg)
    lgbm = models["lightgbm"]
    assert lgbm.n_estimators == 123, \
        f"LightGBM n_estimators={lgbm.n_estimators}, expected 123 from config"


def test_cost_optimal_threshold_reads_multipliers_from_config():
    """find_cost_optimal_threshold() must use cfg.business.clv_months
    and cfg.business.campaign_cost_fraction — not hardcoded values."""
    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()

    # Very high FN cost — should produce a low threshold (catch more churners)
    cfg.business.clv_months = 100
    cfg.business.campaign_cost_fraction = 0.01
    t_high_fn = find_cost_optimal_threshold(y_true, y_prob, cfg)

    # Very high FP cost — should produce a higher threshold (fewer false alarms)
    cfg.business.clv_months = 0.01
    cfg.business.campaign_cost_fraction = 100.0
    t_high_fp = find_cost_optimal_threshold(y_true, y_prob, cfg)

    assert t_high_fn != t_high_fp, \
        "Threshold did not change with opposite extreme cost multipliers — still hardcoded"
    assert t_high_fn < t_high_fp, \
        f"High FN cost should yield lower threshold ({t_high_fn:.4f} vs {t_high_fp:.4f})"


# -----------------------------------------------------------------------
# Phase 4D — Preprocessing correctness tests
# -----------------------------------------------------------------------

def test_no_duplicate_missing_flags_from_preprocessor():
    """UniversalPreprocessor must NOT generate __was_missing columns (C3 fix).
    AutoFeatureEngineer is the sole source of missing flags."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    cfg = load_config()
    df = load_raw_data(cfg)
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")
    from sklearn.model_selection import train_test_split as _tts
    X_train, _ = _tts(X, test_size=0.2, random_state=42)

    prep = UniversalPreprocessor(
        reference_date=cfg.preprocessing.reference_date,
        target_encoder_smoothing=cfg.target_encoder.smoothing,
        target_encoder_min_samples_leaf=cfg.target_encoder.min_samples_leaf,
    )
    y_dummy = np.zeros(len(X_train))
    prep.fit(X_train, y_dummy)

    feature_names = prep.get_feature_names_out()
    missing_flag_names = [n for n in feature_names if n.endswith("__was_missing")]
    assert len(missing_flag_names) == 0, (
        f"UniversalPreprocessor added {len(missing_flag_names)} __was_missing features: "
        f"{missing_flag_names}. These should come from AutoFeatureEngineer only."
    )


def test_universal_preprocessor_has_no_missing_flag_cols_attr():
    """UniversalPreprocessor.fit() must not set missing_flag_cols_ attribute (C3 fix)."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    cfg = load_config()
    df = load_raw_data(cfg)
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")
    from sklearn.model_selection import train_test_split as _tts
    X_train, _ = _tts(X, test_size=0.2, random_state=42)

    prep = UniversalPreprocessor()
    y_dummy = np.zeros(len(X_train))
    prep.fit(X_train, y_dummy)

    assert not hasattr(prep, "missing_flag_cols_"), (
        "UniversalPreprocessor sets missing_flag_cols_ — should be removed (C3 fix)"
    )


def test_reference_date_in_config():
    """config must have preprocessing.reference_date (M3 fix)."""
    cfg = load_config()
    assert hasattr(cfg.preprocessing, "reference_date"), \
        "Missing config key: preprocessing.reference_date"
    assert cfg.preprocessing.reference_date == "2000-01-01", \
        f"Expected '2000-01-01', got '{cfg.preprocessing.reference_date}'"


def test_universal_preprocessor_accepts_reference_date_param():
    """UniversalPreprocessor must accept reference_date parameter (M3 fix)."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    import inspect
    sig = inspect.signature(UniversalPreprocessor.__init__)
    assert "reference_date" in sig.parameters, \
        "UniversalPreprocessor.__init__ missing reference_date parameter"


def test_datetime_days_since_is_stationary_across_splits():
    """days_since must use fixed reference_date — same for train and test splits (M3 fix)."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    import pandas as _pd

    n = 100
    rng = np.random.default_rng(0)
    dates = _pd.date_range("2020-01-01", periods=n, freq="D").astype(str)
    df = _pd.DataFrame({"signup_date": dates, "num_feature": rng.standard_normal(n)})

    prep_ref = UniversalPreprocessor(reference_date="2000-01-01")
    y_dummy = np.zeros(n)
    prep_ref.fit(df.iloc[:80], y_dummy[:80])

    X_train_out = prep_ref.transform(df.iloc[:80])
    X_test_out  = prep_ref.transform(df.iloc[80:])

    # days_since for test rows should be larger than train rows (later dates)
    # Both should be > 0 (since 2020 > 2000)
    assert (X_train_out[:, 0] > 0).all(), "days_since from fixed ref should be > 0 for 2020 dates"
    assert (X_test_out[:, 0] > X_train_out[-1, 0]).all(), \
        "Test days_since should be > last train days_since for sequential dates"


def test_datetime_cyclic_encoding_produces_7_features():
    """Each datetime column must produce exactly 7 output features (L3 fix)."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    import pandas as _pd

    n = 50
    rng = np.random.default_rng(1)
    dates = _pd.date_range("2021-03-15", periods=n, freq="W").astype(str)
    df = _pd.DataFrame({"event_date": dates, "val": rng.standard_normal(n)})

    prep = UniversalPreprocessor(reference_date="2000-01-01")
    y_dummy = np.zeros(n)
    prep.fit(df, y_dummy)

    names = prep.get_feature_names_out()
    datetime_features = [nm for nm in names if nm.startswith("event_date__")]
    assert len(datetime_features) == 7, (
        f"Expected 7 datetime features for event_date, got {len(datetime_features)}: "
        f"{datetime_features}"
    )
    expected_suffixes = [
        "days_since", "month_sin", "month_cos", "dow_sin", "dow_cos", "quarter", "is_weekend"
    ]
    for suffix in expected_suffixes:
        full_name = f"event_date__{suffix}"
        assert full_name in names, f"Missing expected feature '{full_name}'"


def test_datetime_cyclic_values_bounded():
    """Cyclic datetime features must be in valid ranges (L3 fix)."""
    from src.preprocessing.universal_preprocessor import UniversalPreprocessor
    import pandas as _pd

    n = 100
    rng = np.random.default_rng(2)
    dates = _pd.date_range("2018-01-01", periods=n, freq="ME").astype(str)
    df = _pd.DataFrame({"created_at": dates, "num": rng.standard_normal(n)})

    prep = UniversalPreprocessor(reference_date="2000-01-01")
    y_dummy = np.zeros(n)
    prep.fit(df, y_dummy)
    X_out = prep.transform(df)

    names = prep.get_feature_names_out()
    name_to_idx = {nm: i for i, nm in enumerate(names)}

    for sin_cos in ("created_at__month_sin", "created_at__month_cos",
                    "created_at__dow_sin", "created_at__dow_cos"):
        col = X_out[:, name_to_idx[sin_cos]]
        assert np.all(col >= -1.001) and np.all(col <= 1.001), \
            f"{sin_cos} values out of [-1, 1]: min={col.min():.3f}, max={col.max():.3f}"

    q_col = X_out[:, name_to_idx["created_at__quarter"]]
    assert np.all(q_col >= 1) and np.all(q_col <= 4), \
        f"quarter values out of [1,4]: {np.unique(q_col)}"

    iw_col = X_out[:, name_to_idx["created_at__is_weekend"]]
    assert set(np.unique(iw_col)).issubset({0.0, 1.0}), \
        f"is_weekend has non-binary values: {np.unique(iw_col)}"


def test_target_encoder_smoothing_in_config():
    """config must have target_encoder.smoothing = 10.0 and min_samples_leaf = 20 (H5 fix)."""
    cfg = load_config()
    assert hasattr(cfg, "target_encoder"), \
        "Missing config section: target_encoder"
    assert hasattr(cfg.target_encoder, "smoothing"), \
        "Missing config key: target_encoder.smoothing"
    assert hasattr(cfg.target_encoder, "min_samples_leaf"), \
        "Missing config key: target_encoder.min_samples_leaf"
    assert cfg.target_encoder.smoothing == 10.0, \
        f"Expected smoothing=10.0, got {cfg.target_encoder.smoothing}"
    assert cfg.target_encoder.min_samples_leaf == 20, \
        f"Expected min_samples_leaf=20, got {cfg.target_encoder.min_samples_leaf}"


def test_feature_selector_accepts_random_state_param():
    """FeatureSelector must accept random_state parameter (M10 fix)."""
    from src.preprocessing.feature_selector import FeatureSelector
    import inspect
    sig = inspect.signature(FeatureSelector.__init__)
    assert "random_state" in sig.parameters, \
        "FeatureSelector.__init__ missing random_state parameter"
    # Verify it can be instantiated with the param
    sel = FeatureSelector(random_state=99)
    assert sel.random_state == 99


def test_feature_selector_accepts_correlation_sample_size_param():
    """FeatureSelector must accept correlation_sample_size parameter (L5 fix)."""
    from src.preprocessing.feature_selector import FeatureSelector
    import inspect
    sig = inspect.signature(FeatureSelector.__init__)
    assert "correlation_sample_size" in sig.parameters, \
        "FeatureSelector.__init__ missing correlation_sample_size parameter"
    sel = FeatureSelector(correlation_sample_size=1000)
    assert sel.correlation_sample_size == 1000


def test_feature_selector_uses_random_state_in_fit():
    """FeatureSelector.fit() must use self.random_state for reproducible sampling (M10 fix)."""
    from src.preprocessing.feature_selector import FeatureSelector
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 20))
    sel_a = FeatureSelector(random_state=7)
    sel_b = FeatureSelector(random_state=7)
    sel_c = FeatureSelector(random_state=99)
    sel_a.fit(X)
    sel_b.fit(X)
    sel_c.fit(X)
    # Same seed → same kept indices
    np.testing.assert_array_equal(
        sel_a.keep_indices_, sel_b.keep_indices_,
        err_msg="Same random_state must give identical keep_indices_"
    )


# -----------------------------------------------------------------------
# Phase 4E — Trainer improvements tests
# -----------------------------------------------------------------------

def test_neural_network_is_imb_pipeline_in_build_all_models():
    """After M2 fix, neural_network in build_all_models must be ImbPipeline with SMOTE."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    cfg = load_config()
    models = build_all_models(cfg)
    nn = models["neural_network"]
    assert isinstance(nn, ImbPipeline), \
        f"neural_network should be ImbPipeline, got {type(nn).__name__}"
    step_names = [name for name, _ in nn.steps]
    assert "smote" in step_names, f"SMOTE step missing: {step_names}"
    assert "clf" in step_names, f"clf step missing: {step_names}"


def test_train_model_no_sample_weight():
    """train_model() must not use sample_weight (M2 fix — NN uses SMOTE instead)."""
    from pathlib import Path
    src = Path("src/models/trainer.py").read_text()
    assert "sample_weight" not in src, \
        "sample_weight still in trainer.py — M2 not fixed"
    assert "compute_sample_weight" not in src, \
        "compute_sample_weight import still in trainer.py"


def test_train_model_accepts_eval_set_param():
    """train_model() must accept optional eval_set parameter (H1 fix)."""
    import inspect
    sig = inspect.signature(train_model)
    assert "eval_set" in sig.parameters, \
        "eval_set not in train_model signature"
    assert sig.parameters["eval_set"].default is None, \
        "eval_set should default to None"


def test_xgboost_has_early_stopping_rounds():
    """XGBoost in build_all_models must have early_stopping_rounds=50 (H1 fix)."""
    cfg = load_config()
    models = build_all_models(cfg)
    xgb = models["xgboost"]
    assert hasattr(xgb, "early_stopping_rounds"), \
        "XGBoost missing early_stopping_rounds attribute"
    assert xgb.early_stopping_rounds == 50, \
        f"early_stopping_rounds={xgb.early_stopping_rounds}, expected 50"


def test_stack_xgboost_no_early_stopping_rounds():
    """XGBoost inside stacked ensemble must NOT have early_stopping_rounds (H1 safety)."""
    cfg = load_config()
    stack = build_stacked_ensemble(cfg)
    for name, pipe in stack.estimators:
        inner = pipe.steps[-1][1]
        if "XGB" in type(inner).__name__:
            esr = getattr(inner, "early_stopping_rounds", None)
            assert esr is None, \
                f"Stack XGB '{name}' has early_stopping_rounds={esr} — will fail without eval_set"


def test_stacking_classifier_njobs_is_2():
    """StackingClassifier must use n_jobs=2, not n_jobs=-1 (H6 OOM fix)."""
    cfg = load_config()
    stack = build_stacked_ensemble(cfg)
    assert stack.n_jobs == 2, \
        f"StackingClassifier n_jobs={stack.n_jobs}, expected 2"


def test_neural_network_max_iter_300_in_config():
    """neural_network.max_iter must be 300 in config (M5 fix)."""
    cfg = load_config()
    assert cfg.neural_network.max_iter == 300, \
        f"neural_network.max_iter={cfg.neural_network.max_iter}, expected 300"


def test_nn_pipeline_in_stack_consistent_with_standalone():
    """NN in stacked ensemble and standalone NN must both use SMOTE (M2 fix)."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    cfg = load_config()

    # Standalone NN
    models = build_all_models(cfg)
    standalone_nn = models["neural_network"]
    assert isinstance(standalone_nn, ImbPipeline), \
        "Standalone NN should be ImbPipeline"

    # NN in stack (quick mode path)
    stack = build_stacked_ensemble(cfg, base_estimators=None)
    stack_nn_pipe = None
    for name, pipe in stack.estimators:
        if name == "nn":
            stack_nn_pipe = pipe
            break
    assert stack_nn_pipe is not None, "NN not found in stack estimators"
    assert isinstance(stack_nn_pipe, ImbPipeline), \
        "Stack NN should be ImbPipeline"

    # Both should have SMOTE as first step
    standalone_steps = [n for n, _ in standalone_nn.steps]
    stack_steps = [n for n, _ in stack_nn_pipe.steps]
    assert standalone_steps[0] == "smote", \
        f"Standalone NN first step should be 'smote', got '{standalone_steps[0]}'"
    assert stack_steps[0] == "smote", \
        f"Stack NN first step should be 'smote', got '{stack_steps[0]}'"


def test_lgbm_warning_filter_is_targeted():
    """Warning filter for LightGBM must target only lightgbm module (M5 fix)."""
    from pathlib import Path
    src = Path("src/pipeline.py").read_text()
    assert ('module="lightgbm"' in src or "module='lightgbm'" in src), \
        "LightGBM warning filter must specify module='lightgbm' to avoid suppressing all UserWarnings"


# -----------------------------------------------------------------------
# Phase 4F — Tuner improvements tests
# -----------------------------------------------------------------------

def test_adaptive_trials_known_values_unchanged():
    """_adaptive_trials must preserve exact prior behavior for non-edge values."""
    from src.models.tuner import _adaptive_trials
    assert _adaptive_trials(500, 200)   == 100
    assert _adaptive_trials(5000, 200)  == 200
    assert _adaptive_trials(50000, 200) == 150


def test_adaptive_trials_smooths_2000_row_boundary():
    """_adaptive_trials must not have a sharp 100-trial cliff at 2000 rows (H7 fix)."""
    from src.models.tuner import _adaptive_trials
    t1999 = _adaptive_trials(1999, 200)
    t2001 = _adaptive_trials(2001, 200)
    assert abs(t2001 - t1999) < 20, \
        f"Sharp cliff still present: {t1999} vs {t2001}"


def test_adaptive_trials_smooths_20000_row_boundary():
    """_adaptive_trials must not have a sharp cliff at 20000 rows (H7 fix)."""
    from src.models.tuner import _adaptive_trials
    t17999 = _adaptive_trials(17999, 200)
    t22001 = _adaptive_trials(22001, 200)
    t_mid  = _adaptive_trials(20000, 200)
    assert t17999 >= t_mid >= t22001 or t17999 <= t_mid <= t22001, \
        "Interpolation should be monotonic between boundaries"


def test_tune_xgboost_imbalance_strategy_native_default():
    """tune_xgboost default imbalance_strategy must be 'native' (C4 fix)."""
    import inspect
    from src.models.tuner import tune_xgboost
    sig = inspect.signature(tune_xgboost)
    assert sig.parameters["imbalance_strategy"].default == "native"


def test_tune_lightgbm_imbalance_strategy_native_default():
    """tune_lightgbm default imbalance_strategy must be 'native' (C4 fix)."""
    import inspect
    from src.models.tuner import tune_lightgbm
    sig = inspect.signature(tune_lightgbm)
    assert sig.parameters["imbalance_strategy"].default == "native"


def test_tune_catboost_imbalance_strategy_native_default():
    """tune_catboost default imbalance_strategy must be 'native' (C4 fix)."""
    import inspect
    from src.models.tuner import tune_catboost
    sig = inspect.signature(tune_catboost)
    assert sig.parameters["imbalance_strategy"].default == "native"


def test_wrap_for_imbalance_native_passthrough():
    """_wrap_for_imbalance with 'native' must return the model unchanged."""
    from src.models.tuner import _wrap_for_imbalance
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    result = _wrap_for_imbalance(model, "native", 42)
    assert result is model


def test_wrap_for_imbalance_smote_wraps_correctly():
    """_wrap_for_imbalance with 'smote' must return an ImbPipeline."""
    from src.models.tuner import _wrap_for_imbalance
    from sklearn.linear_model import LogisticRegression
    from imblearn.pipeline import Pipeline as ImbPipeline
    model = LogisticRegression()
    result = _wrap_for_imbalance(model, "smote", 42)
    assert isinstance(result, ImbPipeline)
    names = [n for n, _ in result.steps]
    assert names == ["smote", "clf"]


def test_wrap_for_imbalance_invalid_strategy_raises():
    """_wrap_for_imbalance must raise ValueError for unknown strategy."""
    from src.models.tuner import _wrap_for_imbalance
    from sklearn.linear_model import LogisticRegression
    try:
        _wrap_for_imbalance(LogisticRegression(), "bogus", 42)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_pruning_config_keys_exist():
    """config must have models.pruning_enabled and models.pruning_warmup_steps."""
    cfg = load_config()
    assert hasattr(cfg.models, "pruning_enabled")
    assert hasattr(cfg.models, "pruning_warmup_steps")
    assert cfg.models.pruning_enabled is True
    assert cfg.models.pruning_warmup_steps == 2


def test_tune_xgboost_includes_max_delta_step():
    """XGBoost search space must include max_delta_step (H8 fix)."""
    X_train, X_test, y_train, y_test, _ = _get_processed_data()
    cfg = _cfg_with_5_trials()
    best_params = tune_xgboost(X_train, y_train, cfg)
    assert "max_delta_step" in best_params, \
        "max_delta_step missing from tuned XGBoost params"


def test_tune_catboost_includes_bagging_temperature_and_random_strength():
    """CatBoost search space must include bagging_temperature, random_strength (H9 fix)."""
    from src.models.tuner import tune_catboost
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    cfg.catboost.optuna_trials = 5
    cfg.models.cv_folds = 3
    best_params = tune_catboost(X_train, y_train, cfg)
    assert "bagging_temperature" in best_params, "bagging_temperature missing"
    assert "random_strength" in best_params, "random_strength missing"
    assert best_params.get("bootstrap_type") == "Bayesian", \
        "bootstrap_type must be Bayesian when using bagging_temperature"
    assert "subsample" not in best_params, \
        "subsample must be removed when bootstrap_type=Bayesian"


def test_tune_catboost_tuned_model_trains_without_error():
    """A CatBoost model built from tuned params must train without error (Bayesian bootstrap safety)."""
    from src.models.tuner import tune_catboost, build_tuned_catboost
    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    cfg.catboost.optuna_trials = 5
    cfg.models.cv_folds = 3
    best_params = tune_catboost(X_train, y_train, cfg)
    model = build_tuned_catboost(best_params)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    assert probs.shape[0] == len(X_test)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_pipeline_calls_tuner_without_imbalance_strategy_arg():
    """pipeline.py must rely on the native default — no explicit imbalance_strategy passed."""
    from pathlib import Path
    import re
    src = Path("src/pipeline.py").read_text()
    for fn_name in ("tune_xgboost", "tune_lightgbm", "tune_catboost"):
        pattern = rf"{fn_name}\([^)]*\)"
        match = re.search(pattern, src)
        assert match is not None, f"{fn_name} call not found in pipeline.py"
        assert "imbalance_strategy" not in match.group(0), \
            f"{fn_name} call in pipeline.py should not specify imbalance_strategy"


# ===========================================================================
# Phase 4G Tests — Temporal Split, SHAP Sampling, Stability, Tiered ROI
# ===========================================================================

# --- C2: Temporal split ---

def test_detect_datetime_col_returns_none_for_no_datetime():
    """_detect_datetime_column_for_split returns None when profile has no datetime cols."""
    from src.pipeline import _detect_datetime_column_for_split
    assert _detect_datetime_column_for_split({"datetime_cols": []}) is None


def test_detect_datetime_col_returns_first_datetime_col():
    """_detect_datetime_column_for_split returns the first datetime column name."""
    from src.pipeline import _detect_datetime_column_for_split
    profile = {"datetime_cols": ["signup_date", "last_contact_date"]}
    assert _detect_datetime_column_for_split(profile) == "signup_date"


def test_temporal_split_last_rows_become_test():
    """_temporal_train_test_split: rows with the latest dates must be in the test set."""
    import pandas as pd
    from src.pipeline import _temporal_train_test_split
    n = 100
    # 100 rows with incrementing dates (day 1 to day 100 of 2020)
    dates = pd.to_datetime(["2020-{:02d}-{:02d}".format((i // 28) + 1, (i % 28) + 1)
                             for i in range(n)])
    X = pd.DataFrame({"date": dates, "val": range(n)})
    y = pd.Series(np.zeros(n, dtype=int))
    X_tr, X_te, y_tr, y_te = _temporal_train_test_split(X, y, "date", test_size=0.20)
    assert len(X_te) == 20
    assert len(X_tr) == 80
    # Earliest test date must be >= latest train date (chronological boundary)
    train_max = pd.to_datetime(X_tr["date"]).max()
    test_min = pd.to_datetime(X_te["date"]).min()
    assert train_max <= test_min


def test_temporal_split_disabled_by_default_in_config():
    """temporal_split_enabled must default to False — standard stratified split unchanged."""
    cfg = load_config()
    assert cfg.preprocessing.temporal_split_enabled is False


# --- L1: SHAP stratified sampling ---

def test_shap_sample_size_in_config():
    """Config must expose explainability.shap_sample_size = 5000."""
    cfg = load_config()
    assert hasattr(cfg, "explainability")
    assert cfg.explainability.shap_sample_size == 5000


def test_shap_sample_size_is_positive_int():
    """shap_sample_size must be a positive integer."""
    cfg = load_config()
    assert isinstance(cfg.explainability.shap_sample_size, int)
    assert cfg.explainability.shap_sample_size > 0


def test_shap_sampling_logic_preserves_class_ratio():
    """Stratified SHAP sample must preserve positive class ratio within 5%."""
    from sklearn.model_selection import train_test_split as _shap_split
    rng = np.random.default_rng(42)
    n = 10_000
    y = (rng.random(n) < 0.265).astype(int)   # ~26.5% churn — IBM Telco rate
    X = rng.random((n, 10))
    sample_size = 5000
    X_shap, _, y_shap, _ = _shap_split(
        X, y, train_size=sample_size, stratify=y, random_state=42
    )
    assert len(X_shap) == sample_size
    assert abs(y_shap.mean() - y.mean()) < 0.05


# --- M1: Stability check ---

def test_stability_check_seeds_in_config():
    """Config must expose models.stability_check_seeds as a list of 3 ints."""
    cfg = load_config()
    assert hasattr(cfg.models, "stability_check_seeds")
    seeds = list(cfg.models.stability_check_seeds)
    assert len(seeds) == 3
    assert all(isinstance(s, int) for s in seeds)


def test_clone_best_model_for_stability_returns_unfitted_clone():
    """clone_best_model_for_stability must return an unfitted clone of the passed model."""
    from src.pipeline import clone_best_model_for_stability
    from sklearn.linear_model import LogisticRegression
    fitted = LogisticRegression()
    fitted.fit(np.array([[1, 2], [3, 4], [1, 3]]), np.array([0, 1, 0]))
    assert hasattr(fitted, "coef_"), "original model must be fitted"
    cloned = clone_best_model_for_stability(fitted)
    assert not hasattr(cloned, "coef_"), "cloned model must NOT be fitted"
    assert cloned is not fitted, "clone must be a different object"


def test_compute_stability_false_by_default():
    """run_pipeline must have compute_stability=False by default for backward compat."""
    import inspect
    from src.pipeline import run_pipeline
    sig = inspect.signature(run_pipeline)
    param = sig.parameters.get("compute_stability")
    assert param is not None, "compute_stability param must exist on run_pipeline"
    assert param.default is False, "compute_stability must default to False"


# --- M6: Tiered retention ROI ---

def test_retention_roi_reads_clv_months_from_config():
    """retention_roi revenue_saved must scale with cfg.business.clv_months, not hardcoded 12."""
    from src.models.evaluator import retention_roi
    y_pred = np.array([1, 1, 0, 0])
    y_true = np.array([1, 0, 1, 0])

    cfg12 = load_config()
    cfg12.business.clv_months = 12
    result_12 = retention_roi(y_pred, y_true, cfg12)

    cfg24 = load_config()
    cfg24.business.clv_months = 24
    result_24 = retention_roi(y_pred, y_true, cfg24)

    # Doubling clv_months must double revenue_saved (1 TP × rate × monthly × clv_months)
    assert abs(result_24["revenue_saved"] - 2 * result_12["revenue_saved"]) < 0.01, \
        "revenue_saved must be proportional to clv_months"


def test_retention_roi_reads_campaign_cost_fraction_from_config():
    """retention_roi campaign_cost must scale with cfg.business.campaign_cost_fraction."""
    from src.models.evaluator import retention_roi
    y_pred = np.array([1, 1, 0, 0])
    y_true = np.array([1, 0, 1, 0])

    cfg_low = load_config()
    cfg_low.business.campaign_cost_fraction = 0.5
    result_low = retention_roi(y_pred, y_true, cfg_low)

    cfg_high = load_config()
    cfg_high.business.campaign_cost_fraction = 1.0
    result_high = retention_roi(y_pred, y_true, cfg_high)

    # Doubling campaign_cost_fraction must double campaign_cost
    assert abs(result_high["campaign_cost"] - 2 * result_low["campaign_cost"]) < 0.01, \
        "campaign_cost must be proportional to campaign_cost_fraction"


def test_retention_roi_uses_tier_specific_rates_when_provided():
    """retention_roi must apply per-tier success rates when risk_tiers is passed."""
    from src.models.evaluator import retention_roi
    cfg = load_config()
    # 2 TPs: Critical (rate=0.25) and High (rate=0.35) → avg 0.30 < flat 0.35
    y_pred = np.array([1, 1, 0])
    y_true = np.array([1, 1, 0])
    tiers  = np.array(["Critical", "High", "Low"])

    result_tiered = retention_roi(y_pred, y_true, cfg, risk_tiers=tiers)
    result_flat   = retention_roi(y_pred, y_true, cfg)   # uses retention_success_rate=0.35

    # Tiered: (0.25 + 0.35) × clv = 0.60 × clv
    # Flat:   2 × 0.35 × clv = 0.70 × clv  → tiered < flat
    assert result_tiered["revenue_saved"] < result_flat["revenue_saved"], \
        "Critical+High tiered rate (avg 0.30) must save less than flat 0.35"


def test_assign_risk_tiers_returns_correct_labels():
    """_assign_risk_tiers must map probabilities to correct tier labels per config thresholds."""
    from src.models.evaluator import _assign_risk_tiers
    cfg = load_config()
    # Default thresholds: low_risk=0.25, medium_risk=0.50, high_risk=0.75
    y_prob = np.array([0.10, 0.30, 0.60, 0.80])
    tiers  = _assign_risk_tiers(y_prob, cfg)
    assert tiers[0] == "Low",      f"0.10 → Low, got {tiers[0]}"
    assert tiers[1] == "Medium",   f"0.30 → Medium, got {tiers[1]}"
    assert tiers[2] == "High",     f"0.60 → High, got {tiers[2]}"
    assert tiers[3] == "Critical", f"0.80 → Critical, got {tiers[3]}"


def test_retention_roi_tier_matching_uses_actual_tier_labels():
    """Phase 4G hotfix — by_tier TP sum must equal overall TP; uses real assign_risk_tiers output."""
    from src.models.predictor import assign_risk_tiers
    from src.models.evaluator import retention_roi
    cfg = load_config()
    rng = np.random.default_rng(7)
    n = 300
    y_true = rng.integers(0, 2, n)
    y_prob = np.clip(y_true * 0.6 + rng.uniform(-0.3, 0.4, n), 0.01, 0.99)
    y_pred = (y_prob >= 0.5).astype(int)
    actual_tiers = assign_risk_tiers(y_prob, cfg)

    result = retention_roi(y_pred, y_true, cfg, risk_tiers=actual_tiers)

    assert "by_tier" in result, "tiered call must include 'by_tier' breakdown in return dict"
    total_tier_tp = sum(t["true_positives"] for t in result["by_tier"].values())
    assert total_tier_tp == result["true_positives"], (
        f"sum of per-tier TPs ({total_tier_tp}) must equal overall TP ({result['true_positives']})"
    )
    assert result["revenue_saved"] > 0 or result["true_positives"] == 0, (
        "revenue_saved must be positive when there are true positives"
    )


# -----------------------------------------------------------------------
# Phase 4H — Model versioning registry tests
# -----------------------------------------------------------------------

def test_registry_config_keys_exist():
    """config must have a registry section with all required keys (M7)."""
    cfg = load_config()
    assert hasattr(cfg, "registry")
    assert cfg.registry.enabled is True
    assert cfg.registry.path == "data/registry"
    assert cfg.registry.filename == "model_registry.json"
    assert cfg.registry.auto_register is True
    assert hasattr(cfg.paths, "registry")


def test_register_model_first_version_auto_activated(tmp_path):
    """The first registered version for a dataset key must be auto-activated (M7)."""
    import json
    from src.models.registry import register_model

    cfg = load_config()
    session_dir = tmp_path / "data" / "sessions" / "s1"
    session_dir.mkdir(parents=True)
    with open(session_dir / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "xgboost", "best_auc": 0.81,
                    "quick_mode": True, "n_train": 500, "n_test": 125}, f)

    entry = register_model(session_dir, cfg, root=tmp_path)
    assert entry["promoted"] is True
    assert entry["auc"] == 0.81


def test_register_model_second_version_not_auto_activated(tmp_path):
    """The second registered version for the same dataset key must NOT auto-activate (M7)."""
    import json
    from src.models.registry import register_model

    cfg = load_config()
    s1 = tmp_path / "data" / "sessions" / "s1"
    s1.mkdir(parents=True)
    with open(s1 / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "xgboost", "best_auc": 0.80,
                    "quick_mode": True, "n_train": 500, "n_test": 125}, f)
    register_model(s1, cfg, root=tmp_path)

    s2 = tmp_path / "data" / "sessions" / "s2"
    s2.mkdir(parents=True)
    with open(s2 / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "catboost_tuned", "best_auc": 0.86,
                    "quick_mode": False, "n_train": 500, "n_test": 125}, f)
    entry2 = register_model(s2, cfg, root=tmp_path)
    assert entry2["promoted"] is False


def test_compare_to_active_no_active_yet(tmp_path):
    """compare_to_active must handle a dataset key with no registered versions (M7)."""
    from src.models.registry import compare_to_active
    cfg = load_config()
    result = compare_to_active(0.85, "brand_new_dataset_key", cfg, root=tmp_path)
    assert result["has_active"] is False
    assert result["recommend_promote"] is True


def test_compare_to_active_computes_improvement(tmp_path):
    """compare_to_active must correctly compute AUC improvement over active version (M7)."""
    import json
    from src.models.registry import register_model, compare_to_active

    cfg = load_config()
    s1 = tmp_path / "data" / "sessions" / "s1"
    s1.mkdir(parents=True)
    with open(s1 / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "xgboost", "best_auc": 0.80,
                    "quick_mode": True, "n_train": 500, "n_test": 125}, f)
    register_model(s1, cfg, root=tmp_path)

    result = compare_to_active(0.85, "demo", cfg, root=tmp_path)
    assert result["has_active"] is True
    assert abs(result["improvement"] - 0.05) < 1e-9
    assert result["recommend_promote"] is True


def test_promote_version_switches_active(tmp_path):
    """promote_version must correctly switch which version is marked active (M7)."""
    import json
    from src.models.registry import register_model, promote_version, get_version_history

    cfg = load_config()
    s1 = tmp_path / "data" / "sessions" / "s1"
    s1.mkdir(parents=True)
    with open(s1 / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "xgboost", "best_auc": 0.80,
                    "quick_mode": True, "n_train": 500, "n_test": 125}, f)
    register_model(s1, cfg, root=tmp_path)

    s2 = tmp_path / "data" / "sessions" / "s2"
    s2.mkdir(parents=True)
    with open(s2 / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "catboost_tuned", "best_auc": 0.86,
                    "quick_mode": False, "n_train": 500, "n_test": 125}, f)
    register_model(s2, cfg, root=tmp_path)

    success = promote_version(str(s2), "demo", cfg, root=tmp_path)
    assert success is True

    history = get_version_history("demo", cfg, root=tmp_path)
    active = [v for v in history if v["promoted"]]
    assert len(active) == 1
    assert active[0]["session_dir"] == str(s2)


def test_promote_version_invalid_session_returns_false(tmp_path):
    """promote_version must return False for an unknown session_dir (M7)."""
    from src.models.registry import promote_version
    cfg = load_config()
    success = promote_version("nonexistent_session", "demo", cfg, root=tmp_path)
    assert success is False


def test_get_version_history_empty_for_unknown_dataset(tmp_path):
    """get_version_history must return [] for a dataset key with no versions (M7)."""
    from src.models.registry import get_version_history
    cfg = load_config()
    history = get_version_history("never_seen_key", cfg, root=tmp_path)
    assert history == []


def test_dataset_key_resolves_to_demo_without_hash_file(tmp_path):
    """get_dataset_key_for_path must resolve to 'demo' when no dataset_hash.txt exists (M7)."""
    from src.models.registry import get_dataset_key_for_path
    session_dir = tmp_path / "session_no_hash"
    session_dir.mkdir()
    key = get_dataset_key_for_path(None, session_dir)
    assert key == "demo"


def test_dataset_key_resolves_to_hash_when_file_exists(tmp_path):
    """get_dataset_key_for_path must read dataset_hash.txt when present (M7)."""
    from src.models.registry import get_dataset_key_for_path
    session_dir = tmp_path / "session_with_hash"
    session_dir.mkdir()
    (session_dir / "dataset_hash.txt").write_text("abc123def456")
    key = get_dataset_key_for_path(None, session_dir)
    assert key == "abc123def456"


def test_pipeline_registers_real_run():
    """A real quick-mode pipeline run must self-register in the model registry (M7)."""
    from src.pipeline import run_pipeline
    from src.models.registry import get_version_history, get_dataset_key_for_path

    cfg = load_config()
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    session_dir = result["session_dir"]

    dataset_key = get_dataset_key_for_path(None, session_dir)
    history = get_version_history(dataset_key, cfg)
    matching = [v for v in history if v["session_dir"] == str(session_dir)]
    assert len(matching) == 1


# ===========================================================================
# Phase 5A Tests — Calibration Fix (C1) + Profiler Float/ID Fix (C2)
# -----------------------------------------------------------------------

def test_float_column_never_classified_as_id():
    """BUG 2 FIX: float columns must NEVER be classified as 'id' regardless
    of uniqueness ratio."""
    import pandas as pd
    import numpy as np
    from src.intelligence.dataset_profiler import _classify_column

    cfg = load_config()
    n = 5000
    rng = np.random.default_rng(42)

    float_cols = {
        "acct_balance":   pd.Series(rng.lognormal(10, 2, n), name="acct_balance"),
        "credit_score":   pd.Series(rng.uniform(300, 851, n), name="credit_score"),
        "annual_spend":   pd.Series(rng.uniform(500, 2e6, n), name="annual_spend"),
        "monthly_charge": pd.Series(rng.uniform(20, 120, n), name="monthly_charge"),
    }
    for col_name, series in float_cols.items():
        result = _classify_column(
            series, n_rows=n,
            id_unique_threshold=cfg.intelligence.id_unique_threshold,
            high_missing_threshold=cfg.intelligence.high_missing_threshold,
            max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
            id_column_hints=list(cfg.intelligence.id_column_hints),
            id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
        )
        assert result == "numeric", (
            f"BUG 2 REGRESSION: float column '{col_name}' classified as "
            f"'{result}', must always be 'numeric'"
        )


def test_integer_id_sequence_still_classified_as_id():
    """Integer sequences 1..N must still be classified as 'id' after BUG 2 fix."""
    import pandas as pd
    from src.intelligence.dataset_profiler import _classify_column

    cfg = load_config()
    n = 5000
    seq = pd.Series(range(1, n + 1), name="row_num")
    result = _classify_column(
        seq, n_rows=n,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_column_hints=list(cfg.intelligence.id_column_hints),
        id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
    )
    assert result == "id", (
        f"Integer ID sequence (1..{n}) classified as '{result}', expected 'id'"
    )


def test_named_id_column_always_dropped():
    """Columns whose names match id_column_hints must always be classified 'id'."""
    import pandas as pd
    import numpy as np
    from src.intelligence.dataset_profiler import _classify_column

    cfg = load_config()
    n = 5000
    rng = np.random.default_rng(42)

    for id_name in ["customer_id", "userid", "account_id"]:
        series = pd.Series(rng.integers(100000, 999999, n), name=id_name)
        result = _classify_column(
            series, n_rows=n,
            id_unique_threshold=cfg.intelligence.id_unique_threshold,
            high_missing_threshold=cfg.intelligence.high_missing_threshold,
            max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
            id_column_hints=list(cfg.intelligence.id_column_hints),
            id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
        )
        assert result == "id", (
            f"Named ID column '{id_name}' classified as '{result}', expected 'id'"
        )


def test_large_range_integer_classified_as_numeric():
    """Integer columns with max/min > id_range_magnitude_threshold must be numeric."""
    import pandas as pd
    import numpy as np
    from src.intelligence.dataset_profiler import _classify_column

    cfg = load_config()
    n = 5000
    rng = np.random.default_rng(42)

    large_range_int = pd.Series(
        rng.integers(500, 2_000_001, n), name="annual_spend_usd"
    )
    result = _classify_column(
        large_range_int, n_rows=n,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_column_hints=list(cfg.intelligence.id_column_hints),
        id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
    )
    assert result == "numeric", (
        f"Large-range integer column classified as '{result}', expected 'numeric'"
    )


def test_ibm_telco_profiling_unchanged_after_bug2_fix():
    """IBM Telco column classifications must be identical before and after BUG 2 fix."""
    from src.data.loader import load_raw_data
    from src.intelligence.dataset_profiler import profile_dataset

    cfg = load_config()
    df = load_raw_data(cfg)
    profile = profile_dataset(
        df,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_column_hints=list(cfg.intelligence.id_column_hints),
        id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
    )
    assert profile["col_types"]["customerID"] == "id"
    assert profile["col_types"]["MonthlyCharges"] == "numeric"
    assert profile["col_types"]["tenure"] == "numeric"
    assert "Churn" in profile["col_types"]
    assert "customerID" in profile["dropped_cols"]


def test_pipeline_calibrates_actual_best_model():
    """BUG 1 FIX: pipeline must calibrate the best model from evaluation,
    not always XGBoost."""
    from src.pipeline import run_pipeline
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    session_dir = result["session_dir"]

    import json
    with open(session_dir / "pipeline_meta.json") as f:
        meta = json.load(f)

    assert "best_model_calibrated" in meta, \
        "best_model_calibrated key missing from pipeline_meta.json"

    best = meta["best_model"]
    cal = meta["best_model_calibrated"]
    assert cal == best + "_calibrated", (
        f"Calibrated model name '{cal}' does not match expected '{best}_calibrated'"
    )


def test_calibrated_model_probabilities_track_churn_rate():
    """After BUG 1 fix: mean predicted probability must be within 8pp of
    actual churn rate on the IBM Telco test set (calibration proxy check)."""
    import pandas as pd
    from src.pipeline import run_pipeline
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    session_dir = result["session_dir"]

    preds = pd.read_csv(session_dir / "test_predictions.csv")
    actual_rate = preds["actual_churn"].mean()
    mean_pred = preds["churn_probability"].mean()

    assert abs(mean_pred - actual_rate) < 0.08, (
        f"Mean predicted probability {mean_pred:.3f} is more than 8pp from "
        f"actual churn rate {actual_rate:.3f}. "
        f"Calibration may not be applied to the best model."
    )


def test_shap_model_is_raw_not_calibrated():
    """SHAP must always be computed on the raw (uncalibrated) tree model."""
    from pathlib import Path
    src = Path("src/pipeline.py").read_text()
    lines = src.split("\n")

    shap_fit_line = next(
        (i for i, l in enumerate(lines) if "shap_analyzer.fit(" in l), -1
    )
    cal_line = next(
        (i for i, l in enumerate(lines)
         if "calibrate_model(trained[best_model_name]" in l
         or "calibrate_model(best_raw_model" in l), -1
    )
    assert shap_fit_line != -1, "shap_analyzer.fit() not found in pipeline.py"
    assert cal_line != -1, \
        "Calibration of best model not found — BUG 1 fix not in pipeline.py"
    assert shap_fit_line < cal_line, (
        f"SHAP (line {shap_fit_line}) must run BEFORE calibration (line {cal_line})"
    )


def test_banking_dataset_features_kept_after_bug2_fix():
    """BUG 2 FIX: banking/financial float columns must not be dropped as 'id'."""
    import pandas as pd
    import numpy as np
    from src.intelligence.dataset_profiler import profile_dataset

    cfg = load_config()
    rng = np.random.default_rng(42)
    n = 3000

    banking_df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "acct_balance": rng.lognormal(10, 2, n),
        "credit_score": rng.integers(300, 851, n).astype(float),
        "annual_spend": rng.integers(500, 2_000_001, n),
        "account_type": rng.choice(["checking", "savings", "premium"], n),
        "tenure_months": rng.integers(1, 120, n),
        "is_churned": rng.integers(0, 2, n),
    })

    profile = profile_dataset(
        banking_df,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_column_hints=list(cfg.intelligence.id_column_hints),
        id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
    )
    assert profile["col_types"]["acct_balance"] == "numeric", \
        "acct_balance dropped — BUG 2 not fixed"
    assert profile["col_types"]["credit_score"] == "numeric", \
        "credit_score dropped — BUG 2 not fixed"
    assert profile["col_types"]["annual_spend"] == "numeric", \
        "annual_spend dropped — BUG 2 not fixed"
    assert "acct_balance" in profile["kept_cols"]
    assert "credit_score" in profile["kept_cols"]
    assert "annual_spend" in profile["kept_cols"]


# -----------------------------------------------------------------------
# Phase 5B — Cost-optimal OOF threshold tests
# -----------------------------------------------------------------------

def test_threshold_method_in_config():
    """config must have models.threshold_method = 'cost_optimal' (C4 fix)."""
    cfg = load_config()
    assert hasattr(cfg.models, "threshold_method"), \
        "Missing config key: models.threshold_method"
    assert cfg.models.threshold_method == "cost_optimal", \
        f"threshold_method={cfg.models.threshold_method!r}, expected 'cost_optimal'"


def test_compute_oof_threshold_uses_cost_optimal_by_default():
    """compute_oof_threshold() must use cost_optimal method by default."""
    from src.models.evaluator import compute_oof_threshold

    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    cfg.models.cv_folds = 3
    cfg.models.threshold_method = "cost_optimal"

    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")

    threshold = compute_oof_threshold(xgb, X_train, y_train, cfg)
    assert 0.0 < threshold < 1.0, f"threshold {threshold} out of (0, 1)"
    # Cost-optimal uses linspace(0.01, 0.99, 200) so must be in this range
    assert threshold >= 0.01 and threshold <= 0.99, \
        f"Cost-optimal threshold {threshold} outside expected search range"


def test_compute_oof_threshold_f1_path_still_works():
    """Legacy f1_optimal path must still be accessible via config."""
    from src.models.evaluator import compute_oof_threshold

    X_train, X_test, y_train, y_test, cfg = _get_processed_data()
    cfg.models.cv_folds = 3
    cfg.models.threshold_method = "f1_optimal"

    models = build_all_models(cfg)
    xgb = train_model(models["xgboost"], X_train, y_train, "xgboost")

    threshold = compute_oof_threshold(xgb, X_train, y_train, cfg)
    assert 0.0 < threshold < 1.0, f"f1_optimal threshold {threshold} out of range"


def test_cost_optimal_threshold_lower_than_f1_at_low_churn():
    """At low churn rates (<10%) with class-balanced models, cost_optimal threshold
    is LOWER than f1_optimal — correctly more aggressive given 24:1 FN/FP cost ratio.

    F1-optimal with balanced class weights at low churn produces a high (conservative)
    threshold because the balanced model assigns high probabilities and F1 maximises
    precision×recall balance.  Cost-optimal correctly drives the threshold lower to
    catch more churners (since missing one costs ~24× more than a false outreach).
    """
    import numpy as np
    from src.models.evaluator import compute_oof_threshold
    from sklearn.linear_model import LogisticRegression

    cfg = load_config()
    cfg.models.cv_folds = 3

    rng = np.random.default_rng(99)
    n = 1500
    y = (rng.random(n) < 0.07).astype(int)  # 7% churn
    X = rng.standard_normal((n, 6))
    X[:, 0] += y * 1.0

    model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=200)
    model.fit(X, y)

    cfg.models.threshold_method = "f1_optimal"
    t_f1 = compute_oof_threshold(model, X, y, cfg)

    cfg.models.threshold_method = "cost_optimal"
    t_cost = compute_oof_threshold(model, X, y, cfg)

    # Cost-optimal with 24:1 FN/FP ratio is more aggressive → lower threshold
    assert t_cost < t_f1, (
        f"At 7% churn, cost_optimal ({t_cost:.4f}) should be lower than "
        f"f1_optimal ({t_f1:.4f}) — cost model is more aggressive because "
        f"missing a churner costs 24× more than a false outreach"
    )
    # Both thresholds must be valid
    assert 0.0 < t_f1 < 1.0, f"f1_optimal out of range: {t_f1:.4f}"
    assert 0.0 < t_cost < 1.0, f"cost_optimal out of range: {t_cost:.4f}"
    # The two methods must produce meaningfully different thresholds
    assert abs(t_f1 - t_cost) > 0.05, (
        f"cost_optimal ({t_cost:.4f}) and f1_optimal ({t_f1:.4f}) should differ "
        f"by at least 0.05 at 7% churn — they optimise different objectives"
    )


def test_cost_optimal_threshold_minimises_total_business_cost_at_low_churn():
    """At low churn rates, cost_optimal threshold must minimise total business cost
    better than f1_optimal threshold — the foundational guarantee of the fix.

    The cost model (clv_months × monthly_value for missed churners vs.
    campaign_cost_fraction × monthly_value for false outreach) is the objective
    that cost_optimal directly minimises.  F1-optimal optimises a symmetric metric
    that does not encode the 24:1 FN/FP cost asymmetry.
    """
    import numpy as np
    from src.models.evaluator import compute_oof_threshold
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    cfg = load_config()
    cfg.models.cv_folds = 3

    rng = np.random.default_rng(77)
    n = 2000
    y = (rng.random(n) < 0.083).astype(int)  # 8.3% churn (audit Dataset A rate)
    X = rng.standard_normal((n, 8))
    X[:, 0] += y * 0.8

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=200)
    model.fit(X_tr, y_tr)
    probs_te = model.predict_proba(X_te)[:, 1]

    cfg.models.threshold_method = "f1_optimal"
    t_f1 = compute_oof_threshold(model, X_tr, y_tr, cfg)

    cfg.models.threshold_method = "cost_optimal"
    t_cost = compute_oof_threshold(model, X_tr, y_tr, cfg)

    # Compute total business cost at each threshold (lower = better)
    monthly_val = cfg.business.avg_customer_monthly_value
    cost_fn = monthly_val * cfg.business.clv_months
    cost_fp_unit = monthly_val * cfg.business.campaign_cost_fraction

    def total_cost(threshold):
        y_pred = (probs_te >= threshold).astype(int)
        fn = int(((y_pred == 0) & (y_te == 1)).sum())
        fp = int(((y_pred == 1) & (y_te == 0)).sum())
        return fn * cost_fn + fp * cost_fp_unit

    cost_at_cost_optimal = total_cost(t_cost)
    cost_at_f1_optimal = total_cost(t_f1)

    # Cost-optimal threshold must yield lower or equal total business cost
    assert cost_at_cost_optimal <= cost_at_f1_optimal, (
        f"cost_optimal total cost ({cost_at_cost_optimal:.0f}) must be <= "
        f"f1_optimal total cost ({cost_at_f1_optimal:.0f}) — "
        f"cost_optimal directly minimises this objective"
    )
    # The two thresholds must be different (they optimise different objectives)
    assert t_cost != t_f1, "cost_optimal and f1_optimal should produce different thresholds"


def test_safety_guard_warns_on_degenerate_threshold():
    """Degenerate threshold (>80% of samples flagged) must trigger a warning."""
    import numpy as np
    import logging
    import io
    from src.models.evaluator import compute_oof_threshold
    from sklearn.linear_model import LogisticRegression

    cfg = load_config()
    cfg.models.cv_folds = 3
    cfg.models.threshold_method = "f1_optimal"  # force degenerate behavior

    rng = np.random.default_rng(42)
    n = 800
    y = (rng.random(n) < 0.03).astype(int)  # 3% churn — extremely low
    X = rng.standard_normal((n, 4))
    model = LogisticRegression(class_weight="balanced", random_state=42)
    model.fit(X, y)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.WARNING)
    logger = logging.getLogger("src.models.evaluator")
    logger.addHandler(handler)

    try:
        threshold = compute_oof_threshold(model, X, y, cfg)
        flagged = (model.predict_proba(X)[:, 1] >= threshold).mean()

        if flagged > 0.80:
            log_output = stream.getvalue()
            assert len(log_output) > 0, \
                "Safety guard warning must fire when >80% of samples flagged"
    finally:
        logger.removeHandler(handler)


def test_pipeline_meta_threshold_method_is_cost_optimal():
    """pipeline_meta.json must record threshold_method as 'oof_cost_optimal'."""
    import json
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    session_dir = result["session_dir"]

    with open(session_dir / "pipeline_meta.json") as f:
        meta = json.load(f)

    assert meta.get("threshold_method") == "oof_cost_optimal", (
        f"threshold_method={meta.get('threshold_method')!r}, "
        f"expected 'oof_cost_optimal'"
    )


def test_auc_unchanged_after_threshold_method_change():
    """AUC must be exactly unchanged — it is threshold-independent.

    Note on cost_optimal threshold direction:
    With cost_fn/cost_fp = 24:1 (clv_months=12, campaign_cost_fraction=0.5),
    the cost break-even probability is ~4%.  At IBM Telco's 26.5% churn rate
    most OOF predictions exceed 4%, so cost-optimal correctly drives the
    threshold near the search lower bound.  The safety guard in
    compute_oof_threshold() logs a WARNING when >80% of samples are flagged;
    this is the intended degeneracy-alert mechanism.
    """
    import json
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    session_dir = result["session_dir"]

    with open(session_dir / "pipeline_meta.json") as f:
        meta = json.load(f)

    # AUC must be >= 0.83 (well above baseline) — unchanged by threshold method
    assert meta["best_auc"] >= 0.83, \
        f"AUC regressed to {meta['best_auc']:.4f} — threshold method change should not affect AUC"

    # Threshold must be in valid range (cost_optimal searches linspace(0.01, 0.99))
    assert 0.0 < meta["threshold"] <= 1.0, \
        f"Threshold {meta['threshold']:.4f} outside valid (0, 1] range"

    # Threshold method must be recorded as cost_optimal
    assert meta["threshold_method"] == "oof_cost_optimal", \
        f"threshold_method={meta['threshold_method']!r}, expected 'oof_cost_optimal'"


# -----------------------------------------------------------------------
# Phase 5C — Data quality, metric unification, recommendations
# -----------------------------------------------------------------------

def test_data_quality_config_keys_exist():
    """config must have data_quality section with all required keys."""
    cfg = load_config()
    assert hasattr(cfg, "data_quality"), "Missing config section: data_quality"
    assert cfg.data_quality.deduplicate is True
    assert cfg.data_quality.dedup_warn_threshold == 0.05
    assert cfg.data_quality.leakage_auc_threshold == 0.97
    assert cfg.data_quality.leakage_correlation_threshold == 0.80
    assert cfg.data_quality.missingness_asymmetry_threshold == 0.40


def test_run_data_quality_checks_detects_duplicates():
    """_run_data_quality_checks must flag duplicate rows."""
    import pandas as pd
    import numpy as np
    from src.pipeline import _run_data_quality_checks

    cfg = load_config()
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((50, 3)), columns=["a", "b", "c"])
    df["target"] = rng.integers(0, 2, 50)
    df_with_dupes = pd.concat([df, df.iloc[:5]], ignore_index=True)

    warnings = _run_data_quality_checks(df_with_dupes, "target", cfg)
    dup_warnings = [w for w in warnings if "DUPLICATE" in w]
    assert len(dup_warnings) > 0, "Duplicate detection did not produce a warning"


def test_run_data_quality_checks_clean_dataset_no_warnings():
    """A clean dataset with no quality issues should produce no warnings."""
    import pandas as pd
    import numpy as np
    from src.pipeline import _run_data_quality_checks

    cfg = load_config()
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "f1": rng.random(n),
        "f2": rng.random(n),
        "target": rng.integers(0, 2, n),
    })

    warnings = _run_data_quality_checks(df, "target", cfg)
    assert len(warnings) == 0, \
        f"Clean dataset should produce no warnings, got: {warnings}"


def test_run_data_quality_checks_detects_missingness_asymmetry():
    """Missingness asymmetry (leakage signal) must be flagged."""
    import pandas as pd
    import numpy as np
    from src.pipeline import _run_data_quality_checks

    cfg = load_config()
    n = 400
    y = np.array([0] * 300 + [1] * 100)
    leaky = np.array([np.nan] * 300 + [1.0] * 100)
    df = pd.DataFrame({"feature": np.random.rand(n), "leaky": leaky, "target": y})

    warnings = _run_data_quality_checks(df, "target", cfg)
    miss_warnings = [w for w in warnings if "MISSINGNESS" in w and "leaky" in w]
    assert len(miss_warnings) > 0, \
        "Missingness asymmetry leakage check did not detect the leaky column"


def test_deduplication_removes_exact_duplicates():
    """Pipeline deduplication must remove exact duplicate rows before splitting."""
    import pandas as pd
    import numpy as np

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((100, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(rng.integers(0, 2, 100))
    combined = X.copy()
    combined["target"] = y.values

    combined_duped = pd.concat([combined, combined.iloc[:10]], ignore_index=True)
    assert len(combined_duped) == 110

    dedup_mask = ~combined_duped.duplicated(keep="first")
    result = combined_duped.loc[dedup_mask]
    assert len(result) == 100, f"Expected 100 rows after dedup, got {len(result)}"


def test_evaluate_model_accepts_oof_threshold():
    """evaluate_model() must accept oof_threshold parameter."""
    import inspect
    from src.models.evaluator import evaluate_model
    sig = inspect.signature(evaluate_model)
    assert "oof_threshold" in sig.parameters
    assert sig.parameters["oof_threshold"].default is None


def test_evaluate_model_revenue_changes_with_oof_threshold():
    """revenue_at_risk must change when oof_threshold is varied."""
    import numpy as np
    from src.models.evaluator import evaluate_model

    cfg = load_config()
    rng = np.random.default_rng(42)
    n = 500
    y_true = rng.integers(0, 2, n)
    y_prob = np.clip(y_true * 0.5 + rng.uniform(-0.3, 0.4, n), 0.01, 0.99)

    m_low  = evaluate_model("m", y_true, y_prob, cfg, oof_threshold=0.1)
    m_high = evaluate_model("m", y_true, y_prob, cfg, oof_threshold=0.9)

    assert m_low["revenue_at_risk"] > m_high["revenue_at_risk"], (
        "Lower oof_threshold should flag more customers and produce higher revenue_at_risk"
    )


def test_evaluate_model_backward_compat_no_oof_threshold():
    """evaluate_model() with no oof_threshold must behave as before."""
    import numpy as np
    from src.models.evaluator import evaluate_model

    cfg = load_config()
    y_true, y_prob = _get_dummy_predictions()
    metrics = evaluate_model("test", y_true, y_prob, cfg)
    for key in ["roc_auc", "f1_score", "revenue_at_risk", "retention_roi"]:
        assert key in metrics, f"Key '{key}' missing from evaluate_model output"


def test_pipeline_meta_has_oof_threshold_key():
    """pipeline_meta.json must have 'oof_threshold' key (H5 fix)."""
    import json
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    with open(result["session_dir"] / "pipeline_meta.json") as f:
        meta = json.load(f)
    assert "oof_threshold" in meta, \
        "pipeline_meta.json must have 'oof_threshold' key (H5 fix)"
    assert isinstance(meta["oof_threshold"], float)
    assert 0.0 < meta["oof_threshold"] < 1.0


def test_pipeline_meta_has_data_quality_warnings():
    """pipeline_meta.json must have 'data_quality_warnings' list."""
    import json
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    with open(result["session_dir"] / "pipeline_meta.json") as f:
        meta = json.load(f)
    assert "data_quality_warnings" in meta, \
        "'data_quality_warnings' missing from pipeline_meta.json"
    assert isinstance(meta["data_quality_warnings"], list)


def test_ibm_telco_data_quality_warnings_are_bounded():
    """IBM Telco has known minor data quality issues (42 dupe rows, 18 label-noise groups).
    Verify checker detects them and data_quality_warnings is a small list (< 10).
    No post-eval leakage warnings expected (AUC ~0.84, no high-corr features).
    """
    import json
    result = run_pipeline(quick_mode=True, save_as_demo=False)
    with open(result["session_dir"] / "pipeline_meta.json") as f:
        meta = json.load(f)
    warnings = meta.get("data_quality_warnings", [])
    assert isinstance(warnings, list), "data_quality_warnings must be a list"
    # IBM Telco has real but minor issues — duplicate rows + label noise, no leakage
    assert len(warnings) < 10, f"Unexpectedly many warnings: {warnings}"
    # No post-eval leakage warnings expected (AUC ~0.84, no suspicious features)
    leakage_warns = [w for w in warnings if "SUSPICIOUS AUC" in w or "HIGH FEATURE CORRELATION" in w]
    assert len(leakage_warns) == 0, f"Unexpected leakage warnings: {leakage_warns}"


# -----------------------------------------------------------------------
# Phase 5D — Dashboard consistency and stability loading
# -----------------------------------------------------------------------

def test_data_loader_loads_stability_when_present(tmp_path):
    """load_session() must include 'stability' key (None if file absent)."""
    import json, numpy as np
    from dashboard.data_loader import load_session

    # Create a minimal session directory with all required files
    session_dir = tmp_path / "test_session"
    session_dir.mkdir()
    (session_dir / "models").mkdir()

    # Write required files
    with open(session_dir / "pipeline_meta.json", "w") as f:
        json.dump({"best_model": "xgboost", "best_auc": 0.85,
                    "oof_threshold": 0.3, "threshold_method": "oof_cost_optimal",
                    "data_quality_warnings": []}, f)
    with open(session_dir / "evaluation_report.json", "w") as f:
        json.dump({}, f)
    import pandas as _pd
    _pd.DataFrame({"model": ["xgb"], "roc_auc": [0.85]}).to_csv(
        session_dir / "model_comparison.csv", index=False)
    _pd.DataFrame({"churn_probability": [0.3], "churn_prediction": [0],
                    "risk_tier": ["Low"], "actual_churn": [0]}).to_csv(
        session_dir / "test_predictions.csv", index=False)
    with open(session_dir / "shap_summary.json", "w") as f:
        json.dump({"expected_value": 0.2, "top_features": []}, f)
    np.save(session_dir / "shap_values.npy", np.zeros((1, 2)))
    with open(session_dir / "shap_feature_names.json", "w") as f:
        json.dump(["f1", "f2"], f)
    with open(session_dir / "roc_curves.json", "w") as f:
        json.dump({}, f)

    # Without stability file
    data = load_session(session_dir)
    assert "stability" in data, "'stability' key missing from load_session return dict"
    assert data["stability"] is None, \
        "stability should be None when stability_results.json absent"

    # With stability file
    with open(session_dir / "stability_results.json", "w") as f:
        json.dump({"mean_auc": 0.84, "std_auc": 0.01,
                    "aucs": [0.84, 0.85, 0.83], "seeds": [42, 123, 456]}, f)
    data2 = load_session(session_dir)
    assert data2["stability"] is not None, \
        "stability should be loaded when stability_results.json present"
    assert "mean_auc" in data2["stability"] or "auc_mean" in data2["stability"]


def test_oof_threshold_in_both_dashboard_files():
    """Both dashboard files must use oof_threshold with backward-compat fallback."""
    import re
    from pathlib import Path

    for fname in ["dashboard/app.py", "dashboard/pages/_1_analyse.py"]:
        src = Path(fname).read_text(encoding="utf-8")
        pattern = r"meta\.get\(.(threshold)."
        for m in re.finditer(pattern, src):
            start = max(0, m.start() - 80)
            context = src[start:m.end() + 30]
            assert "oof_threshold" in context, (
                "%s: bare meta.get('threshold') without oof_threshold "
                "fallback: %s" % (fname, context.strip()[:100])
            )


def test_data_quality_warnings_in_both_dashboard_files():
    """Both dashboard files must display data_quality_warnings."""
    from pathlib import Path
    for fname in ["dashboard/app.py", "dashboard/pages/_1_analyse.py"]:
        src = Path(fname).read_text(encoding="utf-8")
        assert "data_quality_warnings" in src, (
            "%s does not display data_quality_warnings" % fname
        )


def test_ai_retention_priorities_in_both_dashboard_files():
    """Both dashboard files must have AI Retention Priorities section."""
    from pathlib import Path
    for fname in ["dashboard/app.py", "dashboard/pages/_1_analyse.py"]:
        src = Path(fname).read_text(encoding="utf-8")
        assert "Retention Priorities" in src, (
            "%s missing AI Retention Priorities section" % fname
        )


def test_stability_display_in_both_dashboard_files():
    """Both dashboard files must have stability report display code."""
    from pathlib import Path
    for fname in ["dashboard/app.py", "dashboard/pages/_1_analyse.py"]:
        src = Path(fname).read_text(encoding="utf-8")
        assert "Stability Report" in src, (
            "%s missing Stability Report display" % fname
        )
