import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config
from src.data.loader import load_raw_data
from src.data.validator import validate_data
from src.data.preprocessor import split_data, build_preprocessor, build_nn_preprocessor, get_feature_names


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


def test_get_feature_names_matches_columns():
    cfg = load_config()
    df = load_raw_data(cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    pipe = build_preprocessor(cfg)
    X_train_t = pipe.fit_transform(X_train)
    names = get_feature_names(pipe)
    assert len(names) == X_train_t.shape[1]
