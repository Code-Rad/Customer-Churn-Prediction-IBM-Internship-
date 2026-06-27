import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config
from src.data.loader import load_raw_data
from src.data.validator import validate_data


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
