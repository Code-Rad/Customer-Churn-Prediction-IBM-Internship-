import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config


def test_config_loads():
    cfg = load_config()
    assert cfg.dataset.path == "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    assert cfg.dataset.target_column == "Churn"
    assert cfg.preprocessing.random_state == 42
    assert cfg.models.cv_folds == 5
    assert cfg.thresholds.high_risk == 0.75
    assert cfg.business.avg_customer_monthly_value == 65.0
