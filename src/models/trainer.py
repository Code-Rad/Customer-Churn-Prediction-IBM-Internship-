"""
Model training for the Customer Churn Prediction System.

Provides builders for all 5 individual models plus the stacked ensemble,
along with utilities for training and persisting models with full metadata.

Models built:
    1. Logistic Regression  — classical ML baseline
    2. Random Forest        — ensemble baseline
    3. Neural Network MLP   — deep learning comparison (sklearn MLPClassifier)
    4. LightGBM             — fast gradient boosting
    5. XGBoost              — primary model (tuned separately via tuner.py)
    6. Stacked Ensemble     — XGBoost + LightGBM → Logistic Regression meta-learner
                              Uses StackingClassifier with cv=5 for OOF predictions,
                              preventing leakage in the meta-learner training.

Class imbalance strategy (per model, not one-size-fits-all):
    - Logistic Regression  : class_weight='balanced'
    - Random Forest        : class_weight='balanced'
    - Neural Network       : class_weight='balanced' via sample_weight
    - LightGBM             : is_unbalance=True  (native flag)
    - XGBoost              : scale_pos_weight=2.77  (neg/pos ratio = 73.5/26.5)
    - Stacked Ensemble     : base models carry their own imbalance handling
"""

import json
import joblib
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Ratio of negative to positive class in IBM Telco dataset
# Used as scale_pos_weight for XGBoost: (1 - 0.265) / 0.265 ≈ 2.77
_SCALE_POS_WEIGHT: float = 2.77


def build_all_models(cfg: _DotDict) -> dict:
    """
    Instantiate all 5 individual models with correct hyperparameters
    and imbalance-handling strategies.

    Args:
        cfg: Project configuration object from load_config().

    Returns:
        dict: Mapping of model name → unfitted sklearn-compatible estimator.
            Keys: 'logistic_regression', 'random_forest', 'neural_network',
                  'lightgbm', 'xgboost'
    """
    rs = cfg.preprocessing.random_state
    nn_cfg = cfg.neural_network

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=rs,
            solver="saga",  # saga handles large/sparse feature spaces better than lbfgs
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=rs,
            n_jobs=-1,
        ),
        "neural_network": MLPClassifier(
            hidden_layer_sizes=tuple(nn_cfg.hidden_layer_sizes),
            activation="relu",
            solver="adam",
            alpha=nn_cfg.alpha,
            max_iter=nn_cfg.max_iter,
            early_stopping=True,
            n_iter_no_change=nn_cfg.n_iter_no_change,
            learning_rate_init=nn_cfg.learning_rate_init,
            validation_fraction=0.1,
            random_state=rs,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=500,
            is_unbalance=True,
            random_state=rs,
            n_jobs=-1,
            verbose=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=500,
            scale_pos_weight=_SCALE_POS_WEIGHT,
            random_state=rs,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        ),
    }
    return models


def build_stacked_ensemble(cfg: _DotDict) -> StackingClassifier:
    """
    Build the stacked ensemble: XGBoost + LightGBM → Logistic Regression.

    Uses sklearn StackingClassifier with cv=5, which automatically generates
    out-of-fold (OOF) predictions for the meta-learner — no leakage.

    Args:
        cfg: Project configuration object from load_config().

    Returns:
        StackingClassifier: Unfitted stacked ensemble.
    """
    rs = cfg.preprocessing.random_state

    estimators = [
        ("xgboost", XGBClassifier(
            n_estimators=300,
            scale_pos_weight=_SCALE_POS_WEIGHT,
            random_state=rs,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        )),
        ("lightgbm", LGBMClassifier(
            n_estimators=300,
            is_unbalance=True,
            random_state=rs,
            n_jobs=-1,
            verbose=-1,
        )),
    ]

    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=rs,
            solver="saga",
        ),
        cv=cfg.models.cv_folds,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    return stack


def train_model(model, X_train: np.ndarray, y_train: np.ndarray, model_name: str):
    """
    Train a single model. Applies sample_weight for Neural Network
    (MLPClassifier does not support class_weight natively).

    Args:
        model:      Unfitted sklearn-compatible estimator.
        X_train:    Preprocessed training feature array.
        y_train:    Binary training labels (1=churn, 0=stay).
        model_name: String identifier for logging.

    Returns:
        Fitted estimator.
    """
    logger.info(f"Training {model_name}...")
    start = datetime.now()

    if model_name == "neural_network":
        # MLPClassifier doesn't support class_weight; use sample_weight instead
        sample_weights = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"{model_name} trained in {elapsed:.1f}s")
    return model


def save_model(
    model,
    model_name: str,
    cfg: _DotDict,
    metrics: dict | None = None,
) -> str:
    """
    Persist a trained model with a timestamp and optional metrics metadata.

    Saves two files:
        - {model_name}_{timestamp}.joblib   — timestamped archive copy
        - {model_name}_best.joblib          — always points to latest save

    Also writes a JSON sidecar with training metadata if metrics are provided.

    Args:
        model:      Fitted estimator to save.
        model_name: String identifier used in filenames.
        cfg:        Project configuration object.
        metrics:    Optional dict of evaluation metrics to store in sidecar.

    Returns:
        str: Absolute path to the timestamped .joblib file.
    """
    root = Path(__file__).parent.parent.parent
    models_dir = root / cfg.paths.models
    models_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = models_dir / f"{model_name}_{ts}.joblib"
    best_path = models_dir / f"{model_name}_best.joblib"

    joblib.dump(model, model_path)
    joblib.dump(model, best_path)

    if metrics:
        meta = {
            "model_name": model_name,
            "trained_at": ts,
            **{k: v for k, v in metrics.items() if not isinstance(v, list)},
        }
        meta_path = models_dir / f"{model_name}_{ts}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    logger.info(f"Saved {model_name} -> {model_path}")
    return str(model_path)
