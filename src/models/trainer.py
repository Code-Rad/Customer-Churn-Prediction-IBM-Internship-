"""
Model training for the Customer Churn Prediction System.

Builds all 6 models with correct imbalance-handling strategies.
scale_pos_weight for XGBoost is computed dynamically from training labels.

Models:
  1. Logistic Regression  — baseline
  2. Random Forest        — ensemble diversity
  3. Neural Network MLP   — non-linear patterns
  4. LightGBM             — fast gradient boosting
  5. XGBoost              — primary model (tuned via tuner.py)
  6. CatBoost             — handles any feature types, Ordered Boosting

Stacked Ensemble:
  All 6 base models (each wrapped with SMOTE) -> XGBoost meta-learner
  SMOTE is applied inside each OOF fold — no leakage.
"""

from __future__ import annotations

import json
import joblib
import numpy as np
from datetime import datetime
from pathlib import Path

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _compute_scale_pos_weight(y: np.ndarray) -> float:
    """Compute XGBoost scale_pos_weight from actual label distribution."""
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 1.0
    return round(n_neg / n_pos, 4)


def build_all_models(cfg: _DotDict, y_train: np.ndarray | None = None) -> dict:
    """
    Instantiate all 6 individual models.

    Args:
        cfg:     Project configuration object.
        y_train: Training labels (needed to compute dynamic scale_pos_weight).
                 If None, falls back to 1.0 for XGBoost.

    Returns:
        dict mapping model_name → unfitted estimator.
    """
    rs = cfg.preprocessing.random_state
    nn_cfg = cfg.neural_network
    cb_cfg = cfg.catboost

    spw = _compute_scale_pos_weight(y_train) if y_train is not None else 1.0
    logger.info(f"XGBoost scale_pos_weight={spw} (computed from training labels)")

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=rs,
            solver="saga",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=rs,
            n_jobs=-1,
        ),
        "neural_network": ImbPipeline([
            ("smote", SMOTE(random_state=rs)),
            ("clf", MLPClassifier(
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
            )),
        ]),
        "lightgbm": LGBMClassifier(
            n_estimators=cfg.lightgbm.n_estimators,
            is_unbalance=True,
            random_state=rs,
            n_jobs=-1,
            verbose=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=500,
            early_stopping_rounds=50,
            scale_pos_weight=spw,
            random_state=rs,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        ),
        "catboost": CatBoostClassifier(
            iterations=cb_cfg.iterations,
            depth=cb_cfg.depth,
            learning_rate=cb_cfg.learning_rate,
            auto_class_weights="Balanced",
            random_seed=rs,
            verbose=0,
            allow_writing_files=False,
        ),
    }
    return models


def build_stacked_ensemble(
    cfg: _DotDict,
    y_train: np.ndarray | None = None,
    base_estimators: list | None = None,
    meta_learner: str = "xgboost",
) -> StackingClassifier:
    """
    Build the stacked ensemble with SMOTE-wrapped base estimators.

    Args:
        cfg:             Project configuration object.
        y_train:         Training labels for dynamic scale_pos_weight.
        base_estimators: Optional list of (name, model) tuples to use as base
                         estimators instead of building internal default copies.
                         Each model is cloned before SMOTE-wrapping so
                         StackingClassifier refits on every CV fold correctly.
                         When None (default), builds 6 internal default models —
                         preserves quick mode behavior exactly.
        meta_learner:    "xgboost" (default) or "logistic_regression".

    Returns:
        StackingClassifier: Unfitted.
    """
    rs = cfg.preprocessing.random_state
    nn_cfg = cfg.neural_network
    cb_cfg = cfg.catboost
    spw = _compute_scale_pos_weight(y_train) if y_train is not None else 1.0

    def _smote_pipe(name, clf):
        """Clone clf (reset fitted state, keep hyperparams) then wrap with SMOTE."""
        return ImbPipeline([
            ("smote", SMOTE(random_state=rs)),
            (name, clone(clf)),
        ])

    if base_estimators is None:
        # Quick mode path — internal default models, identical to previous behavior
        estimators = [
            ("lr", _smote_pipe("clf", LogisticRegression(
                class_weight="balanced", max_iter=5000,
                random_state=rs, solver="saga",
            ))),
            ("rf", _smote_pipe("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=rs, n_jobs=-1,
            ))),
            ("nn", _smote_pipe("clf", MLPClassifier(
                hidden_layer_sizes=tuple(nn_cfg.hidden_layer_sizes),
                alpha=nn_cfg.alpha, max_iter=nn_cfg.max_iter,
                early_stopping=True, n_iter_no_change=nn_cfg.n_iter_no_change,
                learning_rate_init=nn_cfg.learning_rate_init,
                validation_fraction=0.1, random_state=rs,
            ))),
            ("lgbm", _smote_pipe("clf", LGBMClassifier(
                n_estimators=300, is_unbalance=True,
                random_state=rs, n_jobs=-1, verbose=-1,
            ))),
            ("xgb", _smote_pipe("clf", XGBClassifier(
                n_estimators=300, scale_pos_weight=spw,
                random_state=rs, n_jobs=-1,
                eval_metric="logloss", verbosity=0,
            ))),
            ("cb", _smote_pipe("clf", CatBoostClassifier(
                iterations=300, depth=cb_cfg.depth,
                learning_rate=cb_cfg.learning_rate,
                auto_class_weights="Balanced",
                random_seed=rs, verbose=0,
                allow_writing_files=False,
            ))),
        ]
    else:
        # Deep mode path — clone and wrap provided tuned models
        estimators = [
            (name, _smote_pipe(name, model))
            for name, model in base_estimators
        ]

    if meta_learner == "logistic_regression":
        final_estimator = LogisticRegression(
            C=0.1, max_iter=1000, random_state=rs,
        )
    else:  # "xgboost" — default, current behavior
        final_estimator = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            scale_pos_weight=spw,
            random_state=rs,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        )

    # Note (L4): sklearn 1.3+ correctly passes only prob_1 (one column per
    # base model) for binary classifiers with stack_method="predict_proba".
    # Verified: stack.transform(X).shape[1] == 6 (not 12) after fitting.
    # If this ever regresses in a sklearn update, switch stack_method to
    # "decision_function" or add a custom SingleOutputPassthrough wrapper.
    return StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=cfg.models.cv_folds,
        stack_method="predict_proba",
        n_jobs=2,   # Safe on 8GB RAM; -1 risks OOM on large datasets with SMOTE
    )


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    eval_set: tuple | None = None,
):
    """
    Train a single model with optional early stopping.

    Args:
        model:      Unfitted estimator.
        X_train:    Training features.
        y_train:    Training labels.
        model_name: Identifier for logging.
        eval_set:   Optional (X_val, y_val) tuple for early stopping.
                    Used only for XGBoost and LightGBM. Ignored for all
                    other models.

    Returns:
        Fitted model.
    """
    logger.info(f"Training {model_name}...")
    start = datetime.now()

    if model_name in ("xgboost", "xgboost_tuned") and eval_set is not None:
        X_val, y_val = eval_set
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        best_round = getattr(model, "best_iteration", None)
        if best_round is not None:
            logger.info(f"{model_name} early stopped at round {best_round}")
        # Clear early_stopping_rounds after fit so downstream callers that clone
        # this model (e.g. cross_val_predict in compute_oof_threshold) can refit
        # without an eval_set. Prediction behavior is unaffected — best_iteration
        # is already stored on the fitted booster and used automatically.
        model.set_params(early_stopping_rounds=None)
    elif model_name in ("xgboost", "xgboost_tuned") and eval_set is None:
        # early_stopping_rounds on the constructor requires eval_set — disable it.
        # Not restored: early_stopping_rounds only affects training, not prediction.
        # Leaving it as None prevents cross_val_predict from failing in downstream callers.
        model.set_params(early_stopping_rounds=None)
        model.fit(X_train, y_train)
    elif model_name in ("lightgbm", "lightgbm_tuned") and eval_set is not None:
        import lightgbm as lgb
        X_val, y_val = eval_set
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(period=-1)],
        )
        best_round = getattr(model, "best_iteration_", None)
        if best_round is not None:
            logger.info(f"{model_name} early stopped at round {best_round}")
    else:
        model.fit(X_train, y_train)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"{model_name} done in {elapsed:.1f}s")
    return model


def save_model(
    model,
    model_name: str,
    cfg: _DotDict,
    session_dir: Path | None = None,
    metrics: dict | None = None,
) -> str:
    """
    Persist a trained model with a timestamp.

    Saves to session_dir/models/ if provided, else cfg.paths.models.

    Returns:
        str: Path to the saved _best.joblib file.
    """
    root = Path(__file__).parent.parent.parent

    if session_dir is not None:
        models_dir = session_dir / "models"
    else:
        models_dir = root / cfg.paths.models

    models_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_path = models_dir / f"{model_name}_best.joblib"
    joblib.dump(model, best_path)

    if metrics:
        meta = {
            "model_name": model_name,
            "trained_at": ts,
            **{k: v for k, v in metrics.items() if not isinstance(v, (list, dict, np.ndarray))},
        }
        with open(models_dir / f"{model_name}_{ts}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    logger.info(f"Saved {model_name} -> {best_path}")
    return str(best_path)
