"""
Optuna-based hyperparameter tuning for XGBoost.

Runs 150 Bayesian optimization trials (TPESampler) using 5-fold stratified
cross-validation as the objective. The best parameters are returned and used
to retrain the final model on the full training set.

Design decisions:
    - CV-based objective only (no early_stopping_rounds inside trials) —
      early stopping inside CV is complex and bug-prone on small folds.
    - Early stopping IS used when training the final model after Optuna
      finds the best params, because then we have a clean eval set.
    - scale_pos_weight is fixed at 2.77 (class ratio) — tuning it would
      conflate imbalance handling with hyperparameter search.
    - All random seeds come from cfg.preprocessing.random_state.
    - Optuna logging suppressed to WARNING to keep pipeline output clean.
"""

import logging
import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Fixed — tuning would conflate imbalance handling with hyperparameter search
_SCALE_POS_WEIGHT: float = 2.77

# Suppress Optuna's verbose trial-by-trial output
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _build_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
):
    """
    Build the Optuna objective function (closure over training data).

    Args:
        X_train: Preprocessed training feature array.
        y_train: Binary training labels (1=churn, 0=stay).
        cfg:     Project configuration object.

    Returns:
        Callable: objective(trial) → mean ROC-AUC across 5 CV folds.
    """
    rs = cfg.preprocessing.random_state
    cv_folds = cfg.models.cv_folds
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 5.0),
            # Fixed — not tuned
            "scale_pos_weight": _SCALE_POS_WEIGHT,
            "random_state": rs,
            "n_jobs": -1,
            "eval_metric": "logloss",
            "verbosity": 0,
        }

        model = XGBClassifier(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,  # outer parallelism from Optuna; avoid nested n_jobs
        )
        return float(scores.mean())

    return objective


def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
) -> dict:
    """
    Run Optuna hyperparameter search for XGBoost.

    Uses TPESampler with a fixed seed for reproducibility. The objective is
    mean ROC-AUC over 5-fold stratified cross-validation on the training set.

    Args:
        X_train: Preprocessed training feature array (numpy).
        y_train: Binary training labels (1=churn, 0=stay).
        cfg:     Project configuration object from load_config().

    Returns:
        dict: Best hyperparameters found (ready to pass to XGBClassifier).
            Includes scale_pos_weight, random_state, n_jobs, eval_metric,
            and verbosity so the caller can use them directly.
    """
    rs = cfg.preprocessing.random_state
    n_trials = cfg.models.optuna_trials

    logger.info(
        f"Starting Optuna XGBoost tuning — {n_trials} trials, "
        f"{cfg.models.cv_folds}-fold CV, seed={rs}"
    )

    sampler = TPESampler(seed=rs)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="xgboost_churn",
    )

    objective = _build_objective(X_train, y_train, cfg)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params.copy()
    # Add fixed and runtime params so caller can build XGBClassifier directly
    best_params.update({
        "scale_pos_weight": _SCALE_POS_WEIGHT,
        "random_state": rs,
        "n_jobs": -1,
        "eval_metric": "logloss",
        "verbosity": 0,
    })

    logger.info(
        f"Optuna complete — best CV ROC-AUC: {study.best_value:.4f} "
        f"(trial #{study.best_trial.number})"
    )
    logger.info(f"Best params: {best_params}")

    return best_params


def build_tuned_xgboost(best_params: dict) -> XGBClassifier:
    """
    Instantiate an XGBClassifier from the params returned by tune_xgboost().

    Args:
        best_params: Dict from tune_xgboost() — includes all required keys.

    Returns:
        XGBClassifier: Unfitted model ready for final training.
    """
    return XGBClassifier(**best_params)
