"""
Optuna-based hyperparameter tuning for XGBoost, CatBoost, and LightGBM.

Adaptive trial counts based on dataset size with smooth interpolation zones:
  < 1,500 rows         -> min(100, default_trials)
  1,500 - 2,500 rows   -> linear interpolation: 100 -> default_trials
  2,500 - 18,000 rows  -> default_trials
  18,000 - 22,000 rows -> linear interpolation: default_trials -> min(150, default_trials)
  > 22,000 rows        -> min(150, default_trials)

All random seeds from cfg.preprocessing.random_state.
"""

from __future__ import annotations

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _compute_spw(y: np.ndarray) -> float:
    """Compute XGBoost scale_pos_weight from actual label distribution."""
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    return round(n_neg / n_pos, 4) if n_pos > 0 else 1.0


def _adaptive_trials(n_rows: int, default_trials: int) -> int:
    """
    Return Optuna trial count scaled to dataset size.

    Uses smooth linear interpolation in two transition zones instead of
    hard cliffs, avoiding a 100-trial discontinuity from a 1-row dataset
    size difference near the 2,000-row boundary.

    Zones:
      < 1,500 rows         -> min(100, default_trials)
      1,500 - 2,500 rows   -> linear interpolation: 100 -> default_trials
      2,500 - 18,000 rows  -> default_trials
      18,000 - 22,000 rows -> linear interpolation: default_trials -> min(150, default_trials)
      > 22,000 rows        -> min(150, default_trials)
    """
    small_cap = min(100, default_trials)
    large_cap = min(150, default_trials)

    if n_rows < 1_500:
        return small_cap
    elif n_rows < 2_500:
        frac = (n_rows - 1_500) / (2_500 - 1_500)
        return int(round(small_cap + frac * (default_trials - small_cap)))
    elif n_rows <= 18_000:
        return default_trials
    elif n_rows < 22_000:
        frac = (n_rows - 18_000) / (22_000 - 18_000)
        return int(round(default_trials + frac * (large_cap - default_trials)))
    else:
        return large_cap


def _wrap_for_imbalance(model, imbalance_strategy: str, random_state: int):
    """
    Optionally wrap a model in a SMOTE pipeline for Optuna's cross-validation.

    When imbalance_strategy="smote", hyperparameters are searched in the
    same imbalance-handling regime the model will be deployed in (e.g.,
    inside the stacked ensemble's SMOTE-wrapped base estimators).

    When imbalance_strategy="native" (default), the model's own imbalance
    handling (scale_pos_weight, is_unbalance, auto_class_weights) is used
    with no resampling — this is the current, unchanged tuning behavior
    for standalone tuned models (xgboost_tuned, lightgbm_tuned, catboost_tuned).

    Args:
        model:              Unfitted estimator instance.
        imbalance_strategy: "native" or "smote".
        random_state:       Seed for SMOTE.

    Returns:
        The model unchanged ("native") or wrapped in an ImbPipeline ("smote").
    """
    if imbalance_strategy == "smote":
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import SMOTE
        return ImbPipeline([
            ("smote", SMOTE(random_state=random_state)),
            ("clf", model),
        ])
    elif imbalance_strategy == "native":
        return model
    else:
        raise ValueError(
            f"imbalance_strategy must be 'native' or 'smote', got '{imbalance_strategy}'"
        )


# -----------------------------------------------------------------------
# XGBoost tuning
# -----------------------------------------------------------------------

def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
    imbalance_strategy: str = "native",
) -> dict:
    """
    Run Optuna hyperparameter search for XGBoost.

    Trial count adapts to dataset size (see _adaptive_trials).
    Pruning via MedianPruner when cfg.models.pruning_enabled=True.

    Args:
        X_train:            Training features.
        y_train:            Training labels.
        cfg:                Project configuration object.
        imbalance_strategy: "native" (default) uses scale_pos_weight only —
                            matches current standalone tuned-model deployment.
                            "smote" wraps each CV fold's training data in SMOTE —
                            use when tuning specifically for SMOTE-wrapped
                            deployment (e.g., future stack-specific retuning).

    Returns:
        dict: Best hyperparameters ready for XGBClassifier(**params).
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    rs = cfg.preprocessing.random_state
    n_trials = _adaptive_trials(len(X_train), cfg.models.optuna_trials)
    cv_folds = cfg.models.cv_folds
    spw = _compute_spw(y_train)

    logger.info(f"XGBoost Optuna: {n_trials} trials, {cv_folds}-fold CV, spw={spw}")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    cv_splits = list(cv.split(X_train, y_train))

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
            "max_delta_step": trial.suggest_int("max_delta_step", 0, 10),
            "scale_pos_weight": spw,
            "random_state": rs,
            "n_jobs": 1,
            "eval_metric": "logloss",
            "verbosity": 0,
        }

        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
            X_fold_tr, X_fold_val = X_train[train_idx], X_train[val_idx]
            y_fold_tr, y_fold_val = y_train[train_idx], y_train[val_idx]

            model = XGBClassifier(**params)
            model = _wrap_for_imbalance(model, imbalance_strategy, rs)
            model.fit(X_fold_tr, y_fold_tr)
            probs = model.predict_proba(X_fold_val)[:, 1]
            fold_scores.append(roc_auc_score(y_fold_val, probs))

            trial.report(float(np.mean(fold_scores)), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    sampler = TPESampler(seed=rs)
    pruner = (
        optuna.pruners.MedianPruner(n_warmup_steps=cfg.models.pruning_warmup_steps)
        if cfg.models.pruning_enabled
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params.copy()
    best_params.update({
        "scale_pos_weight": spw,
        "random_state": rs,
        "n_jobs": -1,
        "eval_metric": "logloss",
        "verbosity": 0,
    })

    logger.info(
        f"XGBoost Optuna done — best CV AUC: {study.best_value:.4f} "
        f"(trial #{study.best_trial.number})"
    )
    return best_params


def build_tuned_xgboost(best_params: dict) -> XGBClassifier:
    """Instantiate XGBClassifier from tune_xgboost() output."""
    return XGBClassifier(**best_params)


# -----------------------------------------------------------------------
# LightGBM tuning
# -----------------------------------------------------------------------

def tune_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
    imbalance_strategy: str = "native",
) -> dict:
    """
    Run Optuna hyperparameter search for LightGBM.

    Trial count adapts to dataset size (see _adaptive_trials).
    Pruning via MedianPruner when cfg.models.pruning_enabled=True.

    Args:
        X_train:            Training features.
        y_train:            Training labels.
        cfg:                Project configuration object.
        imbalance_strategy: "native" (default) uses is_unbalance=True —
                            matches current standalone tuned-model deployment.
                            "smote" wraps each CV fold's training data in SMOTE.

    Returns:
        dict: Best hyperparameters ready for LGBMClassifier(**params).
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    rs = cfg.preprocessing.random_state
    n_trials = _adaptive_trials(len(X_train), cfg.lightgbm.optuna_trials)
    cv_folds = cfg.models.cv_folds

    logger.info(f"LightGBM Optuna: {n_trials} trials, {cv_folds}-fold CV")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    cv_splits = list(cv.split(X_train, y_train))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
            "is_unbalance": True,
            "random_state": rs,
            "n_jobs": 1,
            "verbose": -1,
        }

        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
            X_fold_tr, X_fold_val = X_train[train_idx], X_train[val_idx]
            y_fold_tr, y_fold_val = y_train[train_idx], y_train[val_idx]

            model = LGBMClassifier(**params)
            model = _wrap_for_imbalance(model, imbalance_strategy, rs)
            model.fit(X_fold_tr, y_fold_tr)
            probs = model.predict_proba(X_fold_val)[:, 1]
            fold_scores.append(roc_auc_score(y_fold_val, probs))

            trial.report(float(np.mean(fold_scores)), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    sampler = TPESampler(seed=rs)
    pruner = (
        optuna.pruners.MedianPruner(n_warmup_steps=cfg.models.pruning_warmup_steps)
        if cfg.models.pruning_enabled
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params.copy()
    best_params.update({
        "is_unbalance": True,
        "random_state": rs,
        "n_jobs": -1,
        "verbose": -1,
    })

    logger.info(
        f"LightGBM Optuna done — best CV AUC: {study.best_value:.4f} "
        f"(trial #{study.best_trial.number})"
    )
    return best_params


def build_tuned_lightgbm(best_params: dict) -> LGBMClassifier:
    """Instantiate LGBMClassifier from tune_lightgbm() output."""
    return LGBMClassifier(**best_params)


# -----------------------------------------------------------------------
# CatBoost tuning
# -----------------------------------------------------------------------

def tune_catboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: _DotDict,
    imbalance_strategy: str = "native",
) -> dict:
    """
    Run Optuna hyperparameter search for CatBoost.

    Trial count adapts to dataset size (see _adaptive_trials).
    Pruning via MedianPruner when cfg.models.pruning_enabled=True.

    Args:
        X_train:            Training features.
        y_train:            Training labels.
        cfg:                Project configuration object.
        imbalance_strategy: "native" (default) uses auto_class_weights="Balanced" —
                            matches current standalone tuned-model deployment.
                            "smote" wraps each CV fold's training data in SMOTE.

    Returns:
        dict: Best hyperparameters ready for CatBoostClassifier(**params).
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    rs = cfg.preprocessing.random_state
    n_trials = _adaptive_trials(len(X_train), cfg.catboost.optuna_trials)
    cv_folds = cfg.models.cv_folds

    logger.info(f"CatBoost Optuna: {n_trials} trials, {cv_folds}-fold CV")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    cv_splits = list(cv.split(X_train, y_train))

    def objective(trial: optuna.Trial) -> float:
        # bootstrap_type="Bayesian" is required for bagging_temperature.
        # subsample is removed — it requires Bernoulli/Poisson bootstrap,
        # which is incompatible with Bayesian bootstrap.
        params = {
            "iterations": trial.suggest_int("iterations", 200, 800),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 20),
            "bootstrap_type": "Bayesian",
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
            "auto_class_weights": "Balanced",
            "random_seed": rs,
            "verbose": 0,
            "allow_writing_files": False,
        }

        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
            X_fold_tr, X_fold_val = X_train[train_idx], X_train[val_idx]
            y_fold_tr, y_fold_val = y_train[train_idx], y_train[val_idx]

            model = CatBoostClassifier(**params)
            model = _wrap_for_imbalance(model, imbalance_strategy, rs)
            model.fit(X_fold_tr, y_fold_tr)
            probs = model.predict_proba(X_fold_val)[:, 1]
            fold_scores.append(roc_auc_score(y_fold_val, probs))

            trial.report(float(np.mean(fold_scores)), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    sampler = TPESampler(seed=rs)
    pruner = (
        optuna.pruners.MedianPruner(n_warmup_steps=cfg.models.pruning_warmup_steps)
        if cfg.models.pruning_enabled
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params.copy()
    best_params.update({
        "bootstrap_type": "Bayesian",
        "auto_class_weights": "Balanced",
        "random_seed": rs,
        "verbose": 0,
        "allow_writing_files": False,
    })

    logger.info(
        f"CatBoost Optuna done — best CV AUC: {study.best_value:.4f} "
        f"(trial #{study.best_trial.number})"
    )
    return best_params


def build_tuned_catboost(best_params: dict) -> CatBoostClassifier:
    """Instantiate CatBoostClassifier from tune_catboost() output."""
    return CatBoostClassifier(**best_params)
