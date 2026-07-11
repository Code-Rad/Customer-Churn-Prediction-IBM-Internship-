"""
Universal end-to-end pipeline for Customer Churn Prediction.

Works with any customer CSV dataset — auto-detects churn column,
handles any column types, trains 6 models + stacked ensemble.

Usage:
    # Full training run on configured dataset
    python -m src.pipeline

    # Run on a specific CSV (returns session_dir path)
    from src.pipeline import run_pipeline
    result = run_pipeline(data_path="path/to/customer_data.csv")

    # Quick mode (no Optuna, ~3-5 min)
    result = run_pipeline(data_path="...", quick_mode=True)

Output saved to data/sessions/{timestamp}/ (or data/demo/ for demo generation).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import warnings
import joblib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress only the LightGBM feature-name mismatch warning from StackingClassifier.
# This warning fires because StackingClassifier passes numpy arrays to LightGBM
# which was fitted on a DataFrame. It is a cosmetic warning — predictions are correct.
# We target only this specific message to preserve all other UserWarnings (e.g.,
# sklearn ConvergenceWarning for undertrained models).
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="lightgbm",
)
from sklearn.metrics import roc_curve as _sk_roc, precision_recall_curve as _sk_pr
from sklearn.model_selection import train_test_split

from src.data.loader import load_raw_data, load_csv
from src.data.validator import validate_data
from src.intelligence.dataset_profiler import profile_dataset
from src.intelligence.churn_detector import detect_churn_column, detect_id_column, encode_target
from src.preprocessing.universal_preprocessor import UniversalPreprocessor
from src.preprocessing.feature_engineer import AutoFeatureEngineer
from src.preprocessing.feature_selector import FeatureSelector
from src.models.trainer import build_all_models, build_stacked_ensemble, train_model, save_model
from src.models.tuner import (
    tune_xgboost, build_tuned_xgboost,
    tune_lightgbm, build_tuned_lightgbm,
    tune_catboost, build_tuned_catboost,
    _adaptive_trials,
)
from src.models.evaluator import compare_models, evaluate_model
from src.models.predictor import calibrate_model, predict_batch
from src.explainability.shap_analyzer import ShapAnalyzer
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Temporal split helpers (C2 — chronological split when datetime col exists)
# ---------------------------------------------------------------------------

def _detect_datetime_column_for_split(profile: dict) -> str | None:
    """
    Return the first datetime column name from the dataset profile, or None.

    Called only when cfg.preprocessing.temporal_split_enabled is True.
    Uses profile["datetime_cols"] which is populated by dataset_profiler.
    """
    datetime_cols = profile.get("datetime_cols", [])
    return datetime_cols[0] if datetime_cols else None


def _temporal_train_test_split(
    X_full: "pd.DataFrame",
    y_full: "pd.Series",
    datetime_col: str,
    test_size: float,
) -> tuple:
    """
    Chronological train/test split based on a datetime column present in X_full.

    Sorts rows by the datetime column ascending, then takes the last
    test_size fraction as the test set. This ensures the model is always
    evaluated on data that came AFTER its training window — the real-world
    deployment scenario.

    Args:
        X_full:       Full feature DataFrame (datetime_col must be a column here).
        y_full:       Full target Series aligned with X_full.
        datetime_col: Column name to sort by.
        test_size:    Fraction of data to reserve as test (e.g. 0.20).

    Returns:
        (X_train_raw, X_test_raw, y_train, y_test)
    """
    dt_series = pd.to_datetime(X_full[datetime_col], errors="coerce")
    sort_order = dt_series.argsort()
    X_sorted = X_full.iloc[sort_order].reset_index(drop=True)
    y_sorted = y_full.iloc[sort_order].reset_index(drop=True)

    split_idx = int(len(X_sorted) * (1.0 - test_size))
    return (
        X_sorted.iloc[:split_idx],
        X_sorted.iloc[split_idx:],
        y_sorted.iloc[:split_idx],
        y_sorted.iloc[split_idx:],
    )


# ---------------------------------------------------------------------------
# Stability check helper (M1 — optional multi-seed AUC stability)
# ---------------------------------------------------------------------------

def clone_best_model_for_stability(best_model) -> object:
    """
    Return an unfitted clone of the best model for stability re-training.

    Uses sklearn.base.clone which recursively clones pipelines, ensembles,
    and all nested estimators without copying fitted attributes.
    """
    from sklearn.base import clone
    return clone(best_model)


def _dataset_hash(data_path: str) -> str:
    """
    Compute a stable MD5 hash of a CSV file's contents.
    Used to detect if a dataset has already been trained on,
    so we never retrain the same data twice.
    """
    h = hashlib.md5()
    with open(data_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cached_session(data_path: str, root: Path, sessions_path: str) -> Path | None:
    """
    Check if this exact dataset has been trained before.
    Returns the cached session directory if found and complete, else None.
    """
    try:
        file_hash = _dataset_hash(data_path)
        sessions_root = root / sessions_path
        if not sessions_root.exists():
            return None
        # Each session stores a hash.txt file if it was hash-cached
        for session_dir in sorted(sessions_root.iterdir(), reverse=True):
            hash_file = session_dir / "dataset_hash.txt"
            if hash_file.exists() and hash_file.read_text().strip() == file_hash:
                # Verify the session is complete (all required files exist)
                required = [
                    "pipeline_meta.json", "evaluation_report.json",
                    "model_comparison.csv", "test_predictions.csv",
                    "shap_summary.json", "shap_values.npy",
                    "shap_feature_names.json", "roc_curves.json",
                    "preprocessors.joblib",
                ]
                if all((session_dir / f).exists() for f in required):
                    return session_dir
    except Exception:
        pass
    return None


def _run_data_quality_checks(
    df: "pd.DataFrame",
    target_col: str,
    cfg: "object",
) -> list:
    """
    Run fast data quality heuristics on the raw DataFrame.

    Checks (all non-blocking — returns warnings, never raises):
        1. Exact duplicate rows (all columns including target identical)
        2. Contradictory labels (identical features, different targets)
        3. Target label validity (non-binary values)
        4. Missingness asymmetry per feature vs target (leakage signal)

    Args:
        df:         Raw DataFrame with features + target column.
        target_col: Name of the target/churn column.
        cfg:        Project configuration.

    Returns:
        list[str]: Warning messages. Empty list if all checks pass.
    """
    dq_cfg = cfg.data_quality
    warnings_out: list = []

    # 1. Exact duplicate detection (H3)
    n_before = len(df)
    n_dupes = df.duplicated(keep=False).sum()
    if n_dupes > 0:
        dupe_frac = n_dupes / n_before
        msg = (
            f"DUPLICATE ROWS: {n_dupes} rows ({dupe_frac:.1%} of dataset) "
            f"are exact duplicates. Deduplication will remove "
            f"{int(df.duplicated(keep='first').sum())} redundant rows."
        )
        warnings_out.append(msg)
        if dupe_frac > dq_cfg.dedup_warn_threshold:
            warnings_out.append(
                f"HIGH DUPLICATION WARNING: {dupe_frac:.1%} duplicate rate "
                f"exceeds {dq_cfg.dedup_warn_threshold:.0%} threshold. "
                f"This level of duplication may indicate a data export error."
            )

    # 2. Contradictory labels (H2) — identical features, different targets
    feat_cols = [c for c in df.columns if c != target_col]
    if feat_cols:
        try:
            label_conflict = (
                df.groupby(feat_cols)[target_col]
                .nunique()
                .gt(1)
                .sum()
            )
            if label_conflict > 0:
                warnings_out.append(
                    f"LABEL NOISE DETECTED: {label_conflict} groups of identical "
                    f"feature rows have conflicting target labels. "
                    f"This is direct evidence of label noise in the dataset."
                )
        except Exception:
            pass  # groupby on mixed types may fail — skip gracefully

    # 3. Target validity (H2) — values other than binary
    y = df[target_col]
    valid_values = {0, 1, "0", "1", True, False, "Yes", "No",
                    "yes", "no", "TRUE", "FALSE"}
    try:
        unique_vals = set(y.dropna().unique())
        if not unique_vals.issubset(valid_values):
            unexpected = unique_vals - valid_values
            warnings_out.append(
                f"TARGET VALIDITY: Unexpected values in '{target_col}': "
                f"{unexpected}. Expected binary (0/1). "
                f"Check data encoding."
            )
    except Exception:
        pass

    # 4. Missingness asymmetry (C3 leakage heuristic)
    try:
        encoded_y = y.map({"Yes": 1, "No": 0, True: 1, False: 0}).fillna(y)
        encoded_y = pd.to_numeric(encoded_y, errors="coerce")
        churners = encoded_y == 1
        non_churners = encoded_y == 0
        n_churn = int(churners.sum())
        n_non = int(non_churners.sum())
        if n_churn > 0 and n_non > 0:
            for col in feat_cols:
                if df[col].isna().mean() >= 0.05:
                    miss_churn = float(df.loc[churners, col].isna().mean())
                    miss_non = float(df.loc[non_churners, col].isna().mean())
                    asymmetry = abs(miss_churn - miss_non)
                    if asymmetry >= dq_cfg.missingness_asymmetry_threshold:
                        warnings_out.append(
                            f"MISSINGNESS LEAKAGE RISK: Column '{col}' has "
                            f"{miss_churn:.0%} missing for churners vs "
                            f"{miss_non:.0%} for non-churners "
                            f"(asymmetry={asymmetry:.0%}). "
                            f"This column may encode the target through its "
                            f"missingness pattern — verify it is available "
                            f"at prediction time."
                        )
    except Exception:
        pass  # Never block pipeline for quality checks

    for w in warnings_out:
        logger.warning(f"DATA QUALITY: {w}")

    return warnings_out


def run_pipeline(
    data_path: str | None = None,
    config_path: str | None = None,
    quick_mode: bool = False,
    save_as_demo: bool = False,
    progress_fn=None,
    compute_stability: bool = False,
) -> dict:
    """
    Execute the full training and evaluation pipeline on any dataset.

    Args:
        data_path:    Path to the input CSV. If None, uses cfg.dataset.path.
        config_path:  Path to config.yaml. If None, uses default location.
        quick_mode:   If True, skip Optuna tuning (3-5 min vs 15-25 min).
        save_as_demo:      If True, save results to data/demo/ instead of a
                           timestamped session dir.
        progress_fn:       Optional callable(message: str) for progress updates.
        compute_stability: If True, re-train the best model on 3 additional random
                           seeds (cfg.models.stability_check_seeds) and report AUC
                           variance. Opt-in only — adds ~3× best-model training time.

    Returns:
        dict with keys:
            session_dir   — Path to the directory containing all outputs
            eval_results  — dict of model_name → metrics
            best_model    — str name of the best model
            best_auc      — float
            profile       — dataset profile dict
    """
    def _log(msg: str):
        logger.info(msg)
        if progress_fn:
            progress_fn(msg)

    # Populated by Steps 2b and 11d — saved to pipeline_meta.json
    data_quality_warnings: list = []

    cfg = load_config(config_path)
    root = Path(__file__).parent.parent

    # ------------------------------------------------------------------ #
    # Cache check — if this exact dataset was trained before, load it
    # instantly instead of retraining. Skip for demo saves.
    # ------------------------------------------------------------------ #
    if data_path is not None and not save_as_demo:
        cached = find_cached_session(str(data_path), root, cfg.paths.sessions)
        if cached is not None:
            _log(f"Cache hit — loading existing results from {cached.name} (skipping retraining)")
            # Load meta to return consistent result dict
            with open(cached / "pipeline_meta.json") as f:
                cached_meta = json.load(f)
            import pandas as _pd
            cached_comp = _pd.read_csv(cached / "model_comparison.csv")
            return {
                "session_dir": cached,
                "eval_results": {},        # full eval_results not needed by dashboard
                "best_model": cached_meta.get("best_model", ""),
                "best_auc": cached_meta.get("best_auc", 0.0),
                "profile": {},
                "comparison_df": cached_comp,
                "from_cache": True,
            }

    # Session directory
    if save_as_demo:
        session_dir = root / cfg.paths.demo
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = root / cfg.paths.sessions / ts

    session_dir.mkdir(parents=True, exist_ok=True)
    models_dir = session_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Step 1: Load data
    # ------------------------------------------------------------------ #
    _log("Loading dataset...")
    if data_path is not None:
        df = load_csv(str(data_path))
    else:
        df = load_raw_data(cfg)

    # ------------------------------------------------------------------ #
    # Step 2: Dataset intelligence — detect columns
    # ------------------------------------------------------------------ #
    _log("Profiling dataset and detecting columns...")

    # Detect churn column
    churn_col = cfg.dataset.target_column
    if churn_col not in df.columns:
        churn_col = detect_churn_column(
            df,
            hints=list(cfg.intelligence.churn_column_hints),
            churn_rate_min=cfg.intelligence.churn_rate_min,
            churn_rate_max=cfg.intelligence.churn_rate_max,
        )
        if churn_col is None:
            raise ValueError(
                "Could not auto-detect churn column. "
                "Set dataset.target_column in config.yaml."
            )

    # Detect ID column
    id_col = cfg.dataset.customer_id_column
    if id_col not in df.columns:
        id_col = detect_id_column(
            df,
            hints=list(cfg.intelligence.id_column_hints),
            id_unique_threshold=cfg.intelligence.id_unique_threshold,
        )

    _log(f"Churn column: '{churn_col}' | ID column: '{id_col or 'none'}'")

    # Encode target to binary int
    y_raw = encode_target(df[churn_col])
    valid_mask = y_raw.notna()
    df = df[valid_mask].copy()
    y_full = y_raw[valid_mask].astype(int)

    churn_rate = float(y_full.mean())
    _log(f"Dataset: {len(df):,} customers | churn rate: {churn_rate:.1%}")

    # Build feature matrix (drop churn col and ID col)
    drop_cols = [churn_col]
    if id_col and id_col in df.columns:
        drop_cols.append(id_col)
    X_full = df.drop(columns=drop_cols, errors="ignore")

    # Profile dataset (for dashboard display)
    profile = profile_dataset(
        X_full,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_column_hints=list(cfg.intelligence.id_column_hints),
        id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
    )
    profile["churn_col"] = churn_col
    profile["id_col"] = id_col
    profile["churn_rate"] = round(churn_rate, 4)

    with open(session_dir / "profile.json", "w") as f:
        json.dump(profile, f, indent=2)

    # Validation report
    validate_data(df.assign(**{churn_col: y_full}), cfg)

    # ------------------------------------------------------------------ #
    # Step 2b: Data quality checks and deduplication (H2, H3 fixes)
    # X_full and y_full are pandas DataFrame/Series here — .loc[] works.
    # Dedup MUST happen BEFORE the train/test split so duplicate rows
    # cannot span both train and test sets (which would inflate AUC).
    # ------------------------------------------------------------------ #
    _log("Running data quality checks...")
    _df_for_quality = X_full.copy()
    _df_for_quality[churn_col] = y_full.values

    data_quality_warnings = _run_data_quality_checks(
        _df_for_quality, churn_col, cfg
    )

    if cfg.data_quality.deduplicate:
        n_before_dedup = len(X_full)
        dedup_mask = ~_df_for_quality.duplicated(keep="first")
        X_full = X_full.loc[dedup_mask]
        y_full = y_full.loc[dedup_mask]
        n_dropped = n_before_dedup - len(X_full)
        if n_dropped > 0:
            _log(
                f"Deduplication: removed {n_dropped} exact duplicate rows "
                f"({n_dropped/n_before_dedup:.1%} of dataset). "
                f"{len(X_full)} rows remain."
            )
        else:
            _log("Deduplication: no duplicate rows found.")

    del _df_for_quality  # free memory

    # ------------------------------------------------------------------ #
    # Step 3: Train/test split — FIRST, before any fitting
    # When temporal_split_enabled and a datetime column exists, sort by date
    # and take the last test_size% chronologically (no future data leakage).
    # Otherwise, use stratified random split.
    # ------------------------------------------------------------------ #
    if cfg.preprocessing.temporal_split_enabled:
        datetime_col_for_split = _detect_datetime_column_for_split(profile)
    else:
        datetime_col_for_split = None

    if datetime_col_for_split is not None:
        _log(
            f"Temporal split on '{datetime_col_for_split}' "
            f"(chronological, last {cfg.preprocessing.test_size:.0%} as test)..."
        )
        X_train_raw, X_test_raw, y_train, y_test = _temporal_train_test_split(
            X_full, y_full,
            datetime_col_for_split,
            cfg.preprocessing.test_size,
        )
    else:
        _log("Splitting data 80/20 (stratified)...")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_full, y_full,
            test_size=cfg.preprocessing.test_size,
            stratify=y_full,
            random_state=cfg.preprocessing.random_state,
        )

    y_train_np = y_train.values
    y_test_np = y_test.values

    _log(
        f"Train: {len(X_train_raw):,} rows ({y_train_np.mean():.1%} churn) | "
        f"Test: {len(X_test_raw):,} rows ({y_test_np.mean():.1%} churn)"
    )

    # ------------------------------------------------------------------ #
    # Step 3b: Calibration holdout split
    # Split a portion of training data for calibration BEFORE any fitting.
    # This data is never seen by any model during training.
    # cv="prefit" calibration (C5 fix) uses this holdout.
    # ------------------------------------------------------------------ #
    from sklearn.model_selection import train_test_split as _cal_split
    X_train_raw, X_cal_raw, y_train_np, y_cal_np = _cal_split(
        X_train_raw, y_train_np,
        test_size=cfg.preprocessing.calibration_size,
        stratify=y_train_np,
        random_state=cfg.preprocessing.random_state,
    )
    _log(
        f"Calibration holdout: {len(y_cal_np)} samples "
        f"({cfg.preprocessing.calibration_size:.0%} of train) reserved"
    )

    # ------------------------------------------------------------------ #
    # Step 4: Feature engineering (fit on train only)
    # ------------------------------------------------------------------ #
    _log("Engineering features (missing flags + interaction ratios)...")
    fe = AutoFeatureEngineer(cfg=cfg)
    X_train_fe = fe.fit_transform(X_train_raw)
    X_test_fe = fe.transform(X_test_raw)

    # ------------------------------------------------------------------ #
    # Step 5: Universal preprocessing (fit on train only)
    # ------------------------------------------------------------------ #
    _log("Preprocessing features (encoding, imputation)...")
    prep_tree = UniversalPreprocessor(
        scale_numeric=False,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        reference_date=cfg.preprocessing.reference_date,
        target_encoder_smoothing=cfg.target_encoder.smoothing,
        target_encoder_min_samples_leaf=cfg.target_encoder.min_samples_leaf,
    )
    prep_nn = UniversalPreprocessor(
        scale_numeric=True,
        max_onehot_cardinality=cfg.intelligence.max_onehot_cardinality,
        id_unique_threshold=cfg.intelligence.id_unique_threshold,
        high_missing_threshold=cfg.intelligence.high_missing_threshold,
        reference_date=cfg.preprocessing.reference_date,
        target_encoder_smoothing=cfg.target_encoder.smoothing,
        target_encoder_min_samples_leaf=cfg.target_encoder.min_samples_leaf,
    )

    X_train = prep_tree.fit_transform(X_train_fe, y_train_np)
    X_test = prep_tree.transform(X_test_fe)
    X_train_nn = prep_nn.fit_transform(X_train_fe, y_train_np)
    X_test_nn = prep_nn.transform(X_test_fe)

    feature_names = prep_tree.get_feature_names_out()

    _log(f"Features: {len(feature_names)} (after encoding)")

    # ------------------------------------------------------------------ #
    # Step 6: Feature selection (remove noise)
    # ------------------------------------------------------------------ #
    _log("Removing noise features...")
    selector = FeatureSelector(
        variance_threshold=cfg.feature_selection.variance_threshold,
        correlation_threshold=cfg.feature_selection.correlation_threshold,
        random_state=cfg.preprocessing.random_state,
        correlation_sample_size=cfg.feature_selection.correlation_sample_size,
    )
    X_train = selector.fit_transform(X_train)
    X_test = selector.transform(X_test)
    feature_names = selector.filter_names(feature_names)

    # Transform calibration holdout through fitted pipeline (no refitting)
    X_cal_fe = fe.transform(X_cal_raw)
    X_cal    = prep_tree.transform(X_cal_fe)
    X_cal    = selector.transform(X_cal)
    _log(f"Calibration holdout preprocessed: {X_cal.shape[0]} rows x {X_cal.shape[1]} cols")

    _log(f"Features after selection: {len(feature_names)}")

    # ------------------------------------------------------------------ #
    # Step 6b: Early stopping validation split (H1 fix)
    # Small internal split for XGBoost/LightGBM early stopping signal.
    # This data is separate from calibration holdout and test set.
    # Models see X_es_train during training; X_es_val signals convergence.
    # ------------------------------------------------------------------ #
    from sklearn.model_selection import train_test_split as _es_split
    X_es_train, X_es_val, y_es_train, y_es_val = _es_split(
        X_train, y_train_np,
        test_size=0.10,
        stratify=y_train_np,
        random_state=cfg.preprocessing.random_state,
    )
    _log(
        f"Early stopping split: {len(y_es_train)} train / {len(y_es_val)} val "
        f"(10% of X_train reserved for convergence detection)"
    )

    # ------------------------------------------------------------------ #
    # Step 7: Train all 6 individual models (parallel)
    # ------------------------------------------------------------------ #
    _log("Training 6 models in parallel...")
    base_models = build_all_models(cfg, y_train_np)

    def _train_one(name: str, model):
        if name == "neural_network":
            # NN is ImbPipeline([SMOTE, MLPClassifier]) — trained on unscaled X_train
            return name, train_model(model, X_train, y_train_np, name)
        elif name in ("xgboost", "lightgbm"):
            return name, train_model(
                model, X_es_train, y_es_train, name,
                eval_set=(X_es_val, y_es_val),
            )
        else:
            return name, train_model(model, X_train, y_train_np, name)

    results = joblib.Parallel(n_jobs=-1, prefer="threads")(
        joblib.delayed(_train_one)(name, model)
        for name, model in base_models.items()
    )
    trained: dict = dict(results)

    for name, model in trained.items():
        save_model(model, name, cfg, session_dir=session_dir)

    # ------------------------------------------------------------------ #
    # Step 8: Hyperparameter tuning (unless quick_mode)
    # ------------------------------------------------------------------ #
    if not quick_mode:
        n_rows = len(X_train)

        _log(f"Tuning XGBoost ({_adaptive_trials(n_rows, cfg.models.optuna_trials)} Optuna trials)...")
        best_xgb_params = tune_xgboost(X_train, y_train_np, cfg)
        xgb_tuned_raw = build_tuned_xgboost(best_xgb_params)
        xgb_tuned_raw = train_model(
            xgb_tuned_raw, X_es_train, y_es_train, "xgboost_tuned",
            eval_set=(X_es_val, y_es_val),
        )
        trained["xgboost_tuned"] = xgb_tuned_raw
        save_model(xgb_tuned_raw, "xgboost_tuned", cfg, session_dir=session_dir)

        _log(f"Tuning LightGBM ({_adaptive_trials(n_rows, cfg.lightgbm.optuna_trials)} Optuna trials)...")
        best_lgbm_params = tune_lightgbm(X_train, y_train_np, cfg)
        lgbm_tuned_raw = build_tuned_lightgbm(best_lgbm_params)
        lgbm_tuned_raw = train_model(
            lgbm_tuned_raw, X_es_train, y_es_train, "lightgbm_tuned",
            eval_set=(X_es_val, y_es_val),
        )
        trained["lightgbm_tuned"] = lgbm_tuned_raw
        save_model(lgbm_tuned_raw, "lightgbm_tuned", cfg, session_dir=session_dir)

        _log(f"Tuning CatBoost ({_adaptive_trials(n_rows, cfg.catboost.optuna_trials)} Optuna trials)...")
        best_cb_params = tune_catboost(X_train, y_train_np, cfg)
        cb_tuned_raw = build_tuned_catboost(best_cb_params)
        cb_tuned_raw = train_model(cb_tuned_raw, X_train, y_train_np, "catboost_tuned")
        trained["catboost_tuned"] = cb_tuned_raw
        save_model(cb_tuned_raw, "catboost_tuned", cfg, session_dir=session_dir)
    else:
        xgb_tuned_raw = trained["xgboost"]
        cb_tuned_raw = trained["catboost"]

    # ------------------------------------------------------------------ #
    # Step 9: Stacked ensemble
    # ------------------------------------------------------------------ #
    if quick_mode:
        # Quick mode — use internal default model copies, XGB meta-learner
        _log("Training stacked ensemble (6 default models + SMOTE -> XGB meta)...")
        stack = build_stacked_ensemble(
            cfg,
            y_train_np,
            base_estimators=None,
            meta_learner=cfg.models.meta_learner_quick,
        )
    else:
        # Deep mode — build stack from tuned gradient boosters + diverse defaults.
        # LR, RF, NN use default versions (architectural diversity from different
        # algorithm families). LGBM, XGB, CB use Optuna-tuned versions.
        # LR meta-learner chosen because tuned base models are correlated —
        # simpler meta generalizes better when base models converge.
        _log("Training stacked ensemble (3 tuned + 3 default models + SMOTE -> LR meta)...")
        deep_base_estimators = [
            ("lr",   trained["logistic_regression"]),
            ("rf",   trained["random_forest"]),
            ("nn",   trained["neural_network"]),
            ("lgbm", trained["lightgbm_tuned"]),
            ("xgb",  trained["xgboost_tuned"]),
            ("cb",   trained["catboost_tuned"]),
        ]
        stack = build_stacked_ensemble(
            cfg,
            y_train_np,
            base_estimators=deep_base_estimators,
            meta_learner=cfg.models.meta_learner_deep,
        )
    stack = train_model(stack, X_train, y_train_np, "stacked_ensemble")
    trained["stacked_ensemble"] = stack
    save_model(stack, "stacked_ensemble", cfg, session_dir=session_dir)

    # ------------------------------------------------------------------ #
    # Step 9b: Compute OOF threshold on training data (C1 fix)
    # Find F1-optimal threshold via cross-validation on X_train only.
    # This threshold is applied at test evaluation time — never fit on test.
    # ------------------------------------------------------------------ #
    _log("Computing OOF threshold (training data only)...")
    from src.models.evaluator import compute_oof_threshold
    # Use the best individual tree model for OOF threshold computation
    _oof_candidate = "xgboost_tuned" if not quick_mode else "xgboost"
    if _oof_candidate not in trained:
        _oof_candidate = "xgboost"
    oof_threshold = compute_oof_threshold(
        trained[_oof_candidate], X_train, y_train_np, cfg
    )
    _log(f"OOF threshold: {oof_threshold:.4f}")

    # ------------------------------------------------------------------ #
    # Step 10: SHAP on best individual tree model (before calibration)
    # ------------------------------------------------------------------ #
    _log("Computing SHAP values...")
    # Pick the best individual tree model for SHAP
    shap_candidate_names = (
        ["xgboost_tuned", "catboost_tuned"] if not quick_mode
        else ["xgboost", "catboost"]
    )
    # Quick evaluation to pick best individual tree model for SHAP
    best_shap_model_name = shap_candidate_names[0]
    best_shap_auc = 0.0
    for name in shap_candidate_names:
        if name not in trained:
            continue
        try:
            from sklearn.metrics import roc_auc_score
            X_te = X_test
            prob = trained[name].predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_test_np, prob)
            if auc > best_shap_auc:
                best_shap_auc = auc
                best_shap_model_name = name
        except Exception:
            continue

    shap_model = trained[best_shap_model_name]
    shap_analyzer = ShapAnalyzer(shap_model, feature_names)

    # Stratified SHAP sampling when test set exceeds shap_sample_size.
    # Global importance is stable with a representative sample; computing
    # full SHAP on >5000 rows is slow and adds no accuracy on tree models.
    shap_sample_size = cfg.explainability.shap_sample_size
    if len(X_test) > shap_sample_size:
        from sklearn.model_selection import train_test_split as _shap_split
        X_shap, _, y_shap, _ = _shap_split(
            X_test, y_test_np,
            train_size=shap_sample_size,
            stratify=y_test_np,
            random_state=cfg.preprocessing.random_state,
        )
        _log(f"SHAP sample: {shap_sample_size:,} rows (stratified from {len(X_test):,})")
    else:
        X_shap = X_test

    shap_analyzer.fit(X_shap)
    shap_summary = shap_analyzer.summary_dict()

    with open(session_dir / "shap_summary.json", "w") as f:
        json.dump(shap_summary, f, indent=2)
    np.save(session_dir / "shap_values.npy", shap_analyzer.shap_values)
    with open(session_dir / "shap_feature_names.json", "w") as f:
        json.dump(feature_names, f)

    # ------------------------------------------------------------------ #
    # Step 11b: Evaluate all models on raw (uncalibrated) probabilities.
    # Evaluation MUST precede calibration so that best_model_name can be
    # identified from AUC rankings. AUC is invariant to any monotone
    # probability transformation, so ranking on raw scores is valid.
    # ------------------------------------------------------------------ #
    _log("Evaluating all models...")
    eval_results: dict = {}

    for name, model in trained.items():
        X_te = X_test
        try:
            y_prob = model.predict_proba(X_te)[:, 1]
            metrics = evaluate_model(
                name, y_test_np, y_prob, cfg,
                oof_threshold=oof_threshold,
            )
            eval_results[name] = metrics
        except Exception as exc:
            logger.warning(f"Evaluation failed for {name}: {exc}")

    # ------------------------------------------------------------------ #
    # Step 11c: Calibrate the actual best model (C1 fix).
    # Old code hardcoded calibration to XGBoost regardless of which model
    # won — the deployed model was always uncalibrated (the real winner).
    # Fix: identify best model from rankings, then calibrate it.
    # Also write xgboost_calibrated for dashboard backward compatibility.
    # ------------------------------------------------------------------ #
    comparison_df = compare_models(eval_results)
    best_model_name = comparison_df.iloc[0]["model_name"]
    _log(f"Calibrating best model: {best_model_name} (cv=prefit on calibration holdout)...")
    calibrated_best_model = calibrate_model(trained[best_model_name], X_cal, y_cal_np, cfg)
    calibrated_best_model_name = f"{best_model_name}_calibrated"
    trained[calibrated_best_model_name] = calibrated_best_model
    save_model(calibrated_best_model, calibrated_best_model_name, cfg, session_dir=session_dir)

    # Backward compat: always write xgboost_calibrated so dashboard model lists are stable
    _xgb_raw_for_cal = trained.get("xgboost_tuned", trained.get("xgboost"))
    xgb_calibrated = calibrate_model(_xgb_raw_for_cal, X_cal, y_cal_np, cfg)
    trained["xgboost_calibrated"] = xgb_calibrated
    save_model(xgb_calibrated, "xgboost_calibrated", cfg, session_dir=session_dir)

    # ------------------------------------------------------------------ #
    # Step 11d: Post-evaluation leakage and quality heuristics (C3 fix)
    # Run after Step 11c so best_model_name is available.
    # All checks are non-blocking — wrapped in try/except.
    # ------------------------------------------------------------------ #
    try:
        best_auc_pre_warn = eval_results[best_model_name]["roc_auc"]
        dq_cfg = cfg.data_quality

        if best_auc_pre_warn >= dq_cfg.leakage_auc_threshold:
            leakage_warning = (
                f"SUSPICIOUS AUC: Best model AUC={best_auc_pre_warn:.4f} is at or "
                f"above the leakage threshold ({dq_cfg.leakage_auc_threshold}). "
                f"This may indicate data leakage — a feature that encodes the "
                f"target variable directly or indirectly. "
                f"Inspect SHAP values and top-ranked features carefully."
            )
            logger.warning(leakage_warning)
            data_quality_warnings.append(leakage_warning)

        # Feature-target correlation check on training data
        import pandas as _pd_dq
        X_train_df = _pd_dq.DataFrame(X_train, columns=feature_names)
        y_series = _pd_dq.Series(y_train_np)
        for feat in feature_names:
            try:
                corr = abs(float(X_train_df[feat].corr(y_series)))
                if corr >= dq_cfg.leakage_correlation_threshold:
                    corr_warning = (
                        f"HIGH FEATURE CORRELATION: Feature '{feat}' has "
                        f"abs(correlation)={corr:.3f} with the target label "
                        f"(threshold={dq_cfg.leakage_correlation_threshold}). "
                        f"This feature may be a direct or near-direct proxy "
                        f"for churn — verify it is legitimately available at "
                        f"prediction time."
                    )
                    logger.warning(corr_warning)
                    data_quality_warnings.append(corr_warning)
            except Exception:
                pass
        del X_train_df, y_series
    except Exception:
        pass  # Never block pipeline for quality checks

    # ------------------------------------------------------------------ #
    # Step 13: Save all outputs to session directory
    # ------------------------------------------------------------------ #
    _log("Saving all results...")

    # Evaluation report JSON
    serialisable_report: dict = {}
    for name, m in eval_results.items():
        serialisable_report[name] = {
            k: v for k, v in m.items()
            if not isinstance(v, (dict, list, np.ndarray))
        }
        serialisable_report[name]["retention_roi"] = m.get("retention_roi", {})

    with open(session_dir / "evaluation_report.json", "w") as f:
        json.dump(serialisable_report, f, indent=2)

    # Model comparison CSV (comparison_df already computed in Step 11c)
    comparison_df.to_csv(session_dir / "model_comparison.csv", index=False)

    # ROC and PR curves
    roc_curves_data: dict = {}
    for name, model in trained.items():
        X_te = X_test
        try:
            y_prob = model.predict_proba(X_te)[:, 1]
            fpr, tpr, _ = _sk_roc(y_test_np, y_prob)
            prec, rec, _ = _sk_pr(y_test_np, y_prob)
            roc_curves_data[name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "precision": prec.tolist(),
                "recall": rec.tolist(),
            }
        except Exception as exc:
            logger.warning(f"Curve data failed for {name}: {exc}")

    with open(session_dir / "roc_curves.json", "w") as f:
        json.dump(roc_curves_data, f)

    # Best model predictions on test set using calibrated best model (C1 fix)
    # calibrated_best_model and best_model_name already set in Step 11c
    X_best_te = X_test

    # Use OOF-derived threshold — never fit on test set (C1 fix)
    best_threshold = oof_threshold
    customer_ids = X_test_raw.index.astype(str).tolist()
    predictions_df = predict_batch(
        calibrated_best_model, X_best_te, cfg,
        threshold=best_threshold,
        customer_ids=customer_ids,
    )
    predictions_df["actual_churn"] = y_test_np
    predictions_df.to_csv(session_dir / "test_predictions.csv", index=False)

    # Pipeline meta
    best_auc = eval_results[best_model_name]["roc_auc"]
    meta = {
        "best_model": best_model_name,
        "best_model_calibrated": calibrated_best_model_name,
        "oof_threshold": best_threshold,          # H5: canonical key
        "threshold": best_threshold,              # backward compat — same value
        "threshold_method": f"oof_{getattr(cfg.models, 'threshold_method', 'cost_optimal')}",
        "best_auc": best_auc,
        "churn_col": churn_col,
        "id_col": id_col,
        "n_features": len(feature_names),
        "n_train": len(X_train_raw),
        "n_test": len(X_test_raw),
        "churn_rate": churn_rate,
        "quick_mode": quick_mode,
        "session_dir": str(session_dir),
        "data_quality_warnings": data_quality_warnings,  # C3, H2, H3
    }
    with open(session_dir / "pipeline_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Fitted preprocessors bundle
    prep_bundle = {
        "feature_engineer": fe,
        "preprocessor_tree": prep_tree,
        "preprocessor_nn": prep_nn,
        "selector": selector,
        "feature_names": feature_names,
    }
    joblib.dump(prep_bundle, session_dir / "preprocessors.joblib")

    # Save dataset hash for cache lookup on future runs
    if data_path is not None and not save_as_demo:
        try:
            (session_dir / "dataset_hash.txt").write_text(_dataset_hash(str(data_path)))
        except Exception:
            pass  # Non-critical — caching just won't work for this session

    # ------------------------------------------------------------------ #
    # Optional stability check — re-train best model on multiple seeds
    # ------------------------------------------------------------------ #
    stability_results: dict | None = None
    if compute_stability:
        from sklearn.metrics import roc_auc_score as _roc_auc
        seeds = list(cfg.models.stability_check_seeds)
        _log(f"Stability check: re-training {best_model_name} on {len(seeds)} extra seeds {seeds}...")
        X_all = np.vstack([X_train, X_test])
        y_all = np.concatenate([y_train_np, y_test_np])
        seed_aucs: list[float] = [best_auc]  # seed-42 result already computed
        for seed in seeds:
            try:
                Xtr, Xte, ytr, yte = train_test_split(
                    X_all, y_all,
                    test_size=cfg.preprocessing.test_size,
                    stratify=y_all,
                    random_state=seed,
                )
                clone_m = clone_best_model_for_stability(best_model)
                clone_m.fit(Xtr, ytr)
                auc = float(_roc_auc(yte, clone_m.predict_proba(Xte)[:, 1]))
                seed_aucs.append(auc)
                _log(f"  seed={seed}: AUC={auc:.4f}")
            except Exception as exc:
                logger.warning(f"Stability seed={seed} failed: {exc}")
        stability_results = {
            "seeds": [cfg.preprocessing.random_state] + seeds,
            "aucs": seed_aucs,
            "mean_auc": float(np.mean(seed_aucs)),
            "std_auc": float(np.std(seed_aucs)),
            "min_auc": float(np.min(seed_aucs)),
            "max_auc": float(np.max(seed_aucs)),
        }
        _log(
            f"Stability: mean={stability_results['mean_auc']:.4f} "
            f"± {stability_results['std_auc']:.4f} "
            f"[{stability_results['min_auc']:.4f}, {stability_results['max_auc']:.4f}]"
        )
        # Persist stability results alongside other session artifacts
        with open(session_dir / "stability_results.json", "w") as f:
            json.dump(stability_results, f, indent=2)

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    _log("=" * 50)
    _log(f"PIPELINE COMPLETE — Best model: {best_model_name}")
    _log(
        f"ROC-AUC: {best_auc:.4f} | "
        f"KS: {eval_results[best_model_name]['ks_statistic']:.1f} | "
        f"F1: {eval_results[best_model_name]['f1_score']:.4f}"
    )
    _log(f"Session saved to: {session_dir}")

    # ------------------------------------------------------------------ #
    # Register this run in the model versioning registry (M7 fix)
    # Placed after the stability check (if any) and the final summary
    # log, so a registered entry always reflects the fully completed run.
    # Every completed run is registered. The first version for a given
    # dataset is auto-activated; subsequent versions require explicit
    # promotion via the dashboard or promote_version().
    # ------------------------------------------------------------------ #
    if cfg.registry.enabled and cfg.registry.auto_register:
        try:
            from src.models.registry import register_model
            register_model(session_dir, cfg, root=root)
        except Exception as exc:
            logger.warning(f"Model registry registration failed (non-critical): {exc}")

    result = {
        "session_dir": session_dir,
        "eval_results": eval_results,
        "best_model": best_model_name,
        "best_auc": best_auc,
        "profile": profile,
        "comparison_df": comparison_df,
    }
    if stability_results is not None:
        result["stability"] = stability_results
    return result


if __name__ == "__main__":
    result = run_pipeline()
    print(f"\nBest model: {result['best_model']} — AUC: {result['best_auc']:.4f}")
    print(f"Results saved to: {result['session_dir']}")
