# System Architecture

**Customer Churn Prediction System**
*Technical Design and Methodology*

---

## Overview

This document describes the technical architecture of the Customer Churn Prediction System. The system is designed to work universally across customer datasets — not for a single domain or schema. Every design decision follows two invariants:

1. **Zero leakage** — all transformers, thresholds, and statistics are derived exclusively from training data and applied to test/production data without any reverse flow.
2. **Zero hardcoding** — every threshold, path, column name, and hyperparameter lives in `config/config.yaml`. Source files contain logic only.

---

## Data Flow

```
User uploads CSV  (or selects IBM Telco demo)
          │
          ▼
   src/data/loader.py
   Universal CSV ingestion
   (auto-detects encoding, separator, header)
          │
          ▼
   src/data/validator.py
   Quality checks: schema, minimum rows, critical column presence
          │
          ▼
   src/intelligence/dataset_profiler.py
   Classifies every column into one of 10 types
          │
          ▼
   src/intelligence/churn_detector.py
   Identifies target column and ID columns automatically
          │
          ▼
   pipeline.py — Step 2b
   Data quality checks: deduplication, label noise detection
          │
     80/20 stratified split (test set locked away)
          │
   ┌──────┴──────────────────────────────────┐
   │ TRAINING SET (80%)                      │ TEST SET (20%)
   │                                         │   — locked until Step 11
   │ 15% calibration holdout split           │
   │  → X_cal, y_cal                         │
   │                                         │
   │ 10% early-stopping split                │
   │  → X_es_val (XGB, LightGBM only)        │
   │                                         │
   │ src/preprocessing/feature_engineer.py   │
   │ src/preprocessing/universal_preprocessor│
   │    .fit() on training set               │
   │    .transform() training set            │
   │                                         │
   │ src/preprocessing/feature_selector.py   │
   │    removes low-variance + correlated    │
   │                                         │
   │ src/models/trainer.py                   │
   │    6 models trained in parallel         │
   │    SMOTE inside each OOF fold           │
   │    stacked ensemble (OOF → meta)        │
   │    [deep mode: Optuna tuning first]     │
   │                                         │
   │ src/models/evaluator.py                 │
   │    compute_oof_threshold()              │
   │    cost-optimal threshold on OOF data   │
   │                                         │
   └──────┬──────────────────────────────────┘
          │
          ▼
   src/explainability/shap_analyzer.py
   SHAP computed on raw best model (pre-calibration)
          │
          ▼
   src/models/evaluator.py  (Step 11b)
   evaluate_model() called on TEST SET for all models
   → uses oof_threshold for revenue metrics consistency
          │
          ▼
   src/models/predictor.py  (Step 11c)
   calibrate_model() — IsotonicRegression on X_cal
   → monotone probability transformation
          │
          ▼
   src/models/predictor.py  (Step 13)
   predict_batch() on test set
   → churn probabilities, risk tiers, recommendations
          │
          ▼
   Session artifacts saved to data/sessions/{timestamp}/
   Model registry updated (src/models/registry.py)
          │
          ▼
   Dashboard reads artifacts → 5-tab interactive display
```

---

## Layer 1 — Dataset Intelligence

### Column Classification (`src/intelligence/dataset_profiler.py`)

Every column is independently classified before any preprocessing. Classification order matters and is designed to handle edge cases:

1. **Constant check** — a column with one unique value is dropped immediately
2. **High-missing check** — columns with >90% missing values are dropped
3. **Name-hint fast-path** — exact lowercase match against `id_column_hints` in config → classified as `id` regardless of dtype (catches `customerid` stored as int64)
4. **Float dtype** — always classified as `numeric` (floats cannot be sequential identifiers)
5. **Integer dtype branch**:
   - 2 unique values → `binary_numeric`
   - ≤ max_onehot_cardinality unique values → `categorical_low`
   - col_min > 1 AND col_max/col_min > 1000 → `numeric` (financial integers: 500..2,000,000)
   - High uniqueness → `id` (sequential row keys)
   - Else → `numeric`
6. **Object/string dtype**: numeric coerce attempt → datetime parse → string ID check → low/high cardinality categorical

### Churn Detection (`src/intelligence/churn_detector.py`)

The target column is found without any manual configuration:
- Name-hint matching (`churn`, `churned`, `attrition`, `left`, `cancel`, etc.)
- Binary check (only two distinct values)
- Positive rate check (5–60% — excludes near-constant columns)
- Value-hint matching (`yes`/`no`, `true`/`false`, `1`/`0`, `churned`/`stayed`)

---

## Layer 2 — Universal Preprocessing

### `src/preprocessing/universal_preprocessor.py`

A single `UniversalPreprocessor` class handles all column types through sklearn-compatible `fit()` / `transform()` methods. **`fit()` is called once on training data only.**

| Column Type | Transformation |
|---|---|
| `binary_text` | Custom 0/1 map (`yes`→1, `true`→1, etc.) |
| `categorical_low` | OneHotEncoder (sparse=False, handle_unknown='ignore') |
| `categorical_high` | TargetEncoder (smoothing=10.0, min_samples_leaf=20) |
| `numeric` | SimpleImputer(median) + optional RobustScaler |
| `datetime` | 7 features: `days_since`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `quarter`, `is_weekend` |
| `id` | Dropped |
| `constant` / `high_missing` | Dropped |

**Datetime handling notes:**
- `days_since` uses a fixed reference date (`2000-01-01` by default) so the value is stationary across train and production scoring
- Month and day-of-week are cyclic (sin/cos) to prevent the December→January and Sunday→Monday boundary discontinuities a raw integer would cause

**TargetEncoder regularization:**
- `smoothing=10.0` regularizes rare categories toward the global mean until ~20+ samples are observed
- Prevents a category seen once from getting an extreme encoded value

---

## Layer 3 — Feature Engineering and Selection

### Feature Engineering (`src/preprocessing/feature_engineer.py`)

`AutoFeatureEngineer` creates domain-agnostic ratio features when numeric columns matching spend, tenure, activity, and support hints are detected:

| Ratio Feature | Signal |
|---|---|
| `spend_col__spend_per_tenure` | Price sensitivity relative to relationship length |
| `activity_col__activity_per_tenure` | Engagement decay — low engagement long-term customer is high risk |
| `support_col__support_rate` | Frustration intensity — frequent support contact per tenure unit |

Missing-flag columns (`__was_missing`) are also added here for any feature with >5% missing values.

Hints (column name substrings) are configured in `config.yaml` under `feature_engineering`, so the same class works across domains without code changes.

### Feature Selection (`src/preprocessing/feature_selector.py`)

Two passes of noise removal after preprocessing:

1. **Near-constant removal** — features with variance < 0.001 (configurable) carry no signal and inflate model dimensionality
2. **Correlation removal** — when two features have Pearson |r| > 0.90, the one with lower variance is dropped; this reduces redundant features in SHAP and improves interpretability

---

## Layer 4 — Model Training

### Six Base Models (`src/models/trainer.py`)

All six models are trained in parallel using `joblib.Parallel(prefer="threads")`.

| Model | Imbalance Strategy | Notes |
|---|---|---|
| Logistic Regression | `class_weight='balanced'` | L2, liblinear solver |
| Random Forest | `class_weight='balanced'` | 200 trees |
| Neural Network (MLP) | SMOTE (`ImbPipeline`) | 300 iterations, sklearn MLPClassifier |
| LightGBM | `is_unbalance=True` | Early stopping on 10% val split |
| XGBoost | Dynamic `scale_pos_weight` | Early stopping on 10% val split |
| CatBoost | `auto_class_weights='Balanced'` | Internal overfitting detector |

SMOTE for Neural Network (and inside OOF stacking folds) is applied using `imblearn.pipeline.Pipeline`, so resampling happens inside each training fold only — never on the full training set.

### Stacked Ensemble

The stacked ensemble uses out-of-fold (OOF) predictions as meta-features:

1. Split training data into 5 folds
2. For each fold: train all 6 models on 4 folds, predict on the held-out fold
3. Stack the 6 OOF probability vectors → 6-column meta-feature matrix
4. Train a meta-learner (XGBoost in quick mode, Logistic Regression in deep mode) on this matrix
5. Final prediction: trained meta-learner applied to base-model predictions on test set

This ensures the meta-learner is trained on predictions that did not see the target labels — a clean stacking protocol with no leakage.

### Hyperparameter Tuning (`src/models/tuner.py`)

Deep mode runs Optuna studies for XGBoost, LightGBM, and CatBoost before building the ensemble.

- **Sampler**: TPESampler (Tree-structured Parzen Estimator)
- **Pruner**: MedianPruner — unpromising trials are abandoned after each cross-validation fold, saving significant time
- **Trial count**: adaptive by dataset size

| Dataset Size | Trials per Model |
|---|---|
| < 1,500 rows | 100 |
| 1,500–2,500 rows | linear interpolation |
| 2,500–18,000 rows | 200 |
| 18,000–22,000 rows | linear interpolation |
| > 22,000 rows | 150 |

Deep mode stack uses the three tuned models (XGB, LightGBM, CatBoost) plus three default-parameter models (LR, RF, NN) to maintain architectural diversity.

### Calibration

The winning model (best AUC on test set) is calibrated using `IsotonicRegression` on the 15% calibration holdout set (withheld from all training). This converts raw model scores into well-calibrated probability estimates — e.g., customers scored at 0.70 should churn ~70% of the time.

Calibration is applied after SHAP computation. SHAP values reflect the raw model's feature attributions; calibration is a monotone post-processing step that does not change feature rankings.

---

## Layer 5 — SHAP Explainability

### `src/explainability/shap_analyzer.py`

Uses `shap.TreeExplainer` on the raw (pre-calibration) best model.

**Global importance:** Mean absolute SHAP value across all test-set customers, ranked descending. Displayed as a horizontal bar chart.

**Per-customer waterfall:** SHAP values for one customer relative to the model's base rate. Positive values (red) push toward churn; negative values (teal) push away from churn. The five largest-magnitude values are shown.

**SHAP sampling:** For very large test sets (> `shap_sample_size` rows, configurable), a stratified sample is taken before SHAP computation. This keeps compute time bounded while preserving the churn/non-churn ratio.

---

## Layer 6 — Retention Intelligence

### Risk Tiers (`src/models/predictor.py`)

Calibrated probabilities are mapped to four tiers using configurable thresholds:

| Tier | Default Probability Range |
|---|---|
| Low | 0.00 – 0.25 |
| Medium | 0.25 – 0.50 |
| High | 0.50 – 0.75 |
| Critical | 0.75 – 1.00 |

### Retention Recommendations

The `_rec()` function in `dashboard/app.py` maps a customer's highest-impact SHAP feature name to a plain-language retention action. This uses keyword matching on the feature name:

```
"contract" / "subscription" → offer longer-term plan incentive
"charge" / "price" / "cost" → offer loyalty discount
"security" / "protection" → offer security bundle
"support" / "service" / "help" → offer support upgrade
"tenure" / "months" → assign dedicated onboarding agent
```

### Business Metrics (`src/models/evaluator.py`)

**Revenue at Risk:** Sum of monthly CLV for all true-positive churners (those the model correctly flags). Quantifies what is financially recoverable through intervention.

**Retention ROI:** Net revenue saved after accounting for campaign costs.
```
ROI = Σ(TP × success_rate × clv_months × avg_monthly_value)
    − Σ(FP × campaign_cost_fraction × avg_monthly_value)
```

Both `clv_months` and `campaign_cost_fraction` are config parameters, allowing the business metrics to be tuned to any industry's economics.

---

## Threshold Selection

### Cost-Optimal OOF Threshold

The operating threshold (the probability above which a customer is classified as "will churn") is derived from a cost model on out-of-fold training predictions — never from the test set.

The threshold minimises total business cost:
```
Total cost = FN_count × clv_months × avg_monthly_value
           + FP_count × campaign_cost_fraction × avg_monthly_value
```

At IBM Telco's economics (CLV = 12 months, campaign fraction = 0.5), a missed churner costs approximately 24× more than a false positive. This drives the threshold lower than an F1-optimised threshold would — it is more cost-effective to contact customers who turn out not to be churning than to miss a real churner.

A safety guard logs a warning if the OOF-flagged rate exceeds 80% or falls below 2% — indicating a degenerate threshold that should be reviewed.

---

## Data Quality Checks

Performed before the train/test split (`pipeline.py` Step 2b):

| Check | What it detects |
|---|---|
| Duplicate rows | Identical rows (all columns). Removed with `keep='first'` to prevent the same customer appearing in both train and test sets. |
| Label noise | Groups of customers with identical features but conflicting churn labels — a genuine data quality issue. Logged as a warning; not removed. |
| Leakage — suspicious AUC | Best-model AUC ≥ 0.97 after evaluation suggests a feature perfectly correlated with the target. |
| Leakage — feature-target correlation | Any feature with Pearson \|r\| ≥ 0.80 against the target. |
| Leakage — missingness asymmetry | A feature with >5% missing overall and >40% asymmetry between churners and non-churners (missingness pattern predicts the target). |

---

## Model Registry (`src/models/registry.py`)

A lightweight JSON registry at `data/registry/model_registry.json` tracks every training run.

- Each run is registered under a dataset key (`"demo"` for the built-in demo; an MD5 hash of the uploaded CSV for user sessions)
- The first version per dataset key is auto-promoted as active
- Subsequent versions are registered but require explicit promotion
- Registry failures (disk full, corrupt JSON) are caught and logged as warnings — they never propagate to the ML result

---

## Session Management

Each pipeline run produces a self-contained session directory at `data/sessions/{timestamp}/`:

| Artifact | Contents |
|---|---|
| `pipeline_meta.json` | AUC, threshold, method, model name, n_rows, n_features |
| `evaluation_report.json` | Full metrics for all models (keyed by model name) |
| `model_comparison.csv` | Model ranking table |
| `test_predictions.csv` | Customer-level probabilities, tiers, risk flags |
| `roc_curves.json` | ROC data for dashboard charts |
| `shap_summary.json` | Global SHAP importances |
| `shap_values.npy` | Per-customer SHAP arrays |
| `shap_feature_names.json` | Feature name list (maps SHAP array columns) |
| `preprocessors.joblib` | Fitted preprocessing pipeline (for scoring new customers) |
| `models/*.joblib` | Saved model files |
| `dataset_hash.txt` | MD5 hash of input CSV (enables cache hit on re-upload) |

The session hash enables **instant results on re-upload**: if the same CSV is uploaded again, the existing session is returned immediately without retraining.
