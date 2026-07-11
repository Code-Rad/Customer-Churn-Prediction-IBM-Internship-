# Configuration Reference

**Customer Churn Prediction System**
*All parameters in `config/config.yaml`*

---

Every setting in the system lives here. No values are hardcoded in source files. To change behaviour, edit `config/config.yaml` — no source code changes are needed.

---

## paths

File and directory locations relative to the project root.

| Key | Default | Description |
|---|---|---|
| `data_dir` | `data` | Root data directory |
| `raw_data` | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Default input CSV for demo |
| `demo_dir` | `data/demo` | Pre-computed IBM Telco demo artifacts |
| `sessions_dir` | `data/sessions` | Per-upload user session directories |
| `registry` | `data/registry` | Model versioning registry directory |

---

## dataset

Manual overrides for target column detection (optional — auto-detection works for most datasets).

| Key | Default | Description |
|---|---|---|
| `target_column` | `null` | Set to a column name to skip auto-detection |
| `id_column` | `null` | Set to a column name to skip ID auto-detection |

---

## preprocessing

Controls the train/test split and preprocessing behaviour.

| Key | Default | Description |
|---|---|---|
| `test_size` | `0.2` | Fraction of data held out as test set |
| `random_state` | `42` | Global random seed for reproducibility |
| `calibration_size` | `0.15` | Fraction of training data held out for probability calibration |
| `reference_date` | `"2000-01-01"` | Fixed origin for `days_since` datetime feature — stationary across train and scoring |
| `temporal_split_enabled` | `false` | When `true` and a datetime column exists, uses chronological split (most recent rows as test) instead of random stratified split |

---

## models

Controls model training, tuning, and threshold selection.

| Key | Default | Description |
|---|---|---|
| `quick_mode` | `true` | `true` = no Optuna tuning (~3–5 min); `false` = full tuning (~12–25 min) |
| `optuna_trials` | `200` | Optuna trials per model in deep mode (adaptive — see architecture.md) |
| `meta_learner_quick` | `"xgboost"` | Meta-learner for stacked ensemble in quick mode |
| `meta_learner_deep` | `"logistic_regression"` | Meta-learner for stacked ensemble in deep mode |
| `threshold_method` | `"cost_optimal"` | OOF threshold method: `"cost_optimal"` (minimise business cost) or `"f1_optimal"` (maximise F1) |
| `pruning_enabled` | `true` | Enable Optuna MedianPruner for early trial termination |
| `pruning_warmup_steps` | `2` | Number of CV folds before pruning can activate |
| `stability_check_seeds` | `[123, 456, 789]` | Seeds used when `compute_stability=True` is passed to `run_pipeline()` |

---

## lightgbm

LightGBM-specific parameters.

| Key | Default | Description |
|---|---|---|
| `n_estimators` | `500` | Number of boosting rounds |
| `optuna_trials` | `150` | Optuna trials for LightGBM (often needs fewer than XGB/CatBoost) |

---

## neural_network

MLP Neural Network parameters.

| Key | Default | Description |
|---|---|---|
| `max_iter` | `300` | Maximum training iterations |

---

## thresholds

Probability boundaries for the four risk tiers. All values are calibrated churn probabilities (0–1).

| Key | Default | Description |
|---|---|---|
| `critical` | `0.75` | Probability above which a customer is Critical |
| `high` | `0.50` | Probability above which a customer is High risk |
| `medium` | `0.25` | Probability above which a customer is Medium risk |
| `low` | `0.0` | Floor (all customers below `medium` are Low) |

---

## business

Business economics used for cost-optimal thresholding and ROI computation.

| Key | Default | Description |
|---|---|---|
| `clv_months` | `12` | Customer lifetime value in months — a lost churner costs this many months of their average monthly spend |
| `campaign_cost_fraction` | `0.5` | Retention campaign cost as a fraction of one month's average spend — outreach cost per false positive |
| `retention_success_rate` | `0.35` | Flat retention success rate (used when tier-specific rates are not configured) |
| `retention_success_rate_by_tier.Critical` | `0.25` | Probability of retaining a Critical-tier customer who is contacted |
| `retention_success_rate_by_tier.High` | `0.35` | Probability of retaining a High-tier customer who is contacted |
| `retention_success_rate_by_tier.Medium` | `0.45` | Probability of retaining a Medium-tier customer who is contacted |
| `retention_success_rate_by_tier.Low` | `0.55` | Probability of retaining a Low-tier customer who is contacted |

**Note on retention success rates by tier:** Critical customers have the lowest retention rate because they are furthest along the churn journey — harder to win back. Low-tier customers are easiest to retain because they are not yet strongly committed to leaving.

**ROI formula:**
```
Revenue Saved = Σ_tier [ TP_tier × success_rate_tier × clv_months × avg_monthly_value ]
Campaign Cost = Σ_tier [ FP_tier × campaign_cost_fraction × avg_monthly_value ]
Net ROI       = Revenue Saved − Campaign Cost
```

---

## intelligence

Controls column classification in `dataset_profiler.py`.

| Key | Default | Description |
|---|---|---|
| `id_column_hints` | `[id, customerid, userid, ...]` | Exact lowercase column names to always classify as ID columns and drop |
| `id_range_magnitude_threshold` | `1000.0` | For integer columns: if col_min > 1 AND col_max/col_min > this value, classify as numeric (not ID). Catches financial integers like account balances or annual spend. |
| `max_onehot_cardinality` | `15` | Integer columns with ≤ this many unique values become `categorical_low` (OneHot encoded). Above this becomes `categorical_high` (TargetEncoder). |
| `missing_threshold` | `0.90` | Columns with > this fraction of missing values are dropped |
| `numeric_coerce_threshold` | `0.90` | If > this fraction of a string column can be coerced to numeric, treat it as numeric |

---

## feature_selection

Controls `feature_selector.py` noise-removal thresholds.

| Key | Default | Description |
|---|---|---|
| `variance_threshold` | `0.001` | Features with variance below this are dropped as near-constant |
| `correlation_threshold` | `0.90` | When two features have Pearson \|r\| above this, the lower-variance one is dropped |
| `correlation_sample_size` | `5000` | Maximum rows used to compute the correlation matrix (for speed on large datasets) |

---

## feature_engineering

Controls `feature_engineer.py` interaction feature creation.

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Set `false` to skip interaction feature creation |
| `tenure_min_value` | `0.1` | Floor applied to tenure column before division (prevents zero-division in ratio features) |
| `spend_hints` | `[charge, spend, revenue, ...]` | Substrings to match against numeric column names for the "spend" role |
| `tenure_hints` | `[tenure, months, age, duration, ...]` | Substrings to match for the "tenure" (relationship length) role |
| `activity_hints` | `[usage, calls, visits, sessions, ...]` | Substrings to match for the "activity" (engagement) role |
| `support_hints` | `[support, ticket, complaint, issue, ...]` | Substrings to match for the "support contact" role |

Only numeric-dtype columns are eligible for hint matching. The first matching column per role wins — list more specific hints first.

---

## explainability

Controls SHAP computation.

| Key | Default | Description |
|---|---|---|
| `shap_sample_size` | `5000` | Maximum test-set rows for SHAP computation. If the test set exceeds this, a stratified sample is used. IBM Telco's 1,409-row test set is always below this limit. |

---

## data_quality

Controls automated data quality checks run before the train/test split.

| Key | Default | Description |
|---|---|---|
| `deduplicate` | `true` | Remove exact duplicate rows before splitting |
| `dedup_warn_threshold` | `0.05` | Log a HIGH DUPLICATION warning if the duplicate fraction exceeds 5% |
| `leakage_auc_threshold` | `0.97` | Log a leakage warning if the best model's AUC reaches this level |
| `leakage_correlation_threshold` | `0.80` | Log a warning for any feature with \|r\| ≥ this value against the target |
| `missingness_asymmetry_threshold` | `0.40` | Log a warning when a feature has >5% missing overall and its missingness rate differs by > this fraction between churners and non-churners |

---

## registry

Controls the model versioning registry.

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Set `false` to disable the registry entirely |
| `path` | `data/registry` | Directory for the registry JSON file |
| `filename` | `model_registry.json` | Registry filename |
| `auto_register` | `true` | Automatically register each completed pipeline run |
| `promotion_auc_margin` | `0.005` | Minimum AUC improvement (0.5 pp) for a new version to be recommended for promotion over the current active version |

---

## Target Column Detection Hints

The churn detector (`src/intelligence/churn_detector.py`) searches for these names (case-insensitive, partial match) when `dataset.target_column` is not set:

```
churn, churned, attrition, left, cancel, cancelled, canceled,
dropout, exit, lapsed, defect, stopped, inactive, departed
```

Positive value hints (mapped to label 1):
```
yes, true, 1, churned, left, cancelled, exited, inactive, stopped
```

Negative value hints (mapped to label 0):
```
no, false, 0, active, retained, stayed, current, existing
```

---

## Changing Settings

All changes require only editing `config/config.yaml`. After changing any value, restart the dashboard or re-run the pipeline for the change to take effect. No Python files need to be modified.

Example: adjusting the business cost model for a SaaS company with a 24-month average contract length:

```yaml
business:
  clv_months: 24          # 2-year contract value at risk
  campaign_cost_fraction: 0.3   # cheaper digital outreach
```
