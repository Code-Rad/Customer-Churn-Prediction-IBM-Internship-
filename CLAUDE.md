# Customer Churn Prediction System — IBM Internship Project
## CLAUDE.md — Full Context, Plan & Progress Tracker

> Read this entire file before doing anything. This is the single source of truth for the project.
> Last updated: 2026-06-27

---

## WHO IS THE USER

- B.Tech Computer Science Engineering student, AIML specialization, UPES
- Studied Deep Learning, AIML, and core CS subjects across multiple semesters
- Doing IBM Innovation Center for Education internship via Phemesoft (2026)
- Treat at practitioner level — no hand-holding on basic ML/DL concepts
- Laptop: Intel i7-12700H (20 threads), 8GB RAM, **NO GPU** (RTX 3050 Ti is dead/Error status)
- Python 3.14.3 installed. Only numpy installed so far — full ML stack not yet installed.

---

## THE PROJECT

**Project:** #23, AIML Category — Customer Churn Prediction System
**IBM Brief:** Analyze customer purchase frequency, engagement metrics, support interaction history, and subscription behavior to identify individuals at high risk of discontinuing a service. Use data analytics, visualization, and classification models. Dashboards help marketing and CRM teams.

**Goal:** Build a real, production-quality, genuinely useful Customer Churn Prediction System. Not a demo. Not a notebook. A real deployable tool with highest achievable accuracy.

---

## HARD RULES — NEVER VIOLATE THESE

### Rule 1 — Self-Verify Always
After every implementation step, fully run, check, observe, and verify everything independently first. If any error, bug, gap, unexpected behavior, or issue is found — fix it, re-verify. Only ask the user to check after full self-verification passes with zero outstanding issues. Never say "try running this and see."

### Rule 2 — Zero Hardcoding
Nothing hardcoded anywhere. Every file path, column name, hyperparameter, threshold, sector label, model setting lives in `config/config.yaml`. If a value changes, only `config.yaml` is touched — not source files. Design intelligently for adaptability from the start.

---

## FINALIZED DECISIONS

| Decision | Choice | Reason |
|---|---|---|
| Sector | Telecom (single sector) | Maximum depth → highest accuracy |
| Dataset | IBM Telco Customer Churn | 7,043 rows, 21 cols, IBM-published |
| Primary model | XGBoost + Optuna | Best on tabular data, 91-93% AUC |
| Stacked ensemble | XGBoost + LightGBM → LR meta | 93-95% AUC target |
| Deep learning | Neural Network MLP (100 epochs) | AIML depth, comparison model |
| Imbalance | Per-model native strategy | scale_pos_weight / class_weight |
| Explainability | SHAP TreeExplainer (XGBoost) | Fast, exact, full dataset |
| Dashboard | Streamlit, 6 pages | Including new customer scoring |
| Architecture | Config-driven, sklearn Pipeline | Zero leakage, fully modular |
| Future sectors | Config swap only | New dataset + 3 config lines |

---

## TECHNICAL ARCHITECTURE

### Project Folder Structure
```
C:\IBM Internship\
├── CLAUDE.md                        ← THIS FILE
├── config/
│   └── config.yaml                  ← Single source of truth
├── data/
│   ├── raw/                         ← Original CSV, never modified
│   ├── processed/                   ← Cleaned + engineered features
│   └── models/                      ← Saved models + metadata JSON
├── src/
│   ├── data/
│   │   ├── loader.py                ← CSV loading + schema validation
│   │   ├── validator.py             ← Data quality checks
│   │   └── preprocessor.py         ← Cleaning, encoding (train-fit only)
│   ├── features/
│   │   └── engineer.py             ← 10 engineered features
│   ├── models/
│   │   ├── trainer.py              ← Trains all 5 + stacked ensemble
│   │   ├── evaluator.py            ← 12 metrics + curves
│   │   ├── tuner.py                ← Optuna 150 trials
│   │   └── predictor.py            ← Load model → predict new data
│   ├── explainability/
│   │   └── shap_analyzer.py        ← Global + local SHAP (XGBoost only)
│   └── utils/
│       ├── config.py               ← Loads + validates config.yaml
│       └── logger.py               ← Consistent logging
├── dashboard/
│   ├── app.py                      ← Streamlit entry point
│   └── pages/
│       ├── 1_executive.py          ← KPIs, revenue at risk, model headline
│       ├── 2_customers.py          ← Risk table, filter, per-customer SHAP
│       ├── 3_model_comparison.py   ← ROC curves, all 5 models compared
│       ├── 4_explainability.py     ← Global SHAP, beeswarm, PDP
│       ├── 5_retention.py          ← Playbook, segment analysis, ROI calc
│       └── 6_score_new.py          ← Upload CSV → get predictions → download
├── notebooks/
│   └── eda.ipynb                   ← Exploratory analysis
├── tests/
│   └── test_pipeline.py            ← Smoke tests per module
├── docs/
│   └── specs/
│       └── 2026-06-27-churn-design.md  ← Formal design spec
├── requirements.txt                ← Pinned exact versions
└── README.md
```

### config.yaml Structure
```yaml
dataset:
  path: "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
  target_column: "Churn"
  customer_id_column: "customerID"
  sector: "telecom"

preprocessing:
  test_size: 0.20
  random_state: 42
  handle_missing: "domain_impute"

features:
  drop_columns: ["customerID"]
  engineer_features: true
  categorical_encoding: "onehot"

models:
  primary: "xgboost"
  train_all: true
  cv_folds: 5
  optuna_trials: 150
  metric: "roc_auc"

thresholds:
  low_risk: 0.25
  medium_risk: 0.50
  high_risk: 0.75

neural_network:
  hidden_layer_sizes: [64, 32]
  alpha: 0.001
  max_iter: 100
  n_iter_no_change: 10
  learning_rate_init: 0.001

business:
  avg_customer_monthly_value: 65.0
  currency: "USD"
  retention_success_rate: 0.35
```

---

## MODEL STACK

| # | Model | Type | Epochs/Trees | Expected AUC | Role |
|---|---|---|---|---|---|
| 1 | Logistic Regression | Classical ML | — | ~79% | Baseline |
| 2 | Random Forest | Ensemble | 500 trees | ~84% | Ensemble baseline |
| 3 | Neural Network MLP | Deep Learning | 100 epochs | ~85% | AIML depth proof |
| 4 | LightGBM | Gradient Boosting | 500 trees | ~88% | Fast boosting |
| 5 | XGBoost + Optuna | Gradient Boosting | 100-1000 trees | ~91-93% | Primary model |
| 6 | Stacked Ensemble | XGB+LGBM → LR | OOF stacking | ~93-95% | Final best model |

### Neural Network Architecture
```
Input (31 features) → Dense(64, ReLU) → BatchNorm → Dropout(0.3)
                    → Dense(32, ReLU) → BatchNorm → Dropout(0.2)
                    → Dense(1, Sigmoid)
Optimizer: Adam(lr=0.001), Loss: BinaryCrossentropy
EarlyStopping: patience=10 on val_loss
```

### Class Imbalance Strategy (per model)
```
Logistic Regression  → class_weight='balanced'
Random Forest        → class_weight='balanced'
Neural Network       → class_weight='balanced'
LightGBM             → is_unbalance=True
XGBoost              → scale_pos_weight=2.77 (73.5/26.5)
Stacked Ensemble     → inherits from base models
```

---

## FEATURE ENGINEERING (10 Features)

All statistics (medians etc.) computed on TRAINING data only — stored in fitted pipeline.

```python
1. charge_per_tenure      = MonthlyCharges / (tenure + 1)
2. avg_monthly_spend      = TotalCharges / (tenure + 1)
3. total_services         = count of all active add-on services (0-7)
4. service_adoption       = total_services / 7.0
5. contract_risk          = {MonthToMonth:1.0, OneYear:0.4, TwoYear:0.0}
6. risky_payment          = 1 if PaperlessBilling=Yes AND PaymentMethod=ElectronicCheck
7. senior_unsupported     = 1 if SeniorCitizen=1 AND TechSupport=No
8. new_high_value         = 1 if tenure<12 AND MonthlyCharges>train_median
9. fiber_no_security      = 1 if InternetService=FiberOptic AND OnlineSecurity=No
10. tenure_tier           = {0-12:'New', 13-36:'Developing', 37+:'Loyal'}
```

---

## EVALUATION METRICS (12 Total)

```
ML Metrics:
  ROC-AUC, Average Precision (PR-AUC), F1-Score, Precision,
  Recall, MCC (Matthews Correlation Coefficient),
  KS Statistic (industry standard for telecom), Brier Score,
  Calibration Curve

Business Metrics:
  Revenue at Risk, Retention ROI estimate,
  Lift Curve, Cumulative Gains Curve
```

**Target performance:**
- Stacked Ensemble AUC: 93–95%
- KS Statistic: 45–55
- F1 (churn class): 0.78–0.83

---

## CRITICAL TECHNICAL DECISIONS (Gaps Already Audited)

1. **Split first** — train/test split happens BEFORE any preprocessing fitting
2. **Zero data leakage** — sklearn Pipeline fit on train only, SMOTE inside CV folds
3. **Feature leakage** — train-set statistics only used in feature engineering
4. **Per-model scaling** — RobustScaler for Neural Network only (trees don't need it)
5. **Neural Network** — sklearn MLPClassifier (no PyTorch/Keras dependency, Python 3.14 safe)
6. **OOF Stacking** — StackingClassifier handles out-of-fold correctly, no leakage
7. **SHAP before calibration** — SHAP computed on raw XGBoost BEFORE CalibratedClassifierCV wrapper
8. **Optuna no early stopping in CV** — CV-based objective only; early stopping on final model train
9. **Dual threshold** — F1-optimal AND business-cost-optimal, both in config
10. **Probability calibration** — CalibratedClassifierCV isotonic, applied AFTER SHAP
11. **Reproducibility** — all random seeds from config.random_state=42
12. **Model versioning** — timestamped saves + metadata JSON
13. **KS Statistic** — included (telecom industry standard)

---

## DASHBOARD — 6 PAGES

| Page | Name | Key Content |
|---|---|---|
| 1 | Executive Summary | Churn rate, revenue at risk, model AUC, risk tier donut |
| 2 | Customer Risk Table | Sortable/filterable list, per-customer SHAP drill-down |
| 3 | Model Comparison | ROC curves (all 5), metrics table, confusion matrices |
| 4 | SHAP Explainability | Global importance, beeswarm, partial dependence plots |
| 5 | Retention Playbook | Actions per tier, segment analysis, ROI calculator |
| 6 | Score New Customers | Upload CSV → predictions → download results |

---

## RISK TIER SYSTEM

```
0–25%   → Low Risk      → No action
25–50%  → Medium Risk   → Add to watchlist
50–75%  → High Risk     → Proactive outreach + loyalty offer
75–100% → Critical Risk → Immediate retention call
```
All thresholds configurable in config.yaml.

---

## PYTHON PACKAGES NEEDED (not yet installed)

```
pandas, numpy, scikit-learn, xgboost, lightgbm,
imbalanced-learn, optuna, shap, streamlit, plotly,
joblib, seaborn, matplotlib, torch (for MLP option)
```
Python 3.14 compatibility: verify each package on install. Pin working versions in requirements.txt.

---

## DATASET

**IBM Telco Customer Churn**
- Source: Kaggle — https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Rows: 7,043 | Columns: 21 | Churn rate: ~26.5%
- Known issues: TotalCharges is string type with 11 blank rows → impute as tenure × MonthlyCharges
- Status: NOT YET DOWNLOADED — needs to go in `data/raw/`

---

## CURRENT STATUS

```
[x] Project chosen: Customer Churn Prediction System (#23 AIML)
[x] Approach decided: Single sector (Telecom), modular architecture
[x] Full plan brainstormed and finalized
[x] Deep meta-audit completed — 10 gaps found and fixed
[x] All decisions locked
[x] Design spec document written (docs/specs/2026-06-27-churn-design.md)
[x] Implementation plan written
[x] Python ML packages installed
[x] Dataset downloaded
[x] Project folder structure created
[x] config.yaml created
[x] src/ modules built (loader, validator, preprocessor, engineer, trainer, tuner, evaluator, shap_analyzer, predictor, pipeline)
[x] Models trained and evaluated — best ROC-AUC: 0.8477 (xgboost_tuned), KS: 53.4, Brier: 0.1348 (calibrated)
[x] Dashboard built — 6-page Streamlit dashboard with Plotly
[x] 43/43 tests passing, zero warnings
[ ] Final polish: EDA notebook, README update
```

---

## HOW TO CONTINUE IN A NEW SESSION

1. Read this entire CLAUDE.md first
2. Check the Current Status checklist above — find the first unchecked item
3. Continue from there — do not re-discuss decisions already made
4. All decisions are final. Do not re-brainstorm or second-guess.
5. Apply Rule 1 (self-verify) and Rule 2 (zero hardcoding) to every action
6. Check `docs/specs/` for the design spec if it exists
7. Check `data/models/` for any saved model metadata

---

## ADAPTING TO A NEW SECTOR IN THE FUTURE

To use this system for banking, SaaS, or any other sector:
1. Drop new dataset CSV into `data/raw/`
2. Update 3 values in `config/config.yaml`:
   - `dataset.path`
   - `dataset.target_column`
   - `dataset.sector`
3. Run pipeline — everything adapts automatically
4. Write sector-specific feature engineering in `src/features/engineer.py` under the sector config key
