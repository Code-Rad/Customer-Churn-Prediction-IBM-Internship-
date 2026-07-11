# Customer Churn Prediction System

**IBM Innovation Center for Education — Internship Project · AIML Track**
*UPES × Phemesoft, 2026*

---

A production-grade, domain-agnostic Customer Churn Prediction System. Upload **any** customer dataset — telecom, banking, SaaS, retail — and the system automatically detects your churn column, trains and tunes seven machine learning models, explains every prediction using SHAP, and surfaces personalized retention recommendations through a five-tab interactive dashboard.

Built entirely in Python with no GPU dependency.

---

## Table of Contents

1. [Features](#features)
2. [Quick Start](#quick-start)
3. [Dashboard](#dashboard)
4. [Model Results](#model-results)
5. [System Architecture](#system-architecture)
6. [Project Structure](#project-structure)
7. [Configuration](#configuration)
8. [Running Tests](#running-tests)
9. [Using Your Own Dataset](#using-your-own-dataset)
10. [Tech Stack](#tech-stack)
11. [Documentation](#documentation)

---

## Features

| Capability | Details |
|---|---|
| **Universal CSV ingestion** | Any domain, any column names, any encoding or separator |
| **Auto-detection** | Churn column, ID columns, and feature types found automatically |
| **7 ML models** | Logistic Regression, Random Forest, MLP Neural Network, LightGBM, XGBoost, CatBoost, Stacked Ensemble |
| **Hyperparameter tuning** | Adaptive Optuna search for XGBoost, LightGBM, and CatBoost |
| **Class imbalance** | SMOTE applied inside each cross-validation fold — no data leakage |
| **SHAP explainability** | Global feature importance + per-customer waterfall charts |
| **Personalized recommendations** | Retention action mapped to each customer's top SHAP driver |
| **Cost-optimal thresholding** | Threshold derived from business cost model (CLV vs. campaign cost), not arbitrary F1 |
| **Calibrated probabilities** | Best model calibrated with isotonic regression for reliable probability outputs |
| **Data quality checks** | Duplicate detection, label-noise detection, leakage detection |
| **Two-mode demo** | Instant IBM Telco demo (pre-computed) or live training on any uploaded CSV |
| **Model registry** | JSON-based versioning — track every run, compare AUC, promote best versions |

---

## Quick Start

### Prerequisites

- Python 3.10 or higher
- No GPU required

### 1. Clone the repository

```bash
git clone https://github.com/Code-Rad/Customer-Churn-Prediction-IBM-Internship-.git
cd Customer-Churn-Prediction-IBM-Internship-
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard opens at `http://localhost:8501`.

The repository includes pre-computed IBM Telco demo results (`data/demo/`), so the dashboard is **immediately usable** — click **Try Demo** in the Analyse tab to see the full system output without waiting for training.

> **Note on two model files:** `random_forest_best.joblib` (46 MB) and `stacked_ensemble_best.joblib` (52 MB) are excluded from the repository due to GitHub's file-size limits. All other models and all dashboard data are included. To regenerate these two files locally, run the pipeline once (Step 4 below).

### 4. (Optional) Regenerate all model artifacts

To produce a full local build including the large model files (~5 minutes):

```bash
python -c "from src.pipeline import run_pipeline; run_pipeline(quick_mode=True, save_as_demo=True)"
```

For the highest-accuracy deep-mode build (~12–25 minutes):

```bash
python -c "from src.pipeline import run_pipeline; run_pipeline(quick_mode=False, save_as_demo=True)"
```

### 5. (Optional) Run the pipeline on any CSV

```python
from src.pipeline import run_pipeline

result = run_pipeline(data_path="your_data.csv", quick_mode=True)
print(result["best_model"], result["best_auc"])
```

---

## Dashboard

The dashboard is a single-page five-tab application (`dashboard/app.py`).

### Tab 1 — Dashboard
Executive summary for the active session: best-model KPI cards (AUC, KS Statistic, F1, Revenue at Risk), a churn risk donut chart, a model performance bar chart, and a quick-action customer table sorted by churn probability.

### Tab 2 — Customers
Full filterable and sortable customer risk table with tier badges. Click any row to expand a SHAP waterfall chart showing the five factors most responsible for that customer's churn probability, plus a personalized retention recommendation.

### Tab 3 — Segments
K-means clustering of the customer base into behavioural segments. Each segment shows its churn rate, headcount, and top distinguishing features — useful for campaign targeting without individual-level selection.

### Tab 4 — Models
Technical performance view for all seven models: ROC curves, Precision-Recall curves, a full metrics table (AUC, F1, KS, MCC, Brier Score, Revenue at Risk, Retention ROI), and a radar-chart comparison.

### Tab 5 — Analyse
The full training workflow:
```
Upload CSV  →  Auto-detected profile  →  Quick or Deep mode
→  Live training progress with per-model AUC updates
→  KPI metrics  →  Risk distribution histogram
→  Customer risk table  →  Click row → SHAP waterfall + recommendation
→  Global SHAP importance  →  AI Retention Priorities
→  Retention playbook by tier  →  Stability report
→  Download predictions CSV  →  Score new customers
```

---

## Model Results

Results on the IBM Telco dataset (7,043 customers, 26.5% churn rate). Deep mode with full Optuna tuning.

| Model | AUC | F1 | KS Stat | Notes |
|---|---|---|---|---|
| Logistic Regression | 0.8136 | 0.598 | 47.6 | Baseline, class-balanced |
| Random Forest | 0.8235 | 0.618 | 51.1 | 200 trees, class-balanced |
| Neural Network (MLP) | 0.8388 | 0.628 | 52.4 | sklearn, SMOTE, 300 iter |
| LightGBM | 0.8138 | 0.606 | 48.5 | Optuna-tuned, is_unbalance |
| XGBoost | 0.7974 | 0.585 | 45.3 | Optuna-tuned, early stopping |
| CatBoost | 0.8341 | 0.624 | 52.5 | Optuna-tuned, auto_class_weights |
| **CatBoost (tuned, deep)** | **0.8442** | **0.633** | **53.2** | **Best single model** |
| Stacked Ensemble | 0.8410 | 0.627 | 53.1 | All 6 → XGBoost meta-learner |

All metrics are honest: evaluated on a held-out test set using a threshold derived from out-of-fold cross-validation on training data only. No test-set information leaked into threshold selection.

---

## System Architecture

The system is structured as six sequential layers.

```
Any CSV  (any domain · any columns · any encoding)
    │
    ▼
┌──────────────────────────────────────────────────┐
│  Layer 1 — Dataset Intelligence                   │
│  dataset_profiler.py  classifies every column:   │
│    constant · high_missing · id · numeric        │
│    binary_numeric · binary_text                  │
│    categorical_low (≤15) · categorical_high      │
│    datetime · text                               │
│  churn_detector.py  finds the target column      │
│    and ID columns automatically                  │
└────────────────────────┬─────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│  Layer 2 — Universal Preprocessing               │
│  universal_preprocessor.py                       │
│  • Binary text      → 0/1 map                   │
│  • Categorical ≤15  → OneHotEncoder              │
│  • Categorical >15  → TargetEncoder (smoothed)   │
│  • Numeric          → median impute, RobustScaler│
│  • Datetime         → 7 cyclic features          │
│  All transformers fitted on TRAINING DATA ONLY   │
└────────────────────────┬─────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│  Layer 3 — Feature Engineering & Selection       │
│  feature_engineer.py   domain-agnostic ratios:  │
│    spend_per_tenure · activity_per_tenure        │
│    support_rate · missing flags                  │
│  feature_selector.py   removes noise:           │
│    near-constant (variance < 0.001)              │
│    highly correlated (|r| > 0.90)               │
└────────────────────────┬─────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│  Layer 4 — Model Training (parallel)             │
│  6 base models trained simultaneously            │
│  SMOTE inside each OOF cross-validation fold     │
│  Deep mode: Optuna tuning (XGB, LGBM, CatBoost) │
│  Stacked ensemble: OOF predictions → XGB meta   │
│  Early stopping: XGBoost and LightGBM            │
│  Calibration: IsotonicRegression on holdout set  │
└────────────────────────┬─────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│  Layer 5 — SHAP Explainability                   │
│  shap_analyzer.py                                │
│  • Global: top 10 churn drivers (bar chart)      │
│  • Per-customer: waterfall chart                 │
│  • Protective vs. risk factors labelled          │
└────────────────────────┬─────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────┐
│  Layer 6 — Retention Intelligence                │
│  predictor.py + dashboard                        │
│  • Risk tier assignment (Low / Medium /          │
│    High / Critical)                              │
│  • Personalized action per customer              │
│  • Tier-level retention playbook                 │
│  • Business ROI: Revenue at Risk, Retention ROI  │
└──────────────────────────────────────────────────┘
```

For a detailed technical description of each layer, see [docs/architecture.md](docs/architecture.md).

---

## Project Structure

```
Customer Churn Prediction System/
│
├── config/
│   └── config.yaml                    ← Single source of truth for all settings
│
├── data/
│   ├── raw/                           ← Source CSV (never modified)
│   ├── demo/                          ← Pre-computed IBM Telco artifacts (instant demo)
│   │   ├── models/                    ← 8 saved .joblib model files
│   │   ├── evaluation_report.json     ← Full metrics for all models
│   │   ├── model_comparison.csv       ← Side-by-side model ranking
│   │   ├── pipeline_meta.json         ← Run metadata (AUC, threshold, method)
│   │   ├── roc_curves.json            ← ROC data for all models
│   │   ├── shap_summary.json          ← Global SHAP feature importances
│   │   ├── shap_values.npy            ← Per-customer SHAP arrays
│   │   └── test_predictions.csv       ← Customer-level predictions + risk tiers
│   └── sessions/                      ← Per-upload user sessions
│
├── src/
│   ├── intelligence/
│   │   ├── dataset_profiler.py        ← Column type classification
│   │   └── churn_detector.py         ← Target + ID column auto-detection
│   │
│   ├── data/
│   │   ├── loader.py                  ← Universal CSV loader (any encoding)
│   │   └── validator.py              ← Data quality and schema checks
│   │
│   ├── preprocessing/
│   │   ├── universal_preprocessor.py  ← Handles every column type
│   │   ├── feature_engineer.py       ← Domain-agnostic interaction features
│   │   └── feature_selector.py       ← Variance + correlation filtering
│   │
│   ├── models/
│   │   ├── trainer.py                ← 6 base models + stacked ensemble
│   │   ├── tuner.py                  ← Optuna hyperparameter search
│   │   ├── evaluator.py              ← 12 metrics + business KPIs
│   │   ├── predictor.py              ← Risk tiers + probability calibration
│   │   └── registry.py               ← JSON model versioning registry
│   │
│   ├── explainability/
│   │   └── shap_analyzer.py          ← TreeExplainer (global + local)
│   │
│   ├── utils/
│   │   ├── config.py                 ← YAML config loader + validator
│   │   └── logger.py                 ← Consistent logging setup
│   │
│   └── pipeline.py                   ← End-to-end orchestrator
│
├── dashboard/
│   ├── app.py                        ← Streamlit entry point (5-tab app)
│   ├── data_loader.py                ← Session-aware artifact loader
│   ├── styles.py                     ← Design system (colors, charts, CSS)
│   └── pages/
│       ├── _1_analyse.py             ← Redirect stub → Analyse tab in app.py
│       └── _2_model_performance.py   ← Redirect stub → Models tab in app.py
│
├── notebooks/
│   └── eda.ipynb                     ← Exploratory data analysis (7 sections)
│
├── tests/
│   └── test_pipeline.py              ← 160 tests, all passing
│
├── docs/
│   ├── architecture.md               ← Technical design and methodology
│   └── configuration.md              ← Config reference for all parameters
│
└── requirements.txt                   ← All pinned dependencies
```

---

## Configuration

All system parameters live in `config/config.yaml`. Nothing is hardcoded in source files. To change any setting — model hyperparameters, thresholds, business cost assumptions, file paths — edit only `config.yaml`.

Key sections:

| Section | What it controls |
|---|---|
| `paths` | Data directories, demo output, session storage |
| `dataset` | Optional manual target column override |
| `preprocessing` | Random state, test split, calibration size |
| `models` | Quick/deep mode trial counts, threshold method |
| `thresholds` | Risk tier probability boundaries |
| `business` | CLV months, campaign cost fraction, retention success rates |
| `intelligence` | ID column hints, column classification thresholds |
| `explainability` | SHAP sample size cap |
| `feature_engineering` | Interaction feature column detection hints |

Full parameter reference: [docs/configuration.md](docs/configuration.md)

---

## Running Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

Expected output: **160 passed** in approximately 45–90 seconds.

The test suite covers:
- Data loading and validation
- Column profiling and churn detection
- Universal preprocessing (all column types)
- Feature engineering and selection
- All 6 model training paths
- Stacked ensemble (quick and deep mode)
- Optuna hyperparameter tuning
- Evaluation metrics and business KPIs
- Probability calibration
- SHAP computation
- Model registry operations
- Full end-to-end pipeline

---

## Using Your Own Dataset

The system requires no configuration for most datasets. Simply upload your CSV on the **Analyse** tab.

**Requirements:**
- CSV format (comma or semicolon separated)
- A binary column representing customer churn (any of: `churn`, `churned`, `attrition`, `left`, `cancel`, `cancelled`, `dropout`, `exit`, `lapsed`, `defect`)
- At least 200 rows recommended

**For non-standard column names**, set the target manually in `config.yaml`:
```yaml
dataset:
  target_column: "YourChurnColumnName"
```

**Supported column types** (auto-detected, no manual mapping needed):
- Numeric (int or float)
- Binary text (Yes/No, True/False, 1/0)
- Categorical — low cardinality (OneHot encoded)
- Categorical — high cardinality (Target encoded with regularization)
- Datetime (decomposed to cyclic day/month/quarter features)
- ID columns (excluded automatically)

---

## Risk Tier System

Every customer is assigned a risk tier based on their predicted churn probability.

| Tier | Probability Range | Recommended Action |
|---|---|---|
| Low | 0–25% | Monitor; no active intervention |
| Medium | 25–50% | Add to retention watchlist |
| High | 50–75% | Proactive outreach + loyalty offer |
| Critical | 75–100% | Immediate priority retention call |

Tier boundaries are configurable in `config.yaml` under `thresholds`.

---

## Personalized Retention Recommendations

Each customer receives a recommended action derived from their highest-impact SHAP feature.

| Top SHAP Driver | Recommended Retention Action |
|---|---|
| Month-to-month contract | Offer incentive to upgrade to an annual plan |
| High monthly charges | Offer loyalty discount or a lower-tier plan |
| No online security service | Offer complimentary security add-on bundle |
| No tech support service | Offer a free tech support upgrade |
| Short customer tenure | Assign a dedicated onboarding agent |
| Fiber optic + no protection | Offer a bundled fiber + protection package |
| Electronic billing only | Offer paperless billing reward or auto-pay discount |

---

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.14 |
| ML models | scikit-learn, XGBoost 2.x, LightGBM, CatBoost |
| Hyperparameter tuning | Optuna (TPESampler + MedianPruner) |
| Class imbalance | imbalanced-learn (SMOTE-NC inside CV folds) |
| Categorical encoding | category_encoders (TargetEncoder with regularization) |
| Explainability | SHAP (TreeExplainer) |
| Dashboard | Streamlit, Plotly |
| Data processing | pandas, NumPy, SciPy |
| Testing | pytest (160 tests) |
| Configuration | PyYAML |

---

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Layer-by-layer technical design, ML methodology, evaluation framework, data flow |
| [docs/configuration.md](docs/configuration.md) | Full reference for every parameter in `config/config.yaml` |
| [notebooks/eda.ipynb](notebooks/eda.ipynb) | Exploratory data analysis on the IBM Telco dataset — distributions, correlations, business insights |

---

## Dataset

**IBM Telco Customer Churn** (used for the built-in demo)
- Source: IBM Sample Data Sets
- Rows: 7,043 customers | Columns: 21 | Churn rate: 26.5%
- Located at: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The system is dataset-agnostic. The IBM Telco dataset is used for demonstration only.
