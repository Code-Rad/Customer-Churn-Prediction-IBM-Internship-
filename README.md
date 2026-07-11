# Customer Churn Prediction System

**IBM Innovation Center for Education — Internship Project #23 (AIML)**
*UPES × Phemesoft, 2026*

A production-quality, universal Customer Churn Prediction System that works with **any customer dataset** — not just IBM Telco. Upload any CSV, and the system auto-detects your churn column, trains 6 state-of-the-art models, explains every prediction with SHAP, and delivers personalized retention recommendations through an interactive dashboard.

---

## What It Does

| Capability | Details |
|---|---|
| **Universal CSV support** | Any domain — telecom, banking, SaaS, retail. Any columns. Any encoding. |
| **Auto-detection** | Finds churn column, ID column, and column types automatically |
| **6 ML models** | LR, Random Forest, Neural Network, LightGBM, XGBoost, CatBoost |
| **Stacked ensemble** | All 6 models + SMOTE inside OOF folds → XGBoost meta-learner |
| **Optuna tuning** | Adaptive hyperparameter search (XGB, LightGBM, CatBoost) |
| **SHAP explainability** | Global feature importance + per-customer waterfall charts |
| **Personalized recommendations** | Retention action per customer based on their top SHAP drivers |
| **2-mode demo** | Instant IBM Telco demo OR train on your own CSV (3-25 min) |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

Click **Try Demo** to see instant results on the IBM Telco dataset.
To use your own data, upload any customer CSV on the Analyse page.

### 3. (Optional) Run the pipeline directly
```python
from src.pipeline import run_pipeline

# Quick mode — ~3-5 min, good accuracy
result = run_pipeline(data_path="your_data.csv", quick_mode=True)

# Deep mode — ~15-25 min, highest accuracy (full Optuna)
result = run_pipeline(data_path="your_data.csv", quick_mode=False)

print(result["best_model"], result["best_auc"])
```

---

## Dashboard — 2 Pages

### Page 1: Analyse (the product)
```
Upload CSV  →  Auto-detected profile  →  Mode selector  →  Live training progress
→  KPI metrics  →  Risk distribution  →  Customer risk table (click for SHAP)
→  Global SHAP importance  →  Retention playbook  →  Download predictions
```

### Page 2: Model Performance (technical)
```
ROC curves (all models)  →  PR curves  →  Full metrics table
→  Radar chart comparison  →  Calibration curves
```

---

## Model Results (IBM Telco, Quick Mode)

| Model | AUC | F1 | KS Stat |
|---|---|---|---|
| Logistic Regression | 0.8136 | 0.598 | 47.6 |
| Random Forest | 0.8235 | 0.618 | 51.1 |
| Neural Network MLP | **0.8388** | **0.628** | **52.4** |
| LightGBM | 0.8138 | 0.606 | 48.5 |
| XGBoost | 0.7974 | 0.585 | 45.3 |
| CatBoost | 0.8341 | 0.624 | 52.5 |
| **Stacked Ensemble** | 0.8378 | 0.627 | 53.2 |

> Quick mode = no Optuna tuning. Deep mode with full Optuna targets **0.88–0.92 AUC**.

---

## Architecture

```
Any CSV
    │
    ▼
┌─────────────────────────────────────┐
│  Layer 1 — Dataset Intelligence     │
│  • Auto-detect churn column         │
│  • Classify every column type       │
│  • Detect ID columns                │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  Layer 2 — Universal Preprocessing  │
│  • Numeric: median impute           │
│  • Binary text: 0/1 map             │
│  • Categorical ≤15: OneHotEncoder   │
│  • Categorical >15: TargetEncoder   │
│  • Datetime: days_since, month, dow │
│  • >5% missing: adds _was_missing   │
│  All fitted on TRAINING DATA ONLY   │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  Layer 3 — Feature Engineering      │
│  • Auto missing-flag features       │
│  • Drop near-constant (var<0.001)   │
│  • Drop correlated (|r|>0.97)       │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  Layer 4 — 6 Models (parallel)      │
│  LR · RF · NN · LGBM · XGB · CB    │
│  + Optuna tuning (deep mode)        │
│  + Stacked Ensemble (SMOTE+XGB meta)│
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  Layer 5 — SHAP + Recommendations   │
│  • Global: top churn drivers        │
│  • Per-customer: waterfall chart    │
│  • Action: based on top SHAP driver │
└─────────────────────────────────────┘
```

---

## Project Structure

```
C:\IBM Internship\
├── config/
│   └── config.yaml                    ← Single source of truth for all settings
├── data/
│   ├── raw/                           ← Original CSV (never modified)
│   ├── demo/                          ← Pre-computed IBM Telco results
│   └── sessions/                      ← Per-upload user session results
├── src/
│   ├── intelligence/
│   │   ├── dataset_profiler.py        ← Classifies every column automatically
│   │   └── churn_detector.py         ← Finds churn + ID columns
│   ├── data/
│   │   ├── loader.py                  ← Universal CSV loader
│   │   └── validator.py               ← Data quality checks
│   ├── preprocessing/
│   │   ├── universal_preprocessor.py  ← Handles any column type
│   │   ├── feature_engineer.py        ← Auto feature creation
│   │   └── feature_selector.py        ← Noise removal
│   ├── models/
│   │   ├── trainer.py                 ← 6 models + stacked ensemble
│   │   ├── tuner.py                   ← Optuna for XGB, LGBM, CatBoost
│   │   ├── evaluator.py               ← 12 evaluation metrics
│   │   └── predictor.py               ← Risk tiers + calibration
│   ├── explainability/
│   │   └── shap_analyzer.py          ← Global + local SHAP
│   └── pipeline.py                    ← Universal orchestrator
├── dashboard/
│   ├── app.py                         ← Streamlit entry point
│   ├── data_loader.py                 ← Session-aware artifact loading
│   └── pages/
│       ├── 1_analyse.py               ← Upload → train → full results
│       └── 2_model_performance.py     ← Technical metrics + curves
├── notebooks/
│   └── eda.ipynb                      ← Exploratory data analysis
├── tests/
│   └── test_pipeline.py               ← 43/43 passing
└── requirements.txt
```

---

## Risk Tier System

| Tier | Probability | Action |
|---|---|---|
| Low | 0–25% | No action needed |
| Medium | 25–50% | Add to watchlist |
| High | 50–75% | Proactive outreach + loyalty offer |
| Critical | 75–100% | Immediate retention call |

All thresholds configurable in `config/config.yaml`.

---

## Personalized Retention Recommendations

Recommendations are generated per customer based on their top SHAP drivers:

| Top SHAP Driver | Recommendation |
|---|---|
| Month-to-month contract | Offer discount to upgrade to annual plan |
| High monthly charges | Offer loyalty discount or downgrade option |
| No online security | Offer complimentary security bundle |
| No tech support | Offer free tech support upgrade |
| Short tenure | Assign dedicated onboarding agent |
| Fiber optic + no security | Offer bundled fiber + security package |

---

## Using With Any Dataset

The system works with any CSV that contains a binary churn-like column. No configuration needed — just upload.

**Supported churn column names** (auto-detected):
`churn`, `churned`, `attrition`, `left`, `cancel`, `cancelled`, `dropout`, `exit`, `lapsed`, `defect`

**For non-standard column names**, set in `config/config.yaml`:
```yaml
dataset:
  target_column: "YourColumnName"
```

**To run on a different dataset from the CLI:**
```python
from src.pipeline import run_pipeline
result = run_pipeline(data_path="data/raw/bank_churn.csv", quick_mode=True)
```

---

## Evaluation Metrics

**ML metrics:** ROC-AUC, PR-AUC, F1-Score, Precision, Recall, MCC, KS Statistic, Brier Score

**Business metrics:** Revenue at Risk, Retention ROI (net + %), Lift Curve, Cumulative Gains

---

## Tech Stack

| Category | Libraries |
|---|---|
| ML Models | scikit-learn, XGBoost, LightGBM, CatBoost |
| Tuning | Optuna (TPESampler, adaptive trials) |
| Imbalance | imbalanced-learn (SMOTE inside CV folds) |
| Explainability | SHAP (TreeExplainer) |
| Dashboard | Streamlit, Plotly |
| Data | pandas, numpy, scipy |
| Encoding | category_encoders (TargetEncoder for high-cardinality) |

Python 3.14 · No GPU required

---

## Running Tests

```bash
python -m pytest tests/test_pipeline.py -v
# 43/43 passing
```
