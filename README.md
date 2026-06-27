# Customer Churn Prediction System

**IBM Innovation Center for Education — Internship Project #23 (AIML)**
*UPES × Phemesoft, 2026*

A production-quality, end-to-end Customer Churn Prediction System built on the IBM Telco dataset. Predicts which telecom customers are at risk of churning, explains why using SHAP, and delivers actionable retention recommendations through an interactive dashboard.

---

## Features

- **6 ML models** trained and compared — Logistic Regression, Random Forest, Neural Network (MLP), LightGBM, XGBoost, Stacked Ensemble
- **Highest accuracy** — XGBoost + Optuna tuning targeting 91–93% AUC; Stacked Ensemble targeting 93–95%
- **Zero data leakage** — strict train/test split before all preprocessing; SMOTE inside CV folds only
- **SHAP explainability** — global feature importance + per-customer waterfall explanations
- **Risk tier system** — Low / Medium / High / Critical with telecom-specific retention playbook
- **6-page Streamlit dashboard** — executive KPIs, customer risk table, model comparison, SHAP, ROI calculator, new customer scoring
- **Config-driven architecture** — single `config/config.yaml` controls everything; adapt to a new sector in 3 config lines

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the dataset
Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/`.
Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### 3. Run the training pipeline
```bash
python src/pipeline.py
```

### 4. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Project Structure

```
customer-churn-prediction/
├── config/
│   └── config.yaml              # Single source of truth — all parameters here
├── data/
│   ├── raw/                     # Original CSV (not committed to git)
│   ├── processed/               # Cleaned data and predictions
│   └── models/                  # Trained models + evaluation report
├── src/
│   ├── data/
│   │   ├── loader.py            # CSV loading
│   │   ├── validator.py         # Data quality checks
│   │   └── preprocessor.py     # sklearn Pipeline (fit on train only)
│   ├── features/
│   │   └── engineer.py         # 10 domain-specific engineered features
│   ├── models/
│   │   ├── trainer.py          # Train all 5 models + stacked ensemble
│   │   ├── tuner.py            # Optuna hyperparameter search (150 trials)
│   │   ├── evaluator.py        # 12 evaluation metrics
│   │   └── predictor.py        # Inference, calibration, risk tiers
│   ├── explainability/
│   │   └── shap_analyzer.py    # SHAP global + local explanations
│   └── utils/
│       ├── config.py           # Config loader (dot-notation access)
│       └── logger.py           # Centralised logging
├── dashboard/
│   ├── app.py                  # Streamlit entry point
│   └── pages/
│       ├── 1_executive.py      # KPIs, revenue at risk, risk distribution
│       ├── 2_customers.py      # Customer risk table with SHAP drill-down
│       ├── 3_model_comparison.py  # ROC curves, metrics table
│       ├── 4_explainability.py    # Global SHAP, feature importance
│       ├── 5_retention.py         # Playbook, segment analysis, ROI calc
│       └── 6_score_new.py         # Upload CSV → predictions → download
├── notebooks/
│   └── eda.ipynb               # Exploratory data analysis
├── tests/
│   └── test_pipeline.py        # Smoke tests for every module
├── docs/
│   └── specs/
│       └── 2026-06-27-churn-design.md  # Full design specification
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Model Performance Targets

| Model | Expected AUC | Role |
|---|---|---|
| Logistic Regression | ~79% | Baseline |
| Random Forest | ~84% | Ensemble baseline |
| Neural Network (MLP) | ~85% | Deep learning comparison |
| LightGBM | ~88% | Fast boosting |
| XGBoost + Optuna | 91–93% | Primary model |
| **Stacked Ensemble** | **93–95%** | **Best model** |

**KS Statistic target:** 45–55 (telecom industry standard)
**F1-Score target:** 0.78–0.83

---

## Evaluation Metrics

ML: ROC-AUC, PR-AUC, F1, Precision, Recall, MCC, KS Statistic, Brier Score, Calibration Curve

Business: Revenue at Risk, Retention ROI, Lift Curve, Cumulative Gains Curve

---

## Risk Tier System

| Tier | Churn Probability | Action |
|---|---|---|
| Low Risk | 0–25% | No action |
| Medium Risk | 25–50% | Watchlist |
| High Risk | 50–75% | Proactive outreach + loyalty offer |
| Critical Risk | 75–100% | Immediate retention call |

All thresholds configurable in `config/config.yaml`.

---

## Adapting to a New Sector

Change 3 lines in `config/config.yaml`:
```yaml
dataset:
  path: "data/raw/your_new_dataset.csv"
  target_column: "YourTargetColumn"
  sector: "banking"
```
The entire pipeline — preprocessing, training, evaluation, dashboard — adapts automatically.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Tech Stack

Python 3.14 · pandas · scikit-learn · XGBoost · LightGBM · Optuna · SHAP · Streamlit · Plotly · imbalanced-learn · joblib
