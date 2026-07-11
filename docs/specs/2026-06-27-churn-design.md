# Customer Churn Prediction System — Design Specification
**Date:** 2026-06-27
**Project:** IBM Internship #23, AIML Category
**Author:** UPES B.Tech CS/AIML Student (via Phemesoft, 2026)
**Status:** Approved — ready for implementation

---

## 1. Problem Statement

Telecom companies lose 15–25% of their customer base annually to churn. Identifying at-risk customers before they leave — and taking targeted action — is significantly cheaper than acquiring new customers. This system predicts which customers are at high risk of churning, explains why, and recommends specific retention actions.

**Business question answered:** Which customers are at risk, how much revenue do they represent, what is driving their risk, and what action should we take?

---

## 2. Dataset

| Property | Value |
|---|---|
| Name | IBM Telco Customer Churn |
| Source | Kaggle — WA_Fn-UseC_-Telco-Customer-Churn.csv |
| Rows | 7,043 |
| Columns | 21 |
| Target | Churn (Yes/No → 1/0) |
| Churn rate | ~26.5% (imbalanced) |
| Known issues | TotalCharges stored as string, 11 blank rows |

**Known data issues and fixes:**
- `TotalCharges`: cast to float, blank rows imputed as `tenure × MonthlyCharges`
- `SeniorCitizen`: stored as 0/1 integer, standardized to Yes/No
- `customerID`: identifier column, dropped before training, retained for dashboard

---

## 3. Architecture Overview

The system is a config-driven, modular ML pipeline. A single `config/config.yaml` file controls all parameters — dataset paths, column names, model settings, thresholds, business values. No values are hardcoded in source files. Changing sector requires only updating 3 lines in config.

```
Raw CSV
  → Data Validation
  → Train/Test Split (80/20, stratified)          ← split FIRST, before any fitting
      → Preprocessing Pipeline (fit on train only, transform both)
      → Feature Engineering (train statistics only)
      → Stratified 5-Fold CV (on train set)
          → Per-model imbalance handling
          → Model Training (5 models + stacked ensemble)
          → Optuna Hyperparameter Tuning (150 trials, CV-based objective)
  → Final model trained on full train set
  → SHAP Explainability (raw XGBoost, TreeExplainer)   ← before calibration wrapper
  → Probability Calibration (isotonic regression)       ← applied after SHAP
  → Model Evaluation on held-out test set (12 metrics)
  → Model Persistence (versioned + metadata)
  → Streamlit Dashboard (6 pages)
```

---

## 4. Project Structure

```
C:\IBM Internship\
├── CLAUDE.md
├── config/
│   └── config.yaml
├── data/
│   ├── raw/                    (original CSV — never modified)
│   ├── processed/              (cleaned + engineered features)
│   └── models/                 (versioned model files + metadata JSON)
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── validator.py
│   │   └── preprocessor.py
│   ├── features/
│   │   └── engineer.py
│   ├── models/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   ├── tuner.py
│   │   └── predictor.py
│   ├── explainability/
│   │   └── shap_analyzer.py
│   └── utils/
│       ├── config.py
│       └── logger.py
├── dashboard/
│   ├── app.py
│   └── pages/
│       ├── 1_executive.py
│       ├── 2_customers.py
│       ├── 3_model_comparison.py
│       ├── 4_explainability.py
│       ├── 5_retention.py
│       └── 6_score_new.py
├── notebooks/
│   └── eda.ipynb
├── tests/
│   └── test_pipeline.py
├── docs/
│   └── specs/
│       └── 2026-06-27-churn-design.md
├── requirements.txt
└── README.md
```

---

## 5. Data Pipeline

### 5.1 Validation (validator.py)
- Schema check: all 21 expected columns present
- Type check: numeric columns are numeric
- Null report: counts and percentages per column
- Target distribution: confirm ~26.5% churn rate
- Duplicate check: flag and remove duplicates

### 5.2 Preprocessing (preprocessor.py)
All steps wrapped in sklearn `Pipeline`. Pipeline is **fit on training data only**. Test data is only transformed — never used to fit any step.

```
Steps:
1. Drop customerID
2. Fix TotalCharges (string → float, blank → tenure × MonthlyCharges)
3. Standardize SeniorCitizen (0/1 → No/Yes)
4. Encode target: Churn Yes/No → 1/0
5. One-hot encode categorical columns
6. RobustScaler — applied to Neural Network pipeline only
```

### 5.3 Feature Engineering (engineer.py)
10 engineered features. All statistics (medians, quantiles) computed from training fold only and stored in the fitted pipeline object.

| Feature | Formula | Signal |
|---|---|---|
| `charge_per_tenure` | MonthlyCharges / (tenure+1) | Price shock risk |
| `avg_monthly_spend` | TotalCharges / (tenure+1) | Lifetime value |
| `total_services` | Count of active add-ons (0–7) | Stickiness |
| `service_adoption` | total_services / 7.0 | Normalized stickiness |
| `contract_risk` | MonthToMonth=1.0, OneYear=0.4, TwoYear=0.0 | Contract churn signal |
| `risky_payment` | PaperlessBilling=Yes AND ElectronicCheck | Highest churn payment combo |
| `senior_unsupported` | SeniorCitizen=1 AND TechSupport=No | Vulnerable + unsupported |
| `new_high_value` | tenure<12 AND MonthlyCharges>train_median | Price shock for new customers |
| `fiber_no_security` | FiberOptic AND OnlineSecurity=No | Premium service, dissatisfied |
| `tenure_tier` | 0–12=New, 13–36=Developing, 37+=Loyal | Loyalty segmentation |

---

## 6. Model Stack

### 6.1 All Models

| # | Model | Type | Imbalance Handling | Expected AUC |
|---|---|---|---|---|
| 1 | Logistic Regression | Classical ML | class_weight='balanced' | ~79% |
| 2 | Random Forest | Ensemble | class_weight='balanced' | ~84% |
| 3 | Neural Network MLP | Deep Learning | class_weight='balanced' | ~85% |
| 4 | LightGBM | Gradient Boosting | is_unbalance=True | ~88% |
| 5 | XGBoost + Optuna | Gradient Boosting | scale_pos_weight=2.77 | ~91–93% |
| 6 | Stacked Ensemble | XGB+LGBM → LR | inherited | ~93–95% |

### 6.2 Neural Network Architecture
Using `sklearn.neural_network.MLPClassifier` — reliable, no extra dependencies, Python 3.14 compatible.
```
Implementation: sklearn MLPClassifier
hidden_layer_sizes: (64, 32)
activation: relu
solver: adam
learning_rate_init: 0.001
alpha: 0.001          (L2 regularization — equivalent to weight decay)
max_iter: 100         (epochs)
early_stopping: True
n_iter_no_change: 10  (patience)
validation_fraction: 0.1
class_weight: balanced (via sample_weight passed to fit)
random_state: from config
```
Note: sklearn MLP does not support BatchNorm or per-layer Dropout natively.
L2 regularization (alpha) handles overfitting. Sufficient for comparison purposes.

### 6.3 Training Protocol — Zero Data Leakage
```
Full dataset
  → train_test_split(test_size=0.20, stratify=y, random_state=42)
     → StratifiedKFold(n_splits=5)
        → SMOTE applied inside each fold on training fold only
        → Validation fold: original distribution, untouched
     → Optuna: 150 trials, objective = mean CV ROC-AUC
  → Final model: best params, trained on full 80% train set
  → Evaluation: held-out 20% test set (never seen during training)
```

### 6.4 Stacked Ensemble — OOF Implementation
```
Level 1: XGBoost + LightGBM trained via StratifiedKFold
         → Out-of-fold predictions on train set (no leakage)
Level 2: Logistic Regression meta-learner trained on OOF predictions
Final:   sklearn StackingClassifier(cv=5) — handles OOF automatically
```

### 6.5 Hyperparameter Tuning (tuner.py)
```
Framework: Optuna with TPESampler(seed=42)
Trials: 150
Objective: mean ROC-AUC across StratifiedKFold(5) — no early stopping inside trials
           (early stopping only used when training the final model)

Search space:
  n_estimators:      100–1000
  max_depth:         3–9
  learning_rate:     0.01–0.3 (log scale)
  subsample:         0.6–1.0
  colsample_bytree:  0.6–1.0
  min_child_weight:  1–7
  gamma:             0–1
  reg_alpha:         0–1
  reg_lambda:        1–5
  scale_pos_weight:  fixed at 2.77

Final model training (after Optuna finds best params):
  → Train on full 80% train set
  → early_stopping_rounds=50 with 10% validation split
  → This finds the optimal n_estimators cleanly without CV complexity
```

### 6.6 Probability Calibration
Apply `CalibratedClassifierCV(method='isotonic')` on XGBoost output.

Important implementation note: SHAP TreeExplainer must be run on the raw
XGBoost model BEFORE wrapping it in CalibratedClassifierCV. The calibration
wrapper hides the internal tree structure from TreeExplainer.

Sequence:
  1. Train raw XGBoost (best Optuna params)
  2. Compute SHAP values using raw XGBoost → store for dashboard
  3. Wrap in CalibratedClassifierCV → calibrated_model
  4. Use calibrated_model for all predictions and probability scores

This ensures SHAP is exact and fast, and probability scores are well-calibrated.

---

## 7. Evaluation Metrics

### ML Metrics
| Metric | Purpose |
|---|---|
| ROC-AUC | Primary discrimination metric |
| Average Precision (PR-AUC) | Better than ROC for imbalanced data |
| F1-Score (churn class) | Balance of precision and recall |
| Precision | Of predicted churners, how many actually churned |
| Recall | Of actual churners, how many did we catch |
| Matthews Correlation Coefficient | Best single metric for binary imbalanced |
| KS Statistic | Industry standard for telecom/banking churn |
| Brier Score | Probability calibration quality |
| Calibration Curve | Visual trustworthiness of probability scores |

### Business Metrics
| Metric | Purpose |
|---|---|
| Revenue at Risk | Monthly revenue × sum of churn probabilities |
| Retention ROI | Caught churners × retention rate × avg monthly value |
| Lift Curve | How much better than random targeting |
| Cumulative Gains Curve | Efficiency of targeting top N% by risk score |

---

## 8. Risk Tier System

Every customer receives a risk tier based on their churn probability:

| Tier | Probability Range | Action |
|---|---|---|
| Low Risk | 0–25% | No action needed |
| Medium Risk | 25–50% | Add to monitoring watchlist |
| High Risk | 50–75% | Proactive outreach + loyalty offer |
| Critical Risk | 75–100% | Immediate retention call |

All thresholds configurable in `config.yaml`.

### Dual Threshold Optimization
- **Threshold A:** Maximizes F1-Score (ML-optimal)
- **Threshold B:** Minimizes business cost (`missed_churner_cost × FN + false_alarm_cost × FP`, ROI-optimal)

Both computed and stored in config. Dashboard lets user toggle between them.

---

## 9. SHAP Explainability

### Global (portfolio-level)
- Feature importance bar chart (mean absolute SHAP values)
- Beeswarm plot (distribution of SHAP values per feature)
- Partial dependence plots for top 5 features
- Feature interaction summary

### Local (individual customer)
- Waterfall plot: why THIS customer is predicted to churn
- Top 3 risk factors with plain English labels
- Displayed in customer drill-down in dashboard Page 2

### Implementation
- **XGBoost → TreeExplainer:** milliseconds, mathematically exact, full dataset
- **Neural Network → KernelExplainer:** 200-row sample only (KernelExplainer is O(n²), impractical at full scale on CPU)

---

## 10. Dashboard — 6 Pages (Streamlit + Plotly)

### Page 1 — Executive Summary
- Total customers, active churn rate, revenue at risk
- Risk tier distribution (donut chart)
- Model performance headline (AUC badge, KS statistic)
- Top 5 churn drivers (bar chart)

### Page 2 — Customer Risk Table
- Full customer list with churn probability, risk tier, top reason
- Sort by risk score, filter by tier/contract/tenure
- Click any customer → individual SHAP waterfall explanation
- Export filtered list to CSV

### Page 3 — Model Comparison
- ROC curves for all 5 models overlaid on one chart
- Full metrics table (AUC, F1, Precision, Recall, MCC, KS)
- Confusion matrices for each model
- Training time comparison
- Why XGBoost/Ensemble was selected (annotated)

### Page 4 — SHAP Explainability
- Global feature importance
- Beeswarm plot
- Partial dependence plots (top 5 features, interactive)
- Individual customer SHAP (interactive selector)

### Page 5 — Retention Playbook
- Recommended actions per risk tier (telecom-specific)
- Segment analysis: senior vs non-senior, contract type, tenure
- Churn by payment method, internet service type
- Interactive ROI calculator (adjust retention rate → see revenue saved)

### Page 6 — Score New Customers
- Upload CSV of new/unseen customers
- System preprocesses, engineers features, predicts
- Returns: CustomerID, Churn Probability %, Risk Tier, Top 3 Reasons
- Download predictions as CSV for CRM team action
- Transforms the system from report → real deployable tool

---

## 11. Model Persistence

```
data/models/
├── xgboost_20260627_143022.joblib      (fitted model)
├── xgboost_20260627_143022_meta.json   (AUC, F1, KS, threshold, config hash)
├── pipeline_20260627_143022.joblib     (fitted preprocessing pipeline)
└── best_model.joblib                   (copy of current best)
```

Metadata JSON records: training date, dataset rows, ROC-AUC, F1, KS, optimal threshold, config settings.

---

## 12. Reproducibility

All random seeds sourced from `config.yaml → preprocessing.random_state: 42`:
- `train_test_split(random_state=42)`
- `StratifiedKFold(random_state=42)`
- `SMOTE(random_state=42)`
- `XGBClassifier(random_state=42)`
- `RandomForestClassifier(random_state=42)`
- `MLPClassifier(random_state=42)`
- `optuna.create_study(sampler=TPESampler(seed=42))`
- `np.random.seed(42)`

Identical results on every run on any machine.

---

## 13. Python Packages Required

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
imbalanced-learn>=0.11.0
optuna>=3.4.0
shap>=0.44.0
streamlit>=1.28.0
plotly>=5.17.0
joblib>=1.3.0
seaborn>=0.13.0
matplotlib>=3.7.0
```

---

## 14. Performance Targets

| Metric | Target |
|---|---|
| Stacked Ensemble ROC-AUC | 93–95% |
| XGBoost ROC-AUC | 91–93% |
| KS Statistic | 45–55 |
| F1-Score (churn class) | 0.78–0.83 |
| Precision | 0.80+ |
| Recall | 0.72+ |

---

## 15. Future Sector Adaptation

To adapt this system to banking, SaaS, or any other sector:
1. Drop new dataset CSV into `data/raw/`
2. Update in `config/config.yaml`:
   - `dataset.path`
   - `dataset.target_column`
   - `dataset.sector`
3. Add sector-specific features in `src/features/engineer.py` under the sector key
4. Run pipeline — all other components adapt automatically

No other files need to be changed.

---

## 16. Implementation Order

```
Phase 1 — Foundation (Week 1)
  [ ] Install all packages, verify Python 3.14 compatibility
  [ ] Download dataset to data/raw/
  [ ] Create config/config.yaml
  [ ] Build src/utils/config.py and logger.py
  [ ] Build src/data/loader.py and validator.py
  [ ] Build src/data/preprocessor.py (sklearn Pipeline)
  [ ] Build src/features/engineer.py (10 features)
  [ ] notebooks/eda.ipynb — full exploratory analysis

Phase 2 — Models (Week 2)
  [ ] Build src/models/trainer.py (all 5 models)
  [ ] Build src/models/tuner.py (Optuna)
  [ ] Build src/models/evaluator.py (12 metrics)
  [ ] Build src/explainability/shap_analyzer.py
  [ ] Train, tune, evaluate, save all models

Phase 3 — Dashboard (Week 3)
  [ ] Build dashboard/app.py entry point
  [ ] Build all 6 dashboard pages
  [ ] Connect to trained model and preprocessor
  [ ] Test all interactions end-to-end

Phase 4 — Polish (Week 4)
  [ ] tests/test_pipeline.py
  [ ] README.md
  [ ] Final verification of all metrics
  [ ] Full system run end-to-end
  [ ] Documentation complete
```
