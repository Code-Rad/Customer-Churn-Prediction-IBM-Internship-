# Result Accuracy Overhaul — Design Spec

**Date:** 2026-07-07  
**Goal:** Eliminate every misleading, inaccurate, or generic element from the system's results so that every number shown, every recommendation given, and every prediction made is accurate, honest, and useful on any dataset — with zero compromise.

---

## Problem Statement

The system's model quality is genuinely good (AUC 0.87 on bank dataset). The underlying predictions — probability scores, SHAP values, risk tiers — are correct. However, two display-layer issues make results appear inaccurate or useless:

### Problem 1 — "Predicted to Churn" count is misleading
- **Root cause:** `n_churn = preds["churn_prediction"].sum()` counts every customer where the binary `churn_prediction` column = 1, which is driven by the cost-optimal threshold (~1-4%).
- **Effect:** On a 20% churn rate dataset (bank), 1,824 of 2,000 customers (91.2%) are flagged as "predicted to churn." Only ~407 actually churn.
- **Why it's wrong:** Real churn prediction platforms never show a binary "X will churn" count. The model output IS the probability score. The risk tier IS the prediction. A forced binary count misrepresents a probabilistic model.
- **Universal impact:** This problem gets worse on low-churn-rate datasets (5-10%) where the cost-optimal threshold flags nearly 100% of customers.

### Problem 2 — Retention recommendations fall back to generic on non-telecom datasets
- **Root cause:** `_rec()` has 6 keyword groups covering telecom-specific terms (contract, charges, internet, support, payment, tenure). Any dataset outside telecom — banking, retail, SaaS, e-commerce — hits the fallback.
- **Effect:** "Personal outreach recommended — primary driver: 'Age'" is shown for 60% of critical bank customers. This is useless to a retention manager.
- **Universal impact:** Every non-telecom dataset produces generic recommendations, defeating the purpose of per-customer SHAP explanations.

---

## Design

### Fix 1 — KPI Strip Redesign

**Files:** `dashboard/app.py`, `dashboard/pages/_1_analyse.py`

**Current 5 KPIs:**
1. Customers Analysed — correct ✅
2. **Predicted to Churn — misleading ❌** (threshold-based binary count)
3. Critical Risk — correct ✅
4. Revenue at Risk — correct ✅
5. Prediction Confidence — correct ✅

**New 5 KPIs:**
1. Customers Analysed — unchanged
2. **Immediate Action Needed** = `tier_ct["Critical"] + tier_ct["High"]` with subtext `f"{tier_ct['Critical']} Critical · {tier_ct['High']} High Risk"`
3. Critical Risk — unchanged
4. Revenue at Risk — recalculated from Critical+High customers only (see Fix 2)
5. Prediction Confidence — unchanged

**Why "Immediate Action Needed":**
- Driven by risk tier probability thresholds (>40%), not the cost-optimal binary threshold
- Accurate on any dataset regardless of churn rate
- Directly actionable — a retention team knows exactly which customers to call
- Consistent with how real churn platforms (Salesforce Einstein, Gainsight) present results

### Fix 2 — Revenue at Risk Recalculation

**Files:** `dashboard/app.py`, `dashboard/pages/_1_analyse.py`

**Current:** `rev_risk = n_churn * cfg.business.avg_customer_monthly_value`  
This multiplies 1,824 customers × $65 = $118,560. Misleading because n_churn = 1,824 is inflated.

**New:** `rev_risk = (tier_ct["Critical"] + tier_ct["High"]) * cfg.business.avg_customer_monthly_value`  
255 customers × $65 = $16,575. This is the genuine revenue at risk from customers with >40% churn probability.

**Why:** Revenue at risk is only meaningful if it represents customers who are genuinely likely to leave. Counting 91% of customers inflates the number to the point of being unactionable.

### Fix 3 — Universal Retention Recommendations

**Files:** `dashboard/app.py`, `dashboard/pages/_1_analyse.py`

Replace the 6 telecom-only keyword groups in `_rec()` with 9 universal domain-agnostic categories:

| Category | Keywords | Recommendation |
|---|---|---|
| Contract/Plan | contract, subscription, plan, month-to-month | Offer an incentive to switch to a longer-term commitment plan. |
| Financial charges | charge, price, cost, fee, monthly, bill, payment, invoice, auto | Review pricing — offer a loyalty discount or a plan better suited to their usage. |
| Support/Complaints | support, tech, help, complaint, ticket, service, issue | Proactively reach out — assign a dedicated support contact and resolve any open issues. |
| Tenure/New customer | tenure, new, join, days, onboard, start | Early-life churn risk — schedule a 30-day check-in call and strengthen onboarding. |
| Network/Quality | internet, fiber, speed, network, connection, signal, quality | Address service quality concerns — offer a free upgrade trial or service credit. |
| Age/Demographics | age, senior, young, birth, demographic | Age is a primary churn signal — offer a premium tier or dedicated relationship manager. |
| Engagement/Activity | active, activity, login, usage, engage, visit, session, frequency | Declining engagement detected — trigger a personalised re-engagement campaign immediately. |
| Financial value | balance, revenue, salary, income, value, spend, amount, deposit | High-value customer at risk — offer VIP loyalty rewards or exclusive account benefits. |
| Geography/Region | geography, region, country, location, city, state, zone, germany, spain, france | Regional churn pattern detected — review local service quality and competitor offers in this area. |
| Products/Services | product, service, numof, num_of, number_of, item, feature, addon | Product fit issue — schedule a needs assessment and introduce relevant products or features. |
| Credit/Financial health | credit, score, debt, risk, rating, financial | Financial health signal — offer flexible payment options or a financial wellness consultation. |
| Gender/Demographic | gender, male, female, sex | Demographic churn pattern — personalise communication style and offers for this segment. |

**Fallback (when no keyword matches):**  
`f"Schedule a personal outreach call — this customer's '{feature}' profile shows elevated churn risk."`

This fallback is still more actionable than the current generic message.

### Fix 4 — Remove churn_prediction binary count from all display logic

**Files:** `dashboard/app.py`, `dashboard/pages/_1_analyse.py`

Remove `n_churn = int(preds["churn_prediction"].sum())` from display calculations.  
The `churn_prediction` column stays in the downloadable CSV (it has legitimate use for batch processing), but it must never drive any displayed KPI or metric.

All displayed counts must derive from `tier_ct` (risk tier value counts) only.

### Fix 5 — Sample Output Preview strip (pre-analysis cards)

**Files:** `dashboard/app.py`, `dashboard/pages/_1_analyse.py`

The "Sample Output Preview" strip shown before a full analysis also uses `churn_prediction.sum()`. Apply the same fix: replace `_nc2` (churn count) with `tier_ct["Critical"] + tier_ct["High"]` and relabel "Predicted Churn" → "Needs Action".

---

## What Does NOT Change

- Model training, AUC, F1, all evaluation metrics — untouched
- Risk tier thresholds (Critical >70%, High 40-70%, Medium 20-40%, Low <20%) — untouched
- SHAP values and explanations — untouched
- Downloadable predictions CSV — untouched (churn_prediction column stays)
- Model Performance tab — untouched
- Individual customer SHAP panel — untouched (only _rec() recommendations improve)
- config.yaml — no changes needed

---

## Success Criteria

On ANY dataset uploaded (any domain, any churn rate):

1. **"Immediate Action Needed"** = exactly Critical + High tier count — no threshold dependency
2. **Revenue at Risk** = Critical + High count × avg monthly value — no inflated number
3. **Every recommendation** produced by `_rec()` is domain-relevant and actionable — zero generic fallbacks for common churn drivers
4. **No number shown on the dashboard** is derived from the cost-optimal binary threshold
5. All results are identical in behaviour whether churn rate is 5%, 20%, or 60%

---

## Files Changed

| File | Change |
|---|---|
| `dashboard/app.py` | Fix KPIs, Fix _rec(), remove n_churn from display |
| `dashboard/pages/_1_analyse.py` | Mirror all same changes |

No other files require modification. Pipeline, models, config, tests — all unchanged.
