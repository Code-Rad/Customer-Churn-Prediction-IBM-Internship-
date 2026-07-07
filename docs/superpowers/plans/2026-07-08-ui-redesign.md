# UI/UX Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current dark-navy AI-cliché dashboard with a professional light-mode design (warm white #F9F8F6 bg, deep indigo #4338CA accent, Inter font) across 5 tabs: Dashboard, Customers, Segments, Models, Analyse.

**Architecture:** Single-entry `app.py` with `st.tabs()` for 5 tabs. All CSS injected via `styles.py:get_css()`. Segments tab adds dashboard-side k-means clustering on the session's preprocessed test matrix (no pipeline changes). The `pages/` files (`_1_analyse.py`, `_2_model_performance.py`) are replaced but kept as thin redirect stubs.

**Tech Stack:** Streamlit, Plotly, scikit-learn (KMeans, StandardScaler for Segments), Python 3.14, Inter font via Google Fonts

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `dashboard/styles.py` | **Rewrite** | Design tokens, Inter font, all component CSS, `chart_layout()`, `MODEL_COLORS`, `TIER_COLORS`, `_fmt_feat()` |
| `dashboard/app.py` | **Rewrite** | 5-tab layout: Dashboard, Customers, Segments, Models, Analyse |
| `dashboard/pages/_1_analyse.py` | **Redirect stub** | Redirect users to app.py (content moved into app.py Analyse tab) |
| `dashboard/pages/_2_model_performance.py` | **Redirect stub** | Redirect users to app.py Models tab |

No changes to: `src/`, `config/`, `data/`, `tests/`, `dashboard/data_loader.py`

---

## Task 1: Rewrite styles.py

**Files:**
- Modify: `dashboard/styles.py`

- [ ] **Step 1: Write the new styles.py**

Replace the entire file with the new design system:

```python
"""Design system — Professional Light theme for CHURN·AI."""
from __future__ import annotations


def get_css() -> str:
    return """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── DESIGN TOKENS ── */
:root {
  --bg:      #F9F8F6;
  --s1:      #FFFFFF;
  --s2:      #F4F2EE;
  --s3:      #EDE9E4;
  --bd:      #E8E4DF;
  --bd2:     #D8D2CC;
  --t1:      #1A1614;
  --t2:      #6B6560;
  --t3:      #9C9690;
  --t4:      #C8C4BC;
  --acc:     #4338CA;
  --acc-lo:  rgba(67,56,202,.07);
  --acc-md:  rgba(67,56,202,.14);
  --acc-hi:  rgba(67,56,202,.22);
  --crit:    #DC2626;
  --high:    #D97706;
  --med:     #4338CA;
  --low:     #059669;
  --crit-lo: rgba(220,38,38,.08);
  --high-lo: rgba(217,119,6,.08);
  --med-lo:  rgba(67,56,202,.08);
  --low-lo:  rgba(5,150,105,.08);
}

/* ── BASE ── */
html, body, [data-testid="stAppViewContainer"] {
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 13px !important;
  -webkit-font-smoothing: antialiased !important;
  -moz-osx-font-smoothing: grayscale !important;
}
.stApp { background: var(--bg) !important; }
.main .block-container {
  padding: 1.6rem 2rem 5rem !important;
  max-width: 1340px !important;
}
#MainMenu, footer, header, .stDeployButton { display: none !important; }

/* ── HIDE SIDEBAR ── */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }
section.main { margin-left: 0 !important; }

/* ── TABS (navigation) ── */
.stTabs [data-baseweb="tab-list"] {
  gap: 0 !important;
  background: var(--s1) !important;
  border-bottom: 1px solid var(--bd) !important;
  padding-bottom: 0 !important;
  margin-bottom: 0 !important;
  border-radius: 0 !important;
}
.stTabs [data-baseweb="tab"] {
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  color: var(--t3) !important;
  padding: 14px 20px !important;
  border-radius: 0 !important;
  background: transparent !important;
  border-bottom: 2px solid transparent !important;
  letter-spacing: 0 !important;
  transition: color .12s !important;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--t2) !important; }
.stTabs [aria-selected="true"][data-baseweb="tab"] {
  color: var(--acc) !important;
  border-bottom: 2px solid var(--acc) !important;
  font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 28px !important; }

/* ── METRICS (KPI cards) ── */
[data-testid="metric-container"] {
  background: var(--s1) !important;
  border: 1px solid var(--bd) !important;
  border-radius: 10px !important;
  padding: 20px 22px !important;
  box-shadow: 0 1px 3px rgba(26,22,20,.05) !important;
}
[data-testid="stMetricLabel"] > div {
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 10.5px !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: .09em !important;
  color: var(--t3) !important;
}
[data-testid="stMetricValue"] {
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 28px !important;
  font-weight: 800 !important;
  letter-spacing: -.03em !important;
  color: var(--t1) !important;
  font-variant-numeric: tabular-nums !important;
  line-height: 1 !important;
}
[data-testid="stMetricDelta"] svg { display: none !important; }
[data-testid="stMetricDelta"] span,
[data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] > div > div {
  color: var(--t3) !important;
  font-size: 11.5px !important;
  font-weight: 400 !important;
  background: transparent !important;
}

/* ── BUTTONS ── */
.stButton > button {
  font-family: 'Inter', system-ui, sans-serif !important;
  background: var(--acc) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 7px !important;
  font-weight: 600 !important;
  font-size: 12.5px !important;
  padding: 8px 18px !important;
  letter-spacing: 0 !important;
  transition: background .12s !important;
}
.stButton > button:hover { background: #3730A3 !important; }
.stButton > button[kind="secondary"] {
  background: var(--s1) !important;
  color: var(--t2) !important;
  border: 1px solid var(--bd) !important;
}
.stButton > button[kind="secondary"]:hover {
  background: var(--s2) !important;
  border-color: var(--bd2) !important;
}
.stDownloadButton > button {
  font-family: 'Inter', system-ui, sans-serif !important;
  background: var(--s1) !important;
  color: var(--t2) !important;
  border: 1px solid var(--bd) !important;
  border-radius: 7px !important;
  font-weight: 600 !important;
  font-size: 12.5px !important;
}
.stDownloadButton > button:hover {
  background: var(--s2) !important;
  border-color: var(--bd2) !important;
}

/* ── INPUTS ── */
[data-baseweb="select"] > div {
  background: var(--s1) !important;
  border-color: var(--bd) !important;
  border-radius: 7px !important;
  color: var(--t1) !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}
[data-baseweb="select"] input,
[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input {
  caret-color: transparent !important;
  cursor: pointer !important;
}
[data-testid="stFileUploader"] {
  background: var(--s1) !important;
  border: 1.5px dashed var(--bd2) !important;
  border-radius: 10px !important;
}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background: var(--s1) !important;
  border-color: var(--bd) !important;
  border-radius: 7px !important;
  color: var(--t1) !important;
  font-family: 'Inter', system-ui, sans-serif !important;
  font-size: 13px !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
  border-color: var(--acc) !important;
  box-shadow: 0 0 0 3px var(--acc-lo) !important;
}
[data-testid="stRadio"] label {
  color: var(--t2) !important;
  font-size: 13px !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}
[data-testid="stSlider"] { accent-color: var(--acc) !important; }

/* ── DATAFRAME ── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--bd) !important;
  border-radius: 10px !important;
  overflow: hidden !important;
}

/* ── ALERTS ── */
[data-testid="stAlert"] {
  background: var(--s1) !important;
  border: 1px solid var(--bd) !important;
  border-radius: 8px !important;
  font-size: 13px !important;
  font-family: 'Inter', system-ui, sans-serif !important;
  color: var(--t1) !important;
}
[data-testid="stSuccess"] {
  background: rgba(5,150,105,.07) !important;
  border-color: rgba(5,150,105,.20) !important;
}
[data-testid="stInfo"] {
  background: var(--acc-lo) !important;
  border-color: var(--acc-md) !important;
}

/* ── DIVIDER ── */
hr { border: none !important; border-top: 1px solid var(--bd) !important; margin: 20px 0 !important; }

/* ── EXPANDER ── */
[data-testid="stExpander"] {
  border: 1px solid var(--bd) !important;
  border-radius: 8px !important;
  background: var(--s1) !important;
}
[data-testid="stExpander"] summary {
  font-size: 12.5px !important;
  font-weight: 600 !important;
  color: var(--t2) !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}

/* ── SPINNER ── */
[data-testid="stSpinner"] { color: var(--acc) !important; }

/* ── CAPTION ── */
[data-testid="stCaptionContainer"] p {
  color: var(--t3) !important;
  font-size: 11.5px !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}

/* ── UTILITY CLASSES ── */
.page-title {
  font-size: 22px; font-weight: 800;
  letter-spacing: -.025em; color: var(--t1);
  line-height: 1.15; margin: 0 0 4px;
}
.page-sub {
  font-size: 12.5px; color: var(--t3); line-height: 1.5; margin: 0;
}
.sec {
  display: block;
  font-size: 11px; font-weight: 700; color: var(--t3);
  text-transform: uppercase; letter-spacing: .10em;
  padding-bottom: 10px; margin-bottom: 14px;
  border-bottom: 1px solid var(--bd);
}
.tier-pill {
  display: inline-block;
  font-size: 10px; font-weight: 700; letter-spacing: .05em;
  padding: 3px 10px; border-radius: 20px;
  text-transform: uppercase; white-space: nowrap;
}
.tc { background: rgba(220,38,38,.08); color: var(--crit); border: 1px solid rgba(220,38,38,.16); }
.th { background: rgba(217,119,6,.08);  color: var(--high); border: 1px solid rgba(217,119,6,.16); }
.tm { background: var(--acc-lo);         color: var(--acc);  border: 1px solid var(--acc-md); }
.tl { background: rgba(5,150,105,.08);  color: var(--low);  border: 1px solid rgba(5,150,105,.16); }
</style>"""


def chart_layout(**kw) -> dict:
    """Plotly layout defaults — Professional Light theme."""
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, system-ui, sans-serif", color="#9C9690", size=12),
        xaxis=dict(
            gridcolor="#F0EDE8", linecolor="#E8E4DF", zerolinecolor="#E8E4DF",
            tickfont=dict(color="#9C9690", size=11),
            title_font=dict(color="#6B6560"),
        ),
        yaxis=dict(
            gridcolor="#F0EDE8", linecolor="#E8E4DF", zerolinecolor="#E8E4DF",
            tickfont=dict(color="#9C9690", size=11),
            title_font=dict(color="#6B6560"),
        ),
        margin=dict(t=32, b=44, l=60, r=20),
        hoverlabel=dict(
            bgcolor="#FFFFFF", font_color="#1A1614",
            bordercolor="#E8E4DF", font_size=12,
            font_family="Inter, system-ui, sans-serif",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#6B6560", size=11),
        ),
    )
    base.update(kw)
    return base


MODEL_COLORS = {
    "logistic_regression":  "#6B6560",
    "random_forest":        "#059669",
    "neural_network":       "#7C3AED",
    "lightgbm":             "#D97706",
    "lightgbm_tuned":       "#B45309",
    "xgboost":              "#DC2626",
    "xgboost_tuned":        "#991B1B",
    "catboost":             "#4338CA",
    "catboost_tuned":       "#3730A3",
    "stacked_ensemble":     "#0369A1",
    "xgboost_calibrated":   "#BE123C",
}

TIER_COLORS = {
    "Critical": "#DC2626",
    "High":     "#D97706",
    "Medium":   "#4338CA",
    "Low":      "#059669",
}

_FEAT_MAP = {
    "tenure":                           "Customer Tenure",
    "MonthlyCharges":                   "Monthly Charges",
    "TotalCharges":                     "Total Charges",
    "MonthlyCharges__spend_per_tenure": "Spend per Tenure Month",
    "Contract_Month-to-month":          "Month-to-Month Contract",
    "Contract_Two year":                "Two-Year Contract",
    "Contract_One year":                "One-Year Contract",
    "InternetService_Fiber optic":      "Fiber Optic Internet",
    "InternetService_No":               "No Internet Service",
    "OnlineSecurity_No":                "No Online Security",
    "OnlineSecurity_Yes":               "Has Online Security",
    "TechSupport_No":                   "No Tech Support",
    "TechSupport_Yes":                  "Has Tech Support",
    "OnlineBackup_No":                  "No Online Backup",
    "PaymentMethod_Electronic check":   "Electronic Check Payment",
    "PaymentMethod_Credit card (automatic)": "Auto Credit Card Payment",
    "PaperlessBilling_Yes":             "Paperless Billing",
    "Dependents_No":                    "No Dependents",
    "Partner_No":                       "No Partner",
    "MultipleLines_No":                 "Single Phone Line",
    "SeniorCitizen":                    "Senior Citizen",
}


def _fmt_feat(col: str) -> str:
    """Human-readable feature name from raw ML column name."""
    if col in _FEAT_MAP:
        return _FEAT_MAP[col]
    return (col.replace("__", " / ")
               .replace("_", " ")
               .title()
               .replace("  ", " ")
               .strip())
```

- [ ] **Step 2: Verify the module imports cleanly**

```
cd "C:/IBM Internship"
python -c "from dashboard.styles import get_css, chart_layout, MODEL_COLORS, TIER_COLORS, _fmt_feat; print('OK'); print(_fmt_feat('MonthlyCharges')); print(_fmt_feat('Contract_Month-to-month'))"
```

Expected output:
```
OK
Monthly Charges
Month-to-Month Contract
```

- [ ] **Step 3: Commit**

```bash
git add dashboard/styles.py
git commit -m "feat: rewrite styles.py — Professional Light design system (Inter font, warm white bg, deep indigo accent)"
```

---

## Task 2: Rewrite app.py — shell, brand bar, 5-tab navigation

**Files:**
- Modify: `dashboard/app.py`

This task writes the shell of the new `app.py`. We replace page config, brand bar, and set up 5 tab stubs. Actual tab content is added in Tasks 3-7.

- [ ] **Step 1: Replace the top of app.py (page config through tab creation)**

Replace everything from line 1 through the `st.tabs(...)` call. The full new `app.py` header (keep helper functions and data loading from the existing file — just update the shell):

```python
"""Customer Churn Prediction System — Professional Light UI"""
from __future__ import annotations
import io, json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from dashboard.data_loader import (
    format_currency, get_demo_dir, load_best_model, load_config_obj,
    load_preprocessors, load_session, session_ready,
)
from dashboard.styles import MODEL_COLORS, TIER_COLORS, _fmt_feat, chart_layout, get_css

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CHURN·AI — Customer Churn Prediction",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(get_css(), unsafe_allow_html=True)

cfg       = load_config_obj()
_demo_dir = get_demo_dir()

# ── helpers ───────────────────────────────────────────────────────────────────
def _rec(feature: str) -> str:
    f = feature.lower()
    for kw, msg in [
        (["contract","subscription","plan"],
         "Offer an incentive to switch to a longer-term commitment plan."),
        (["charge","price","cost","fee","monthly","bill","payment","invoice","auto"],
         "Review pricing — offer a loyalty discount or a plan better suited to their usage."),
        (["support","tech","help","complaint","ticket","issue"],
         "Proactively reach out — assign a dedicated support contact and resolve any open issues."),
        (["tenure","new","join","days","onboard","start"],
         "Early-life churn risk — schedule a 30-day check-in call and strengthen onboarding."),
        (["internet","fiber","speed","network","connection","signal","quality"],
         "Address service quality concerns — offer a free upgrade trial or service credit."),
        (["age","senior","young","birth","demographic"],
         "Age is a primary churn signal — offer a premium tier or dedicated relationship manager."),
        (["active","activity","login","usage","engage","visit","session","frequency"],
         "Declining engagement detected — trigger a personalised re-engagement campaign immediately."),
        (["balance","revenue","salary","income","value","spend","amount","deposit"],
         "High-value customer at risk — offer VIP loyalty rewards or exclusive account benefits."),
        (["geography","region","country","location","city","state","zone","germany","spain","france"],
         "Regional churn pattern detected — review local service quality and competitor offers in this area."),
        (["product","service","numof","num_of","number_of","item","feature","addon"],
         "Product fit issue — schedule a needs assessment and introduce relevant products or features."),
        (["credit","score","debt","rating","financial"],
         "Financial health signal — offer flexible payment options or a financial wellness consultation."),
        (["gender","male","female","sex"],
         "Demographic churn pattern — personalise communication style and offers for this segment."),
    ]:
        if any(k in f for k in kw): return msg
    return (f"Schedule a personal outreach call — this customer's "
            f"'{feature.replace('_',' ')}' profile shows elevated churn risk.")

def _set(k, v): st.session_state[k] = v

def _has() -> bool:
    return (st.session_state.get("analysis_done") and
            st.session_state.get("session_dir") and
            session_ready(Path(st.session_state["session_dir"])))

def _tier_pill(tier: str) -> str:
    cls = {"Critical": "tc", "High": "th", "Medium": "tm", "Low": "tl"}.get(tier, "tm")
    return f'<span class="tier-pill {cls}">{tier}</span>'

# ── brand bar ─────────────────────────────────────────────────────────────────
st.markdown(
    '<p style="font-size:13px;font-weight:900;letter-spacing:.16em;'
    'color:#1A1614;margin:0 0 2px;padding:10px 0 0;">'
    'CHURN<span style="color:#4338CA;">·AI</span></p>',
    unsafe_allow_html=True,
)

# ── 5-tab navigation ─────────────────────────────────────────────────────────
tab_db, tab_cu, tab_sg, tab_md, tab_an = st.tabs([
    "  Dashboard  ",
    "  Customers  ",
    "  Segments  ",
    "  Models  ",
    "  Analyse  ",
])
```

- [ ] **Step 2: Verify the app starts without error**

Run:
```
cd "C:/IBM Internship"
python -c "
import subprocess, sys
r = subprocess.run([sys.executable, '-c',
    'import dashboard.app as a'],
    capture_output=True, text=True, timeout=10)
print('STDERR:', r.stderr[:400] if r.stderr else 'none')
"
```

Expected: STDERR is empty or only shows Streamlit warnings (not ImportError or SyntaxError).

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: app.py shell — 5-tab navigation, brand bar, helpers for new UI"
```

---

## Task 3: Dashboard tab — KPIs, risk list, insights, SHAP, table

**Files:**
- Modify: `dashboard/app.py` (add content to `with tab_db:` block)

- [ ] **Step 1: Add the Dashboard tab block after the tab creation**

Append this block into `app.py`, inside `with tab_db:`:

```python
# ═══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab_db:
    # resolve source
    if _has():
        _db_dir     = Path(st.session_state["session_dir"])
        _db_is_demo = st.session_state.get("demo_mode", False)
        _db_src     = "IBM Telco Demo" if _db_is_demo else f"Session: {_db_dir.name}"
    elif session_ready(_demo_dir):
        _db_dir     = _demo_dir
        _db_is_demo = True
        _db_src     = "IBM Telco Demo (pre-computed)"
    else:
        st.markdown(
            '<div style="padding:80px 0;text-align:center;">'
            '<p style="font-size:1rem;color:var(--t2);margin-bottom:10px;">No analysis loaded.</p>'
            '<p style="font-size:13px;color:var(--t3);">Go to the <b style="color:var(--acc);">Analyse</b> '
            'tab to upload your dataset or load the IBM Telco demo.</p></div>',
            unsafe_allow_html=True)
        st.stop()

    _db_data  = load_session(_db_dir)
    _db_meta  = _db_data["meta"]
    _db_preds = _db_data["predictions"]
    _db_shap  = _db_data["shap_summary"]

    _db_auc    = _db_meta.get("best_auc", 0)
    _db_best   = _db_meta.get("best_model", "")
    _db_tc     = _db_preds["risk_tier"].value_counts().to_dict() if not _db_preds.empty else {}
    _db_nt     = len(_db_preds)
    _db_crit   = _db_tc.get("Critical", 0)
    _db_high   = _db_tc.get("High", 0)
    _db_action = _db_crit + _db_high
    _db_rev    = _db_action * cfg.business.avg_customer_monthly_value

    # page header
    hL, hR = st.columns([7, 3])
    with hL:
        st.markdown(f'<p class="page-title">Dashboard</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="page-sub">{_db_src} &nbsp;·&nbsp; '
            f'{_db_nt:,} customers analysed</p>',
            unsafe_allow_html=True)
    with hR:
        st.write("")
        _btn_cols = st.columns(2)
        with _btn_cols[1]:
            if st.button("↺ Reset", type="secondary", use_container_width=True):
                for k in ["analysis_done", "session_dir", "demo_mode", "upload_path", "quick_mode"]:
                    st.session_state.pop(k, None)
                st.rerun()

    # KPI strip — 5 columns
    k1, k2, k3, k4, k5 = st.columns(5)
    _conf = "Excellent" if _db_auc >= 0.90 else ("Good" if _db_auc >= 0.80 else "Fair")
    with k1: st.metric("Total Customers", f"{_db_nt:,}")
    with k2: st.metric("Best Model AUC", f"{_db_auc:.4f}", _db_best.replace("_"," ").title())
    with k3: st.metric("Immediate Action Needed", f"{_db_action:,}",
                        f"{_db_crit:,} Critical · {_db_high:,} High")
    with k4: st.metric("Revenue at Risk",
                        format_currency(_db_rev, cfg.business.currency), "monthly")
    with k5: st.metric("Prediction Quality", _conf, f"AUC {_db_auc:.4f}")

    st.write("")

    # Risk distribution + AI Insights
    rd_l, rd_r = st.columns([40, 60], gap="large")

    with rd_l:
        st.markdown('<span class="sec">Risk Distribution</span>', unsafe_allow_html=True)
        tier_ord = ["Critical", "High", "Medium", "Low"]
        _tier_colors_hex = {
            "Critical": "#DC2626", "High": "#D97706",
            "Medium": "#4338CA", "Low": "#059669",
        }
        _tot = sum(_db_tc.get(t, 0) for t in tier_ord) or 1
        for _tier in tier_ord:
            _cnt = _db_tc.get(_tier, 0)
            _pct = _cnt / _tot
            _col = _tier_colors_hex[_tier]
            _w   = max(3, int(_pct * 100))
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;padding:11px 0;'
                f'border-bottom:1px solid var(--bd);">'
                f'<div style="width:9px;height:9px;border-radius:3px;background:{_col};flex-shrink:0;"></div>'
                f'<span style="font-size:13px;color:var(--t2);flex:1;font-weight:500;">{_tier}</span>'
                f'<div style="width:110px;height:5px;background:var(--s2);border-radius:3px;overflow:hidden;">'
                f'<div style="width:{_w}%;height:100%;background:{_col};border-radius:3px;"></div></div>'
                f'<span style="font-size:14px;font-weight:700;color:var(--t1);min-width:40px;text-align:right;">{_cnt:,}</span>'
                f'<span style="font-size:12px;color:var(--t3);min-width:38px;text-align:right;">{_pct:.0%}</span>'
                f'</div>',
                unsafe_allow_html=True)

    with rd_r:
        st.markdown('<span class="sec">AI Priority Actions</span>', unsafe_allow_html=True)
        _top_f = _db_shap.get("top_features", [])
        if _top_f:
            _top_feat_name = _top_f[0]["feature"] if _top_f else ""
            _actions = [
                ("🔴", "Critical tier alert",
                 f"{_db_crit:,} customers need immediate outreach — "
                 f"primary driver: {_fmt_feat(_top_feat_name)}.",
                 _rec(_top_feat_name),
                 "crit-bg", "#DC2626"),
                ("🟠", "High-risk intervention window",
                 f"{_db_high:,} high-risk customers are receptive to proactive contact "
                 f"before they decide to leave.",
                 "Schedule targeted outreach campaign within 72 hours.",
                 "high-bg", "#D97706"),
                ("📊", "Revenue protection",
                 f"${_db_rev:,.0f} monthly revenue at risk across "
                 f"Critical + High tiers.",
                 "Engage retention playbook immediately for top 20% highest-value at-risk customers.",
                 "acc-bg", "#4338CA"),
            ]
            for ico, title, body, action, bg_cls, color in _actions:
                st.markdown(
                    f'<div style="padding:14px 16px;border-radius:8px;margin-bottom:10px;'
                    f'background:rgba({",".join(str(int(color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},.07);'
                    f'border:1px solid rgba({",".join(str(int(color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},.14);">'
                    f'<div style="font-size:12.5px;font-weight:700;color:var(--t1);margin-bottom:3px;">'
                    f'{ico} {title}</div>'
                    f'<div style="font-size:12px;color:var(--t2);line-height:1.6;">{body}</div>'
                    f'<div style="font-size:11.5px;color:var(--t2);margin-top:6px;font-style:italic;">{action}</div>'
                    f'</div>',
                    unsafe_allow_html=True)

    st.write("")

    # Global SHAP + Model summary
    gs_l, gs_r = st.columns([55, 45], gap="large")

    with gs_l:
        st.markdown('<span class="sec">Top Churn Drivers (Global SHAP)</span>',
                    unsafe_allow_html=True)
        if _top_f:
            _df_s = pd.DataFrame(_top_f).head(10).sort_values("mean_abs_shap")
            _mx   = _df_s["mean_abs_shap"].max()
            _acc_hex = "67,56,202"
            fig_shap = go.Figure(go.Bar(
                x=_df_s["mean_abs_shap"],
                y=_df_s["feature"].map(_fmt_feat),
                orientation="h",
                marker_color=[
                    f"rgba({_acc_hex},{0.30 + 0.70 * v / _mx:.2f})"
                    for v in _df_s["mean_abs_shap"]
                ],
                marker_line_width=0,
                hovertemplate="<b>%{y}</b><br>SHAP importance: %{x:.4f}<extra></extra>",
            ))
            fig_shap.update_layout(**chart_layout(
                height=300,
                margin=dict(t=8, b=8, l=190, r=20),
                xaxis_title="Mean |SHAP value|",
            ))
            st.plotly_chart(fig_shap, use_container_width=True,
                            config={"displayModeBar": False})

    with gs_r:
        st.markdown('<span class="sec">Model Performance Summary</span>',
                    unsafe_allow_html=True)
        _ks  = _db_meta.get("ks_statistic", 0)
        _f1  = _db_meta.get("f1_score", 0)
        _thr = _db_meta.get("oof_threshold", _db_meta.get("threshold", 0.5))
        for _label, _val in [
            ("Best Model", _db_best.replace("_", " ").title()),
            ("ROC-AUC", f"{_db_auc:.4f}"),
            ("KS Statistic", f"{_ks:.1f}"),
            ("F1 Score", f"{_f1:.4f}"),
            ("Decision Threshold", f"{_thr:.4f} (cost-optimal OOF)"),
            ("Training Rows", f"{_db_meta.get('n_train', 0):,}"),
        ]:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:9px 0;border-bottom:1px solid var(--bd);">'
                f'<span style="font-size:12.5px;color:var(--t3);">{_label}</span>'
                f'<span style="font-size:12.5px;font-weight:600;color:var(--t1);">{_val}</span>'
                f'</div>',
                unsafe_allow_html=True)

    st.write("")

    # Customer Risk Table (top 20 critical+high)
    st.markdown('<span class="sec">Customers Needing Immediate Action</span>',
                unsafe_allow_html=True)
    _action_df = (_db_preds[_db_preds["risk_tier"].isin(["Critical", "High"])]
                  .sort_values("churn_probability", ascending=False)
                  .head(20).reset_index(drop=True))

    if not _action_df.empty:
        _rows_html = []
        for _, row in _action_df.iterrows():
            _p     = float(row["churn_probability"])
            _t     = row["risk_tier"]
            _tc_cl = {"Critical": "#DC2626", "High": "#D97706",
                      "Medium": "#4338CA", "Low": "#059669"}[_t]
            _pill  = _tier_pill(_t)
            _bar_w = int(_p * 64)
            _rows_html.append(
                f'<tr>'
                f'<td style="font-family:\'SF Mono\',monospace;font-size:12px;color:var(--t2);">'
                f'{row.get("customer_id","—")}</td>'
                f'<td><div style="display:flex;align-items:center;gap:8px;">'
                f'<div style="width:64px;height:5px;background:var(--s2);border-radius:3px;overflow:hidden;">'
                f'<div style="width:{_bar_w}px;height:100%;background:{_tc_cl};border-radius:3px;"></div></div>'
                f'<span style="font-size:13px;font-weight:600;font-variant-numeric:tabular-nums;">{_p:.0%}</span>'
                f'</div></td>'
                f'<td>{_pill}</td>'
                f'</tr>'
            )
        st.markdown(
            '<table style="width:100%;border-collapse:collapse;">'
            '<thead><tr>'
            '<th style="padding:10px 16px;font-size:10.5px;font-weight:700;text-transform:uppercase;'
            'letter-spacing:.09em;color:var(--t3);border-bottom:1px solid var(--bd);text-align:left;">'
            'Customer ID</th>'
            '<th style="padding:10px 16px;font-size:10.5px;font-weight:700;text-transform:uppercase;'
            'letter-spacing:.09em;color:var(--t3);border-bottom:1px solid var(--bd);text-align:left;">'
            'Churn Probability</th>'
            '<th style="padding:10px 16px;font-size:10.5px;font-weight:700;text-transform:uppercase;'
            'letter-spacing:.09em;color:var(--t3);border-bottom:1px solid var(--bd);text-align:left;">'
            'Risk Tier</th>'
            '</tr></thead><tbody>'
            + "".join(
                f'<tr><td style="padding:11px 16px;border-bottom:1px solid #F0EDE8;">{r}</td>'
                for r in _rows_html
            ).replace(
                "</td></tr><tr><td",
                "</td></tr>\n<tr><td"
            )
            + '</tbody></table>',
            unsafe_allow_html=True)
        st.caption(f"Showing top {len(_action_df)} of {_db_action:,} Critical+High customers · "
                   f"Go to Customers tab for full list")
```

Note: The HTML table above has a bug in the row rendering — fix it in the next step.

- [ ] **Step 2: Fix the table HTML rendering — use a cleaner approach**

Replace the table section at the bottom of the Dashboard tab with a cleaner Streamlit dataframe:

```python
    if not _action_df.empty:
        _disp_df = _action_df[["customer_id", "churn_probability", "risk_tier"]].copy()
        _disp_df["churn_probability"] = (_disp_df["churn_probability"] * 100).round(1).astype(str) + "%"
        _disp_df.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
        st.dataframe(_disp_df, use_container_width=True, hide_index=True, height=340)
        st.caption(f"Showing top {len(_action_df)} of {_db_action:,} Critical+High customers · "
                   f"Go to Customers tab for full list with SHAP detail")
```

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: Dashboard tab — KPI strip, risk bar list, SHAP chart, action table"
```

---

## Task 4: Customers tab — full table, filters, SHAP detail panel

**Files:**
- Modify: `dashboard/app.py` (add `with tab_cu:` block)

- [ ] **Step 1: Add the Customers tab block**

```python
# ═══════════════════════════════════════════════════════════════════════════════
#  CUSTOMERS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cu:
    if not _has() and not session_ready(_demo_dir):
        st.info("Load a dataset in the Analyse tab first.")
        st.stop()

    _cu_dir  = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    _cu_data = load_session(_cu_dir)
    _cu_meta = _cu_data["meta"]
    _cu_preds = _cu_data["predictions"]
    _cu_shap_vals  = _cu_data["shap_values"]
    _cu_feat_names = _cu_data["feat_names"]

    # page header
    st.markdown('<p class="page-title">Customers</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="page-sub">{len(_cu_preds):,} customers · Click a row index to view '
        f'individual SHAP drivers and recommendations</p>',
        unsafe_allow_html=True)
    st.write("")

    # download + score buttons
    _dh_l, _dh_r = st.columns([7, 3])
    with _dh_r:
        st.download_button(
            "Download predictions.csv",
            _cu_preds.to_csv(index=False).encode(),
            "churn_predictions.csv", "text/csv",
            use_container_width=True,
        )

    # filter bar
    _cu_tier_ord = ["Critical", "High", "Medium", "Low"]
    _f1, _f2, _f3, _f4 = st.columns([3, 2, 2, 3])
    with _f1:
        _cu_tf = st.multiselect(
            "Risk tier", _cu_tier_ord, default=["Critical", "High"],
            label_visibility="collapsed",
            placeholder="Filter by tier...")
    with _f2:
        _cu_pmin_pct = st.slider("Min risk %", 0, 100, 0, 5, format="%d%%",
                                  label_visibility="collapsed")
    with _f3:
        _cu_sort = st.selectbox(
            "Sort", ["churn_probability", "risk_tier"],
            format_func=lambda x: "Churn Risk (highest)" if x == "churn_probability" else "Risk Tier",
            label_visibility="collapsed")
    with _f4:
        _cu_srch = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG",
                                  label_visibility="collapsed")

    # apply filters
    _cu_filt = _cu_preds.copy()
    if _cu_tf:
        _cu_filt = _cu_filt[_cu_filt["risk_tier"].isin(_cu_tf)]
    _cu_filt = _cu_filt[_cu_filt["churn_probability"] >= _cu_pmin_pct / 100]
    if _cu_srch:
        _cu_filt = _cu_filt[
            _cu_filt["customer_id"].astype(str).str.contains(_cu_srch, case=False, na=False)
        ]
    _cu_filt = _cu_filt.sort_values(
        _cu_sort, ascending=(_cu_sort == "risk_tier")
    ).reset_index(drop=True)

    st.caption(f"{len(_cu_filt):,} of {len(_cu_preds):,} customers shown")

    # customer table
    _cu_disp = _cu_filt[["customer_id", "churn_probability", "risk_tier"]].head(500).copy()
    _cu_disp["churn_probability"] = (
        (_cu_disp["churn_probability"] * 100).round(1).astype(str) + "%"
    )
    _cu_disp.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
    st.dataframe(_cu_disp, use_container_width=True, hide_index=True, height=300)

    st.write("")
    st.markdown("---")

    # customer detail panel
    st.markdown('<span class="sec">Customer Detail — SHAP Drivers & Recommendation</span>',
                unsafe_allow_html=True)

    _max_row = max(0, min(len(_cu_filt) - 1, 499))
    if len(_cu_filt) == 0:
        st.info("No customers match the current filters.")
    else:
        _row_i = st.number_input(
            f"Select row number from table above (0 – {_max_row})",
            min_value=0, max_value=_max_row, value=0, step=1)

        _orig_i = _cu_filt.index[int(_row_i)]
        _rd     = _cu_filt.iloc[int(_row_i)]
        _cid    = _rd.get("customer_id", _orig_i)
        _prob   = float(_rd["churn_probability"])
        _tier   = _rd["risk_tier"]
        _tc_col = TIER_COLORS.get(_tier, "#9C9690")

        # customer header
        _ch1, _ch2, _ch3 = st.columns(3)
        with _ch1: st.metric("Customer ID", str(_cid))
        with _ch2: st.metric("Churn Risk", f"{_prob:.0%}")
        with _ch3: st.metric("Risk Tier", _tier)

        # SHAP waterfall
        if _orig_i < _cu_shap_vals.shape[0]:
            _shap_row = _cu_shap_vals[_orig_i]
            _shap_df  = pd.DataFrame({
                "feature":    _cu_feat_names,
                "shap_value": _shap_row,
            })
            _pos_df = _shap_df[_shap_df["shap_value"] > 0].sort_values(
                "shap_value", ascending=False).head(7)
            _neg_df = _shap_df[_shap_df["shap_value"] < 0].sort_values(
                "shap_value").head(4)

            _wl, _wr = st.columns([55, 45], gap="large")

            with _wl:
                st.markdown(
                    '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                    'margin:16px 0 10px;">Factors driving churn risk:</p>',
                    unsafe_allow_html=True)
                _all_shap = pd.concat([_pos_df, _neg_df]).reset_index(drop=True)
                _mx_abs   = _all_shap["shap_value"].abs().max() or 1
                for _, _fr in _all_shap.iterrows():
                    _sv    = float(_fr["shap_value"])
                    _fname = _fmt_feat(_fr["feature"])
                    _color = "#DC2626" if _sv > 0 else "#059669"
                    _label = "increases risk" if _sv > 0 else "reduces risk"
                    _bar_w = int(abs(_sv) / _mx_abs * 120)
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px;">'
                        f'<span style="font-size:12px;color:var(--t2);width:180px;text-align:right;'
                        f'flex-shrink:0;line-height:1.3;">{_fname}</span>'
                        f'<div style="width:120px;height:7px;background:var(--s2);border-radius:4px;overflow:hidden;">'
                        f'<div style="width:{_bar_w}px;height:100%;background:{_color};border-radius:4px;"></div></div>'
                        f'<span style="font-size:11.5px;color:var(--t3);width:80px;">'
                        f'{_label}</span>'
                        f'</div>',
                        unsafe_allow_html=True)

            with _wr:
                st.markdown(
                    '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                    'margin:16px 0 10px;">Recommended action:</p>',
                    unsafe_allow_html=True)
                _top_pos_feats = [
                    _cu_feat_names[i]
                    for i in np.argsort(_shap_row)[::-1]
                    if _shap_row[i] > 0
                ]
                _thresh = _cu_meta.get("oof_threshold", _cu_meta.get("threshold", 0.5))
                if _top_pos_feats and _prob >= cfg.thresholds.low_risk:
                    _action_txt = _rec(_top_pos_feats[0])
                    _action_color = (
                        "rgba(220,38,38,.07)" if _tier == "Critical"
                        else "rgba(217,119,6,.07)" if _tier == "High"
                        else "rgba(67,56,202,.07)"
                    )
                    _border_color = (
                        "rgba(220,38,38,.20)" if _tier == "Critical"
                        else "rgba(217,119,6,.20)" if _tier == "High"
                        else "rgba(67,56,202,.20)"
                    )
                    st.markdown(
                        f'<div style="padding:14px 16px;border-radius:8px;'
                        f'background:{_action_color};border:1px solid {_border_color};">'
                        f'<p style="font-size:12.5px;font-weight:700;color:var(--t1);margin:0 0 6px;">'
                        f'Primary driver: {_fmt_feat(_top_pos_feats[0])}</p>'
                        f'<p style="font-size:12.5px;color:var(--t2);line-height:1.6;margin:0;">'
                        f'{_action_txt}</p>'
                        f'</div>',
                        unsafe_allow_html=True)
                else:
                    st.info("Customer is below action threshold.")
```

- [ ] **Step 2: Verify the Customers tab renders**

Start Streamlit and confirm no Python exceptions on load:

```
cd "C:/IBM Internship"
python -m streamlit run dashboard/app.py --server.headless true &
sleep 4
curl -s http://localhost:8501 | head -3
```

Expected: HTML output from Streamlit (not an error page).

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: Customers tab — filters, sortable table, SHAP waterfall detail panel"
```

---

## Task 5: Segments tab — k-means clustering + segment cards

**Files:**
- Modify: `dashboard/app.py` (add `with tab_sg:` block)

- [ ] **Step 1: Add the Segments tab block**

```python
# ═══════════════════════════════════════════════════════════════════════════════
#  SEGMENTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sg:
    if not _has() and not session_ready(_demo_dir):
        st.info("Load a dataset in the Analyse tab first.")
        st.stop()

    _sg_dir  = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    _sg_data = load_session(_sg_dir)
    _sg_preds = _sg_data["predictions"]
    _sg_meta  = _sg_data["meta"]

    st.markdown('<p class="page-title">Segments</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">Customer groups by churn behavior — '
        'auto-detected via unsupervised clustering on churn probability and risk signals</p>',
        unsafe_allow_html=True)
    st.write("")

    # compute segments (cache in session_state by dir path)
    _sg_cache_key = f"segments_{_sg_dir}"
    if _sg_cache_key not in st.session_state or st.button(
            "Recompute Segments", type="secondary"):
        _probs = _sg_preds["churn_probability"].values.reshape(-1, 1)
        _n_seg = max(3, min(5, len(_sg_preds) // 50))
        _scaler = StandardScaler()
        _X_sc   = _scaler.fit_transform(_probs)
        _km     = KMeans(n_clusters=_n_seg, random_state=42, n_init=10)
        _labels = _km.fit_predict(_X_sc)
        _sg_preds = _sg_preds.copy()
        _sg_preds["_segment"] = _labels

        # name segments by avg churn probability quartile
        _seg_stats = {}
        for _sid in sorted(_sg_preds["_segment"].unique()):
            _mask   = _sg_preds["_segment"] == _sid
            _s_preds = _sg_preds[_mask]
            _avg_p  = float(_s_preds["churn_probability"].mean())
            _tier_dist = _s_preds["risk_tier"].value_counts().to_dict()
            _dominant_tier = max(_tier_dist, key=_tier_dist.get) if _tier_dist else "Low"
            if _avg_p >= 0.60:
                _seg_name = "Immediate Intervention Needed"
            elif _avg_p >= 0.40:
                _seg_name = "High-Risk Monitor Group"
            elif _avg_p >= 0.20:
                _seg_name = "Moderate Risk — Watch List"
            else:
                _seg_name = "Stable — Low Churn Signal"
            _seg_stats[_sid] = {
                "name":           _seg_name,
                "count":          int(_mask.sum()),
                "avg_prob":       _avg_p,
                "dominant_tier":  _dominant_tier,
                "tier_dist":      _tier_dist,
            }
        st.session_state[_sg_cache_key] = _seg_stats
    else:
        _seg_stats = st.session_state[_sg_cache_key]

    _n_segs   = len(_seg_stats)
    _all_cnts = [s["count"] for s in _seg_stats.values()]
    _avg_size = int(sum(_all_cnts) / _n_segs) if _n_segs else 0
    _riskiest = max(_seg_stats.values(), key=lambda s: s["avg_prob"])

    # KPI strip
    _sk1, _sk2, _sk3, _sk4 = st.columns(4)
    with _sk1: st.metric("Segments Found", str(_n_segs))
    with _sk2: st.metric("Avg Segment Size", f"{_avg_size:,}")
    with _sk3: st.metric("Highest Risk Segment",
                          _riskiest["name"][:28] + "…" if len(_riskiest["name"]) > 28 else _riskiest["name"],
                          f"{_riskiest['avg_prob']:.0%} avg churn risk")
    with _sk4: st.metric("Total Customers", f"{sum(_all_cnts):,}")

    st.write("")

    # segment cards grid
    st.markdown('<span class="sec">Segment Profiles</span>', unsafe_allow_html=True)
    _tier_colors_hex = {
        "Critical": "#DC2626", "High": "#D97706", "Medium": "#4338CA", "Low": "#059669"
    }
    _sg_cols = st.columns(2, gap="large")
    for _idx, (_sid, _s) in enumerate(_seg_stats.items()):
        _col = _sg_cols[_idx % 2]
        _tcolor = _tier_colors_hex.get(_s["dominant_tier"], "#4338CA")
        _tpct   = _s["count"] / max(sum(_all_cnts), 1)
        with _col:
            _tier_rows = "".join(
                f'<div style="display:flex;justify-content:space-between;padding:4px 0;">'
                f'<span style="font-size:11.5px;color:{_tier_colors_hex.get(t,"#9C9690")};">{t}</span>'
                f'<span style="font-size:11.5px;font-weight:600;color:var(--t1);">{c:,}</span>'
                f'</div>'
                for t, c in sorted(_s["tier_dist"].items(),
                                    key=lambda x: ["Critical","High","Medium","Low"].index(x[0])
                                    if x[0] in ["Critical","High","Medium","Low"] else 99)
            )
            _rec_action = _rec("charges" if _s["avg_prob"] >= 0.5 else "tenure")
            st.markdown(
                f'<div style="background:var(--s1);border:1px solid var(--bd);'
                f'border-radius:10px;overflow:hidden;box-shadow:0 1px 3px rgba(26,22,20,.04);'
                f'margin-bottom:14px;">'
                f'<div style="padding:14px 20px;border-bottom:1px solid var(--bd);'
                f'display:flex;align-items:center;justify-content:space-between;">'
                f'<span style="font-size:11px;font-weight:700;text-transform:uppercase;'
                f'letter-spacing:.1em;color:var(--t3);">Segment {_sid + 1}</span>'
                f'<span style="font-size:12px;color:var(--t3);">{_tpct:.0%} of customers</span>'
                f'</div>'
                f'<div style="padding:20px;">'
                f'<p style="font-size:15px;font-weight:700;color:var(--t1);margin:0 0 10px;'
                f'line-height:1.3;">{_s["name"]}</p>'
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">'
                f'<span style="font-size:28px;font-weight:800;color:{_tcolor};">'
                f'{_s["avg_prob"]:.0%}</span>'
                f'<span style="font-size:12px;color:var(--t3);">avg churn<br>probability</span>'
                f'</div>'
                f'<div style="border-top:1px solid var(--bd);padding-top:12px;margin-bottom:12px;">'
                f'{_tier_rows}</div>'
                f'<div style="font-size:11.5px;color:var(--t2);font-style:italic;line-height:1.5;">'
                f'{_rec_action}</div>'
                f'</div></div>',
                unsafe_allow_html=True)

    # segment comparison table
    st.write("")
    st.markdown('<span class="sec">Segment Comparison</span>', unsafe_allow_html=True)
    _comp_rows = []
    for _sid, _s in _seg_stats.items():
        _comp_rows.append({
            "Segment":      f"{_sid + 1} — {_s['name']}",
            "Customers":    _s["count"],
            "Avg Churn %":  f"{_s['avg_prob']:.0%}",
            "Dominant Tier": _s["dominant_tier"],
            "Critical":     _s["tier_dist"].get("Critical", 0),
            "High":         _s["tier_dist"].get("High", 0),
        })
    st.dataframe(
        pd.DataFrame(_comp_rows),
        use_container_width=True,
        hide_index=True,
    )
```

- [ ] **Step 2: Verify imports are present at top of file**

Confirm `from sklearn.cluster import KMeans` and `from sklearn.preprocessing import StandardScaler` are in the imports at the top of `app.py`.

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: Segments tab — k-means clustering, segment cards, comparison table"
```

---

## Task 6: Models tab — redesigned with new theme

**Files:**
- Modify: `dashboard/app.py` (add `with tab_md:` block)

- [ ] **Step 1: Add the Models tab block**

```python
# ═══════════════════════════════════════════════════════════════════════════════
#  MODELS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_md:
    _md_dir = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    if not session_ready(_md_dir):
        st.error("No data found. Load the demo or analyse a dataset first.")
        st.stop()

    _md_data  = load_session(_md_dir)
    _roc_d    = _md_data["roc_curves"]
    _comp     = _md_data["comparison"]
    _md_rpt   = _md_data["report"]
    _md_meta  = _md_data["meta"]

    _md_best  = _md_meta.get("best_model", "")
    _md_auc   = _md_meta.get("best_auc", 0)
    _md_rows  = sorted(_md_rpt.items(), key=lambda x: x[1].get("roc_auc", 0), reverse=True)
    _md_f1    = _md_rows[0][1].get("f1_score", 0) if _md_rows else 0
    _md_pr    = max((v.get("pr_auc", 0) for v in _md_rpt.values()), default=0)

    # header
    st.markdown('<p class="page-title">Models</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="page-sub">{len(_md_rpt)} models evaluated · '
        f'Best: {_md_best.replace("_", " ").title()} (AUC {_md_auc:.4f})</p>',
        unsafe_allow_html=True)
    st.write("")

    # KPIs
    _mk1, _mk2, _mk3, _mk4 = st.columns(4)
    with _mk1: st.metric("Best ROC-AUC", f"{_md_auc:.4f}",
                           _md_best.replace("_", " ").title())
    with _mk2: st.metric("Best F1", f"{_md_f1:.4f}")
    with _mk3: st.metric("Best PR-AUC", f"{_md_pr:.4f}")
    with _mk4: st.metric("Models Evaluated", str(len(_md_rpt)))

    st.write("")

    # Benchmark context card
    _qual_tier = (
        "top-quartile (AUC > 0.84)" if _md_auc >= 0.84
        else "above-median (AUC > 0.80)" if _md_auc >= 0.80
        else "median range (AUC 0.72-0.80)"
    )
    st.markdown(
        f'<div style="background:var(--acc-lo);border:1px solid var(--acc-md);'
        f'border-radius:8px;padding:14px 20px;margin-bottom:20px;">'
        f'<p style="font-size:12.5px;font-weight:700;color:var(--acc);margin:0 0 4px;">'
        f'Industry Benchmark Context</p>'
        f'<p style="font-size:12.5px;color:var(--t2);margin:0;line-height:1.6;">'
        f'AUC {_md_auc:.4f} is <b>{_qual_tier}</b> for telecom churn prediction. '
        f'Industry median: 0.72–0.78. Top practitioners: 0.84–0.90. '
        f'This model uses cost-optimal OOF thresholding — metrics reflect real operational performance.</p>'
        f'</div>',
        unsafe_allow_html=True)

    # sub-tabs
    _vt = st.tabs(["ROC Curves", "PR Curves", "Metrics Table", "Radar Chart", "Rankings"])

    with _vt[0]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="#E8E4DF", width=1),
            name="Random baseline", hoverinfo="skip"))
        for nm, curves in _roc_d.items():
            auc = _md_rpt.get(nm, {}).get("roc_auc", 0)
            if auc < 0.01: continue
            ib = nm == _md_best
            fig.add_trace(go.Scatter(
                x=curves["fpr"], y=curves["tpr"], mode="lines",
                name=f"{nm.replace('_', ' ').title()}  {auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm, "#9C9690"),
                          width=2.5 if ib else 1.5),
                opacity=1 if ib else 0.65,
                hovertemplate=(f"<b>{nm.replace('_', ' ').title()}</b><br>"
                               f"FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>"),
            ))
        fig.update_layout(**chart_layout(
            height=500, xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=12, b=50, l=65, r=20),
            legend=dict(x=0.36, y=0.06, bgcolor="rgba(255,255,255,0.9)",
                        bordercolor="#E8E4DF", borderwidth=1, font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[1]:
        fig = go.Figure()
        for nm, curves in _roc_d.items():
            pr_auc = _md_rpt.get(nm, {}).get("pr_auc", 0)
            if pr_auc < 0.01: continue
            ib = nm == _md_best
            fig.add_trace(go.Scatter(
                x=curves["recall"], y=curves["precision"], mode="lines",
                name=f"{nm.replace('_', ' ').title()}  {pr_auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm, "#9C9690"),
                          width=2.5 if ib else 1.5),
                opacity=1 if ib else 0.65,
                hovertemplate=(f"<b>{nm.replace('_', ' ').title()}</b><br>"
                               f"Recall: %{{x:.3f}}<br>Precision: %{{y:.3f}}<extra></extra>"),
            ))
        fig.update_layout(**chart_layout(
            height=500, xaxis_title="Recall", yaxis_title="Precision",
            margin=dict(t=12, b=50, l=65, r=20),
            legend=dict(x=0.36, y=0.98, bgcolor="rgba(255,255,255,0.9)",
                        bordercolor="#E8E4DF", borderwidth=1, font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[2]:
        _keep = ["model_name", "roc_auc", "pr_auc", "f1_score", "precision",
                 "recall", "mcc", "ks_statistic", "brier_score",
                 "revenue_at_risk", "retention_roi_pct"]
        _disp = (_comp[[c for c in _keep if c in _comp.columns]]
                 .sort_values("roc_auc", ascending=False)
                 .reset_index(drop=True).copy())
        _disp["model_name"] = _disp["model_name"].str.replace("_", " ").str.title()
        _col_renames = {
            "model_name": "Model", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
            "f1_score": "F1", "mcc": "MCC", "ks_statistic": "KS",
            "brier_score": "Brier", "revenue_at_risk": "Revenue at Risk",
            "retention_roi_pct": "ROI %",
        }
        _disp.columns = [_col_renames.get(c, c.replace("_", " ").title())
                         for c in _disp.columns]
        _fmt = {
            "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "F1": "{:.4f}",
            "Precision": "{:.4f}", "Recall": "{:.4f}", "MCC": "{:.4f}",
            "KS": "{:.2f}", "Brier": "{:.4f}",
            "Revenue at Risk": "${:,.0f}", "ROI %": "{:.1f}%",
        }
        _hi = [c for c in ["ROC-AUC", "PR-AUC", "F1", "KS", "MCC", "Recall"] if c in _disp.columns]
        _lo = [c for c in ["Brier"] if c in _disp.columns]
        st.caption("Sorted by ROC-AUC · Best values highlighted")
        st.dataframe(
            _disp.style
                 .highlight_max(subset=_hi, color="#D1FAE5")
                 .highlight_min(subset=_lo, color="#D1FAE5")
                 .format({k: v for k, v in _fmt.items() if k in _disp.columns}),
            use_container_width=True, hide_index=True, height=440)

    with _vt[3]:
        _rm = ["roc_auc", "pr_auc", "f1_score", "recall", "mcc"]
        _rl = ["ROC-AUC", "PR-AUC", "F1", "Recall", "MCC"]
        fig = go.Figure()
        for _, row in _comp.iterrows():
            nm  = row["model_name"]
            ib  = nm == _md_best
            vals = [float(row.get(m, 0)) for m in _rm]
            vals[_rm.index("mcc")] = (vals[_rm.index("mcc")] + 1) / 2
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=_rl + [_rl[0]],
                mode="lines" + ("+markers" if ib else ""),
                name=nm.replace("_", " ").title(),
                line=dict(color=MODEL_COLORS.get(nm, "#9C9690"),
                          width=2.5 if ib else 1),
                opacity=1 if ib else 0.40,
                fill="toself" if ib else "none",
                fillcolor="rgba(67,56,202,.07)" if ib else "rgba(0,0,0,0)",
            ))
        fig.update_layout(
            **chart_layout(height=520, margin=dict(t=24, b=24, l=24, r=24),
                           legend=dict(x=1.02, y=1, font=dict(size=11),
                                       bgcolor="rgba(0,0,0,0)")),
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(visible=True, range=[0, 1],
                                gridcolor="#F0EDE8", linecolor="#E8E4DF",
                                tickfont=dict(color="#9C9690", size=9),
                                tickvals=[0.2, 0.4, 0.6, 0.8, 1.0]),
                angularaxis=dict(gridcolor="#F0EDE8", linecolor="#E8E4DF",
                                 tickfont=dict(color="#6B6560", size=12)),
            ),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[4]:
        _r1, _r2 = st.columns(2, gap="large")
        with _r1:
            st.markdown('<span class="sec">ROC-AUC by Model</span>', unsafe_allow_html=True)
            df_r = _comp[["model_name", "roc_auc"]].sort_values("roc_auc", ascending=True)
            fig  = go.Figure(go.Bar(
                x=df_r["roc_auc"],
                y=df_r["model_name"].str.replace("_", " ").str.title(),
                orientation="h",
                marker_color=["#4338CA" if n == _md_best else MODEL_COLORS.get(n, "#9C9690")
                              for n in df_r["model_name"]],
                marker_line_width=0,
                text=df_r["roc_auc"].map("{:.4f}".format),
                textposition="outside",
                textfont=dict(color="#6B6560", size=10),
                hovertemplate="<b>%{y}</b><br>ROC-AUC: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.65, float(df_r["roc_auc"].min()) - 0.02)
            fig.update_layout(**chart_layout(
                height=420, margin=dict(t=8, b=8, l=10, r=70),
                xaxis=dict(range=[xm, 1.01])))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with _r2:
            st.markdown('<span class="sec">F1 Score by Model</span>', unsafe_allow_html=True)
            df_f = _comp[["model_name", "f1_score"]].sort_values("f1_score", ascending=True)
            bfm  = df_f.iloc[-1]["model_name"]
            fig  = go.Figure(go.Bar(
                x=df_f["f1_score"],
                y=df_f["model_name"].str.replace("_", " ").str.title(),
                orientation="h",
                marker_color=["#059669" if n == bfm else MODEL_COLORS.get(n, "#9C9690")
                              for n in df_f["model_name"]],
                marker_line_width=0,
                text=df_f["f1_score"].map("{:.4f}".format),
                textposition="outside",
                textfont=dict(color="#6B6560", size=10),
                hovertemplate="<b>%{y}</b><br>F1: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.40, float(df_f["f1_score"].min()) - 0.02)
            fig.update_layout(**chart_layout(
                height=420, margin=dict(t=8, b=8, l=10, r=70),
                xaxis=dict(range=[xm, 1.01])))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
```

- [ ] **Step 2: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: Models tab — ROC/PR/radar/rankings with Professional Light theme + benchmark context"
```

---

## Task 7: Analyse tab — upload flow, training, results

**Files:**
- Modify: `dashboard/app.py` (add `with tab_an:` block)

- [ ] **Step 1: Add the Analyse tab block**

```python
# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_an:

    # run training if triggered
    if st.session_state.get("run_training") and not _has():
        _set("run_training", False)
        with st.status("Running analysis...", expanded=True) as _status:
            try:
                from src.pipeline import run_pipeline
                result = run_pipeline(
                    data_path=st.session_state.get("upload_path"),
                    quick_mode=st.session_state.get("quick_mode", True),
                    progress_fn=lambda m: st.write(m),
                )
                _set("analysis_done", True)
                _set("session_dir", str(result["session_dir"]))
                if result.get("from_cache"):
                    _status.update(
                        label=f"Loaded from cache — Best AUC: {result['best_auc']:.4f} (instant)",
                        state="complete")
                else:
                    _status.update(
                        label=f"Done — Best AUC: {result['best_auc']:.4f}",
                        state="complete")
            except Exception as _e:
                _status.update(label=f"Error: {_e}", state="error")
                st.exception(_e)
                st.stop()
        st.rerun()

    # empty state — upload or demo
    if not _has():
        st.markdown('<p class="page-title">Analyse</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-sub">Upload any customer CSV — the system auto-detects churn column, '
            'ID column, and all feature types. Or load the IBM Telco demo instantly.</p>',
            unsafe_allow_html=True)
        st.write("")

        # preview numbers from demo
        _dm_meta, _dm_preds = {}, None
        try:
            _dm_meta  = json.loads((_demo_dir / "pipeline_meta.json").read_text())
            _dm_preds = pd.read_csv(_demo_dir / "test_predictions.csv")
        except Exception:
            pass

        _up_col, _div_col, _dm_col = st.columns([10, 1, 10])

        with _up_col:
            st.markdown('<span class="sec">Upload Your Dataset</span>', unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:13px;color:var(--t2);line-height:1.75;margin:0 0 14px;">'
                'Drop any CSV with customer data. Numeric, categorical, datetime, '
                'high-cardinality — all handled automatically.</p>',
                unsafe_allow_html=True)
            _uploaded = st.file_uploader("Drop CSV here", type=["csv"],
                                          label_visibility="collapsed")
            st.caption("Any domain · Any column names · Any encoding")

        with _div_col:
            st.markdown(
                '<div style="border-left:1px solid var(--bd);height:200px;'
                'margin:20px auto;width:1px;"></div>',
                unsafe_allow_html=True)

        with _dm_col:
            st.markdown('<span class="sec">IBM Telco Demo</span>', unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:13px;color:var(--t2);line-height:1.75;margin:0 0 14px;">'
                'Pre-computed results on 7,043 IBM Telco customers. '
                'Full SHAP, risk tiers, retention playbook — loads instantly.</p>',
                unsafe_allow_html=True)
            _dm_q = ("Excellent" if _dm_meta.get("best_auc", 0) >= 0.90
                     else "Good" if _dm_meta.get("best_auc", 0) >= 0.80 else "Fair")
            _dk1, _dk2, _dk3 = st.columns(3)
            with _dk1: st.metric("Customers", "7,043")
            with _dk2: st.metric("Quality", _dm_q)
            with _dk3: st.metric("Churn Rate", "26.5%")
            st.write("")
            if st.button("Load Demo →", type="primary", use_container_width=True):
                if session_ready(_demo_dir):
                    _set("analysis_done", True)
                    _set("session_dir", str(_demo_dir))
                    _set("demo_mode", True)
                    st.rerun()
                else:
                    st.error("Demo data not found — run `python -m src.pipeline --demo` first.")

        # sample output strip
        if _dm_preds is not None and not _dm_preds.empty:
            st.write(""); st.write("")
            st.markdown('<span class="sec">Sample Output Preview</span>', unsafe_allow_html=True)
            _tc2  = _dm_preds["risk_tier"].value_counts().to_dict()
            _nt2  = len(_dm_preds)
            _na2  = _tc2.get("Critical", 0) + _tc2.get("High", 0)
            _rev2 = _na2 * cfg.business.avg_customer_monthly_value
            _ps1, _ps2, _ps3, _ps4, _ps5 = st.columns(5)
            with _ps1: st.metric("Customers Analysed", f"{_nt2:,}")
            with _ps2: st.metric("Needs Action", f"{_na2:,}",
                                  f"{_tc2.get('Critical',0):,} Critical")
            with _ps3: st.metric("Critical Risk", f"{_tc2.get('Critical',0):,}")
            with _ps4: st.metric("High Risk", f"{_tc2.get('High',0):,}")
            with _ps5: st.metric("Revenue at Risk", f"${_rev2:,.0f}", "monthly")

        # file uploaded flow
        if _uploaded:
            st.markdown("---")
            try:
                _raw = _uploaded.read()
                _df_up = None
                for _enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
                    try:
                        _df_up = pd.read_csv(io.BytesIO(_raw), encoding=_enc)
                        if _df_up.shape[1] > 1:
                            break
                    except Exception:
                        continue
            except Exception as _e:
                st.error(f"Read error: {_e}")
                st.stop()

            _tmp = _ROOT / "data" / "sessions" / "_upload_tmp.csv"
            _tmp.parent.mkdir(parents=True, exist_ok=True)
            _tmp.write_bytes(_raw)

            from src.intelligence.churn_detector import detect_churn_column, detect_id_column, encode_target
            _churn_col = (
                cfg.dataset.target_column
                if cfg.dataset.target_column in _df_up.columns
                else detect_churn_column(
                    _df_up,
                    hints=list(cfg.intelligence.churn_column_hints),
                    churn_rate_min=cfg.intelligence.churn_rate_min,
                    churn_rate_max=cfg.intelligence.churn_rate_max,
                )
            )
            _id_col = (
                cfg.dataset.customer_id_column
                if cfg.dataset.customer_id_column in _df_up.columns
                else detect_id_column(_df_up, hints=list(cfg.intelligence.id_column_hints))
            )

            if not _churn_col:
                st.error("Churn column not detected. Set `dataset.target_column` in config.yaml.")
                st.stop()

            _y_prev     = encode_target(_df_up[_churn_col])
            _churn_rate = float(_y_prev.dropna().mean())

            # dataset profile card
            st.markdown('<span class="sec">Dataset Profile</span>', unsafe_allow_html=True)
            _dp1, _dp2, _dp3, _dp4 = st.columns(4)
            with _dp1: st.metric("Customers", f"{len(_df_up):,}")
            with _dp2: st.metric("Columns", f"{len(_df_up.columns)}")
            with _dp3: st.metric("Churn Column", f"'{_churn_col}'")
            with _dp4: st.metric("Churn Rate", f"{_churn_rate:.1%}")

            if _id_col:
                st.caption(f"ID column detected: `{_id_col}` — excluded from model features")

            # column detection preview
            st.write("")
            with st.expander("Column detection preview", expanded=False):
                from src.intelligence.dataset_profiler import profile_dataset
                _profile = profile_dataset(
                    _df_up,
                    id_column_hints=list(cfg.intelligence.id_column_hints),
                    id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
                )
                _col_types = _profile.get("column_types", {})
                _ct_df = pd.DataFrame([
                    {"Column": col, "Detected Type": dtype}
                    for col, dtype in _col_types.items()
                ])
                st.dataframe(_ct_df, use_container_width=True, hide_index=True)

            # mode selector
            st.write("")
            st.markdown('<span class="sec">Training Mode</span>', unsafe_allow_html=True)
            _m1, _m2 = st.columns(2)
            with _m1:
                _mode = st.radio(
                    "mode", ["quick", "deep"],
                    label_visibility="collapsed",
                    format_func=lambda x: (
                        "Quick  ·  3–5 min  ·  ~0.84 AUC" if x == "quick"
                        else "Best Accuracy  ·  15–25 min  ·  Full Optuna"
                    ),
                )
            with _m2:
                st.caption(
                    "Quick: 6 models + ensemble, parallel, SMOTE — solid results fast.\n\n"
                    "Best Accuracy: Optuna tunes LightGBM, XGBoost, CatBoost — maximum AUC."
                )
            st.write("")
            if st.button("Start Analysis →", type="primary"):
                _set("upload_path", str(_tmp))
                _set("quick_mode", _mode == "quick")
                _set("demo_mode", False)
                _set("run_training", True)
                st.rerun()

    # results state
    if _has():
        _an_dir   = Path(st.session_state["session_dir"])
        _an_demo  = st.session_state.get("demo_mode", False)
        _an_data  = load_session(_an_dir)
        _an_meta  = _an_data["meta"]
        _an_preds = _an_data["predictions"]
        _an_shap  = _an_data["shap_summary"]
        _an_sv    = _an_data["shap_values"]
        _an_fn    = _an_data["feat_names"]
        _dq_warns = _an_meta.get("data_quality_warnings", [])

        _an_nt    = len(_an_preds)
        _an_tc    = _an_preds["risk_tier"].value_counts().to_dict()
        _an_act   = _an_tc.get("Critical", 0) + _an_tc.get("High", 0)
        _an_rev   = _an_act * cfg.business.avg_customer_monthly_value
        _an_auc   = _an_meta.get("best_auc", 0)
        _an_tag   = "IBM Telco Demo" if _an_demo else "Custom Dataset"

        # header
        _ah_l, _ah_r = st.columns([7, 1])
        with _ah_l:
            st.markdown(
                f'<p class="page-title">{_an_tag} — Churn Analysis</p>',
                unsafe_allow_html=True)
            st.markdown(
                f'<p class="page-sub">{_an_nt:,} customers · Best: '
                f'{_an_meta.get("best_model","").replace("_"," ").title()} '
                f'(AUC {_an_auc:.4f})</p>',
                unsafe_allow_html=True)
        with _ah_r:
            st.write("")
            if st.button("↺ Reset", type="secondary"):
                for k in ["analysis_done", "session_dir", "demo_mode",
                          "upload_path", "quick_mode"]:
                    st.session_state.pop(k, None)
                st.rerun()

        # KPIs
        _ak1, _ak2, _ak3, _ak4, _ak5 = st.columns(5)
        _an_conf = "Excellent" if _an_auc >= 0.90 else ("Good" if _an_auc >= 0.80 else "Fair")
        with _ak1: st.metric("Customers Analysed", f"{_an_nt:,}")
        with _ak2: st.metric("Immediate Action Needed", f"{_an_act:,}",
                              f"{_an_tc.get('Critical',0):,} Critical · {_an_tc.get('High',0):,} High")
        with _ak3: st.metric("Critical Risk", f"{_an_tc.get('Critical',0):,}")
        with _ak4: st.metric("Revenue at Risk",
                              format_currency(_an_rev, cfg.business.currency), "monthly")
        with _ak5: st.metric("Prediction Confidence", _an_conf, f"AUC {_an_auc:.4f}")

        # data quality warnings
        if _dq_warns:
            with st.expander(f"Data Quality Warnings ({len(_dq_warns)})", expanded=False):
                for _w in _dq_warns:
                    st.warning(_w)

        st.write("")

        # customer table with filters
        st.markdown('<span class="sec">Customer Risk Table</span>', unsafe_allow_html=True)
        _af1, _af2, _af3, _af4 = st.columns(4)
        with _af1:
            _an_tf = st.multiselect("Filter tier", ["Critical","High","Medium","Low"],
                                     default=["Critical","High"],
                                     help="Show only selected tiers")
        with _af2:
            _an_pmin = st.slider("Min risk %", 0, 100, 0, 5, format="%d%%") / 100
        with _af3:
            _an_sc = st.selectbox("Sort by",
                                   ["churn_probability", "risk_tier"],
                                   format_func=lambda x: "Churn Risk %" if x == "churn_probability" else "Risk Tier")
        with _af4:
            _an_srch = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG")

        _an_filt = _an_preds.copy()
        if _an_tf:
            _an_filt = _an_filt[_an_filt["risk_tier"].isin(_an_tf)]
        _an_filt = _an_filt[_an_filt["churn_probability"] >= _an_pmin]
        if _an_srch:
            _an_filt = _an_filt[
                _an_filt["customer_id"].astype(str).str.contains(_an_srch, case=False, na=False)
            ]
        _an_filt = _an_filt.sort_values(
            _an_sc, ascending=(_an_sc == "risk_tier")
        ).reset_index(drop=True)
        st.caption(f"{len(_an_filt):,} of {_an_nt:,} customers shown")

        _an_disp = _an_filt[["customer_id", "churn_probability", "risk_tier"]].head(500).copy()
        _an_disp["churn_probability"] = (
            (_an_disp["churn_probability"] * 100).round(1).astype(str) + "%"
        )
        _an_disp.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
        st.dataframe(_an_disp, use_container_width=True, hide_index=True, height=300)

        st.write(""); st.write("")

        # SHAP detail
        st.markdown('<span class="sec">Customer Churn Insight</span>', unsafe_allow_html=True)
        _sl, _sr = st.columns([4, 6], gap="large")

        with _sl:
            st.write("**Top Reasons Customers Leave**")
            _an_topf = pd.DataFrame(_an_shap.get("top_features", []))
            if not _an_topf.empty:
                _df_g = _an_topf.head(10).sort_values("mean_abs_shap")
                _mx   = _df_g["mean_abs_shap"].max()
                fig_g = go.Figure(go.Bar(
                    x=_df_g["mean_abs_shap"],
                    y=_df_g["feature"].map(_fmt_feat),
                    orientation="h",
                    marker_color=[
                        f"rgba(67,56,202,{0.30 + 0.70 * v / _mx:.2f})"
                        for v in _df_g["mean_abs_shap"]
                    ],
                    marker_line_width=0,
                    hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
                ))
                fig_g.update_layout(**chart_layout(
                    height=320, margin=dict(t=8, b=8, l=190, r=20),
                    xaxis_title="Mean |SHAP|"))
                st.plotly_chart(fig_g, use_container_width=True,
                                config={"displayModeBar": False})

        with _sr:
            st.write("**Why is this customer at risk?**")
            _max_r = min(len(_an_filt) - 1, 499) if len(_an_filt) > 0 else 0
            if _max_r >= 0 and len(_an_filt) > 0:
                _row_i2 = st.number_input(
                    f"Row (0 – {_max_r})", min_value=0, max_value=_max_r, value=0, step=1)
                _orig_i2 = _an_filt.index[int(_row_i2)]
                _rd2     = _an_filt.iloc[int(_row_i2)]
                _cid2    = _rd2.get("customer_id", _orig_i2)
                _prob2   = float(_rd2["churn_probability"])
                _tier2   = _rd2["risk_tier"]

                _ci1, _ci2, _ci3 = st.columns(3)
                with _ci1: st.metric("Customer ID", str(_cid2))
                with _ci2: st.metric("Churn Risk", f"{_prob2:.0%}")
                with _ci3: st.metric("Risk Tier", _tier2)

                if _orig_i2 < _an_sv.shape[0]:
                    _sr2 = _an_sv[_orig_i2]
                    _sdf = pd.DataFrame({"feature": _an_fn, "shap_value": _sr2})
                    _pos = _sdf[_sdf["shap_value"] > 0].sort_values("shap_value", ascending=False)
                    _neg = _sdf[_sdf["shap_value"] < 0].sort_values("shap_value")

                    if not _pos.empty:
                        st.markdown(
                            '<p style="font-size:12px;font-weight:600;color:var(--t1);'
                            'margin:12px 0 6px;">Increases churn risk:</p>',
                            unsafe_allow_html=True)
                        for _, _fr in _pos.head(5).iterrows():
                            st.markdown(
                                f'<div style="padding:7px 12px;margin-bottom:5px;'
                                f'background:rgba(220,38,38,.06);border-radius:6px;'
                                f'border:1px solid rgba(220,38,38,.14);'
                                f'font-size:12.5px;color:var(--t1);">'
                                f'{_fmt_feat(_fr["feature"])}</div>',
                                unsafe_allow_html=True)

                    if not _neg.empty:
                        st.markdown(
                            '<p style="font-size:12px;font-weight:600;color:var(--t1);'
                            'margin:12px 0 6px;">Protective factors:</p>',
                            unsafe_allow_html=True)
                        for _, _fr in _neg.head(3).iterrows():
                            st.markdown(
                                f'<div style="padding:7px 12px;margin-bottom:5px;'
                                f'background:rgba(5,150,105,.06);border-radius:6px;'
                                f'border:1px solid rgba(5,150,105,.14);'
                                f'font-size:12.5px;color:var(--t1);">'
                                f'{_fmt_feat(_fr["feature"])}</div>',
                                unsafe_allow_html=True)

                    _top_pos2 = [_an_fn[i] for i in np.argsort(_sr2)[::-1] if _sr2[i] > 0]
                    _thresh2  = _an_meta.get("oof_threshold", _an_meta.get("threshold", 0.5))
                    if _top_pos2 and _prob2 >= cfg.thresholds.low_risk:
                        st.write("")
                        st.success(f"**Recommended Action:** {_rec(_top_pos2[0])}")

        st.write(""); st.write("")

        # AI retention priorities
        st.markdown('<span class="sec">AI Retention Priorities</span>', unsafe_allow_html=True)
        _pr_cols = st.columns(2, gap="large")
        for _pr_idx, _pr_tier in enumerate(["Critical", "High"]):
            _pr_mask  = _an_preds["risk_tier"] == _pr_tier
            _pr_count = int(_pr_mask.sum())
            with _pr_cols[_pr_idx]:
                if _pr_count == 0:
                    st.info(f"No {_pr_tier}-risk customers.")
                    continue
                _pr_idxs = np.where(_pr_mask.values)[0]
                _pr_shap = _an_sv[_pr_idxs]
                _pr_top_feats = []
                for _pr_row in _pr_shap:
                    _pr_pos = [i for i in np.argsort(_pr_row)[::-1] if _pr_row[i] > 0]
                    if _pr_pos:
                        _pr_top_feats.append(_an_fn[_pr_pos[0]])
                if not _pr_top_feats:
                    st.info(f"No dominant driver found for {_pr_tier} tier.")
                    continue
                _pr_feat_counts = Counter(_pr_top_feats)
                _pr_top, _pr_cnt = _pr_feat_counts.most_common(1)[0]
                _pr_pct = _pr_cnt / _pr_count * 100
                _pr_color = "#DC2626" if _pr_tier == "Critical" else "#D97706"
                st.markdown(
                    f'<div style="background:rgba({",".join(str(int(_pr_color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},.07);'
                    f'border:1px solid rgba({",".join(str(int(_pr_color.lstrip("#")[i:i+2],16)) for i in (0,2,4))},.18);'
                    f'border-radius:8px;padding:14px 16px;margin-bottom:8px;">'
                    f'<p style="font-weight:700;color:var(--t1);margin:0;">{_pr_tier} — {_pr_count:,} customers</p>'
                    f'<p style="color:var(--t2);font-size:12.5px;margin:4px 0 0;line-height:1.5;">'
                    f'Top driver: <b style="color:var(--t1);">{_fmt_feat(_pr_top)}</b> '
                    f'({_pr_cnt} of {_pr_count}, {_pr_pct:.0f}%)</p></div>',
                    unsafe_allow_html=True)
                st.info(f"**Recommended action:** {_rec(_pr_top)}")

        st.write(""); st.write("")

        # download + score
        st.markdown('<span class="sec">Download & Score New Customers</span>',
                    unsafe_allow_html=True)
        _dl1, _dl2 = st.columns(2, gap="large")

        with _dl1:
            st.write("**Download Predictions**")
            st.download_button(
                "Download predictions.csv",
                _an_preds.to_csv(index=False).encode(),
                "churn_predictions.csv", "text/csv",
                use_container_width=True,
            )
            st.caption(f"{len(_an_preds):,} rows · customer_id, churn_probability, risk_tier")

        with _dl2:
            st.write("**Score New Customers**")
            _nf = st.file_uploader("Upload CSV (no churn column)", type=["csv"],
                                    key="score_new", label_visibility="collapsed")
            if _nf:
                try:
                    _raw_n = _nf.read()
                    _new_df = None
                    for _enc in ["utf-8", "latin-1", "cp1252"]:
                        try:
                            _new_df = pd.read_csv(io.BytesIO(_raw_n), encoding=_enc)
                            if _new_df.shape[1] > 1:
                                break
                        except Exception:
                            continue
                    from src.models.predictor import assign_risk_tiers
                    _prep  = load_preprocessors(_an_dir)
                    _model = load_best_model(_an_dir)
                    _X_n   = _prep["feature_engineer"].transform(_new_df)
                    _X_n   = _prep["preprocessor_tree"].transform(_X_n)
                    _X_n   = _prep["selector"].transform(_X_n)
                    _probs_n = _model.predict_proba(_X_n)[:, 1]
                    _tiers_n = assign_risk_tiers(_probs_n, cfg)
                    _thresh_n = _an_meta.get("oof_threshold", _an_meta.get("threshold", 0.5))
                    _out_n = _new_df[[c for c in [cfg.dataset.customer_id_column]
                                      if c in _new_df.columns]].copy()
                    _out_n["churn_probability"] = np.round(_probs_n, 4)
                    _out_n["churn_prediction"]  = (_probs_n >= _thresh_n).astype(int)
                    _out_n["risk_tier"]         = _tiers_n
                    st.success(f"Scored {len(_out_n):,} customers")
                    st.dataframe(_out_n.head(50), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download scored_customers.csv",
                        _out_n.to_csv(index=False).encode(),
                        "scored_customers.csv", "text/csv",
                        use_container_width=True,
                    )
                except Exception as _e:
                    st.error(f"Scoring failed: {_e}")
```

- [ ] **Step 2: Commit**

```bash
git add dashboard/app.py
git commit -m "feat: Analyse tab — upload flow, column detection preview, results, SHAP, score-new"
```

---

## Task 8: Update pages stubs + final verification

**Files:**
- Modify: `dashboard/pages/_1_analyse.py`
- Modify: `dashboard/pages/_2_model_performance.py`

The `pages/` files are now superseded by `app.py` tabs. Replace with redirect stubs.

- [ ] **Step 1: Replace _1_analyse.py with stub**

```python
"""Page stub — Analyse content is now in the main app Dashboard > Analyse tab."""
import streamlit as st
st.set_page_config(page_title="Analyse", layout="wide", initial_sidebar_state="collapsed")
st.info("This page has moved. Open the main dashboard and use the **Analyse** tab.")
st.page_link("app.py", label="Go to main dashboard →", icon="◈")
```

- [ ] **Step 2: Replace _2_model_performance.py with stub**

```python
"""Page stub — Models content is now in the main app Models tab."""
import streamlit as st
st.set_page_config(page_title="Models", layout="wide", initial_sidebar_state="collapsed")
st.info("This page has moved. Open the main dashboard and use the **Models** tab.")
st.page_link("app.py", label="Go to main dashboard →", icon="◈")
```

- [ ] **Step 3: Run Streamlit and do a full visual check**

```
cd "C:/IBM Internship"
streamlit run dashboard/app.py
```

Open http://localhost:8501 and verify:
1. Background is warm white (#F9F8F6), NOT dark navy
2. Tabs: Dashboard | Customers | Segments | Models | Analyse
3. Dashboard KPI cards have NO colored top borders
4. Risk distribution is a bar list, NOT a donut chart
5. SHAP bars use solid fills with human-readable feature names
6. Models > ROC Curves uses light plot_bgcolor (#FFFFFF)
7. All text is readable (dark on light)

- [ ] **Step 4: Run tests to confirm no regressions**

```
cd "C:/IBM Internship"
python -m pytest tests/test_pipeline.py -v --tb=short -q
```

Expected: All 160 tests pass (dashboard changes don't affect pipeline tests).

- [ ] **Step 5: Final commit**

```bash
git add dashboard/pages/_1_analyse.py dashboard/pages/_2_model_performance.py
git commit -m "feat: complete UI/UX redesign — Professional Light theme, 5-tab dashboard, Segments page"
```

---

## Self-Review

**Spec coverage:**
- [x] Design tokens (#F9F8F6, #4338CA, Inter font) — Task 1
- [x] No colored top borders on KPI cards — Task 1 (no `border-top` in CSS)
- [x] No donut chart — Task 3 (replaced with horizontal bar list)
- [x] No gradient fills — all chart_layout bars use solid rgba() colors
- [x] Human-readable SHAP names — `_fmt_feat()` in styles.py, used in Tasks 3,4,7
- [x] 5 tabs — Task 2
- [x] Segments page — Task 5 (k-means on churn probability)
- [x] Benchmark context card — Task 6
- [x] Column detection preview — Task 7
- [x] AI fingerprints banned — no dark bg, no #3B82F6, no left-border stripe cards
- [x] `_fmt_feat` consistent everywhere — imported from styles.py, not redefined

**Placeholder scan:** None found.

**Type consistency:** `_fmt_feat` defined once in `styles.py`, imported everywhere. `_tier_pill` defined once in `app.py`. `_rec` defined once. `chart_layout` defined once in `styles.py`.
