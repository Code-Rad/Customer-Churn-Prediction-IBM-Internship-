"""Design system — CHURN·AI Instrument theme (warm neutral + dark teal #006D64)."""
from __future__ import annotations


def get_css() -> str:
    return """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── DESIGN TOKENS — INSTRUMENT ── */
:root {
  --bg:      #F7F6F4;
  --s1:      #FFFFFF;
  --s2:      #F0F0EE;
  --s3:      #E8E8E6;
  --bd:      #E2E2DF;
  --bd2:     #D0D0CD;
  --t1:      #111110;
  --t2:      #6E6E6C;
  --t3:      #9C9C9A;
  --t4:      #C8C8C6;
  --acc:     #006D64;
  --acc-lo:  rgba(0,109,100,.06);
  --acc-md:  rgba(0,109,100,.14);
  --acc-hi:  rgba(0,109,100,.22);
  --crit:    #C73535;
  --high:    #C87020;
  --med:     #006D64;
  --low:     #286E4C;
  --crit-lo: rgba(199,53,53,.08);
  --high-lo: rgba(200,112,32,.08);
  --med-lo:  rgba(0,109,100,.08);
  --low-lo:  rgba(40,110,76,.08);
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

/* ── TABS ── */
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
  border-radius: 5px !important;
  padding: 20px 22px !important;
  box-shadow: 0 1px 3px rgba(17,17,16,.04) !important;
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
  border-radius: 5px !important;
  font-weight: 600 !important;
  font-size: 12.5px !important;
  padding: 8px 18px !important;
  letter-spacing: 0 !important;
  transition: background .12s !important;
}
.stButton > button:hover { background: #005550 !important; }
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
  border-radius: 5px !important;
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
  border-radius: 5px !important;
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
  border-radius: 6px !important;
}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background: var(--s1) !important;
  border-color: var(--bd) !important;
  border-radius: 5px !important;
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
  border-radius: 5px !important;
  overflow: hidden !important;
}

/* ── ALERTS ── */
[data-testid="stAlert"] {
  background: var(--s1) !important;
  border: 1px solid var(--bd) !important;
  border-radius: 6px !important;
  font-size: 13px !important;
  font-family: 'Inter', system-ui, sans-serif !important;
  color: var(--t1) !important;
}
[data-testid="stSuccess"] {
  background: rgba(40,110,76,.07) !important;
  border-color: rgba(40,110,76,.22) !important;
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
  border-radius: 6px !important;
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
  font-size: 10.5px; font-weight: 700; color: var(--t3);
  text-transform: uppercase; letter-spacing: .11em;
  padding-bottom: 10px; margin-bottom: 14px;
  border-bottom: 1px solid var(--bd);
}
.tier-pill {
  display: inline-block;
  font-size: 10px; font-weight: 700; letter-spacing: .05em;
  padding: 3px 9px; border-radius: 3px;
  text-transform: uppercase; white-space: nowrap;
}
.tc { background: rgba(199,53,53,.08);  color: var(--crit); border: 1px solid rgba(199,53,53,.18); }
.th { background: rgba(200,112,32,.08); color: var(--high); border: 1px solid rgba(200,112,32,.18); }
.tm { background: var(--acc-lo);        color: var(--acc);  border: 1px solid var(--acc-md); }
.tl { background: rgba(40,110,76,.08);  color: var(--low);  border: 1px solid rgba(40,110,76,.18); }
</style>"""


def chart_layout(**kw) -> dict:
    """Plotly layout defaults — Instrument theme."""
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, system-ui, sans-serif", color="#9C9C9A", size=12),
        xaxis=dict(
            gridcolor="#F0F0EE", linecolor="#E2E2DF", zerolinecolor="#E2E2DF",
            tickfont=dict(color="#9C9C9A", size=11),
            title_font=dict(color="#6E6E6C"),
        ),
        yaxis=dict(
            gridcolor="#F0F0EE", linecolor="#E2E2DF", zerolinecolor="#E2E2DF",
            tickfont=dict(color="#9C9C9A", size=11),
            title_font=dict(color="#6E6E6C"),
        ),
        margin=dict(t=32, b=44, l=60, r=20),
        hoverlabel=dict(
            bgcolor="#FFFFFF", font_color="#111110",
            bordercolor="#E2E2DF", font_size=12,
            font_family="Inter, system-ui, sans-serif",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#6E6E6C", size=11),
        ),
    )
    base.update(kw)
    return base


MODEL_COLORS = {
    "logistic_regression":  "#6E6E6C",
    "random_forest":        "#286E4C",
    "neural_network":       "#7C3AED",
    "lightgbm":             "#C87020",
    "lightgbm_tuned":       "#A85F18",
    "xgboost":              "#C73535",
    "xgboost_tuned":        "#951F1F",
    "catboost":             "#006D64",
    "catboost_tuned":       "#005550",
    "stacked_ensemble":     "#0369A1",
    "xgboost_calibrated":   "#BE123C",
}

TIER_COLORS = {
    "Critical": "#C73535",
    "High":     "#C87020",
    "Medium":   "#006D64",
    "Low":      "#286E4C",
}

_FEAT_MAP = {
    "tenure":                                "Customer Tenure",
    "MonthlyCharges":                        "Monthly Charges",
    "TotalCharges":                          "Total Charges",
    "MonthlyCharges__spend_per_tenure":      "Spend per Tenure Month",
    "Contract_Month-to-month":               "Month-to-Month Contract",
    "Contract_Two year":                     "Two-Year Contract",
    "Contract_One year":                     "One-Year Contract",
    "InternetService_Fiber optic":           "Fiber Optic Internet",
    "InternetService_No":                    "No Internet Service",
    "OnlineSecurity_No":                     "No Online Security",
    "OnlineSecurity_Yes":                    "Has Online Security",
    "TechSupport_No":                        "No Tech Support",
    "TechSupport_Yes":                       "Has Tech Support",
    "OnlineBackup_No":                       "No Online Backup",
    "PaymentMethod_Electronic check":        "Electronic Check Payment",
    "PaymentMethod_Credit card (automatic)": "Auto Credit Card Payment",
    "PaperlessBilling_Yes":                  "Paperless Billing",
    "Dependents_No":                         "No Dependents",
    "Partner_No":                            "No Partner",
    "MultipleLines_No":                      "Single Phone Line",
    "SeniorCitizen":                         "Senior Citizen",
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
