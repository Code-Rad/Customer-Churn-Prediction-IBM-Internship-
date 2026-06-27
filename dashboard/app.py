"""
Streamlit entry point for the Customer Churn Prediction Dashboard.

Launch with:
    streamlit run dashboard/app.py

The dashboard uses Streamlit's multi-page app feature. Pages are in
dashboard/pages/ and are automatically discovered by Streamlit.
This file sets the global page config and renders the home/welcome screen.
"""

import streamlit as st
from dashboard.data_loader import (
    load_model_comparison,
    load_pipeline_meta,
    load_test_predictions,
    load_config_obj,
    format_currency,
    tier_color_map,
)

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Sidebar branding ----
st.sidebar.title("📊 Churn Prediction")
st.sidebar.caption("IBM Internship Project #23 — AIML")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Navigate using the pages above.**\n\n"
    "All predictions are from the IBM Telco dataset."
)

# ---- Home page ----
st.title("Customer Churn Prediction System")
st.caption("IBM Innovation Center for Education · UPES × Phemesoft, 2026")
st.markdown("---")

try:
    cfg = load_config_obj()
    predictions = load_test_predictions()
    comparison = load_model_comparison()
    meta = load_pipeline_meta()

    total = len(predictions)
    churners = int(predictions["churn_prediction"].sum())
    churn_rate = churners / total * 100
    revenue_at_risk = churners * cfg.business.avg_customer_monthly_value
    best_auc = float(comparison.iloc[0]["roc_auc"])
    best_model = meta["best_model"].replace("_", " ").title()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Customers Scored", f"{total:,}")
    col2.metric("Predicted Churners", f"{churners:,}", f"{churn_rate:.1f}% of base")
    col3.metric(
        "Revenue at Risk (Monthly)",
        format_currency(revenue_at_risk, cfg.business.currency),
    )
    col4.metric("Best Model ROC-AUC", f"{best_auc:.4f}", f"{best_model}")

    st.markdown("---")

    # Risk tier breakdown
    st.subheader("Risk Distribution")
    tier_counts = predictions["risk_tier"].value_counts()
    colors = tier_color_map()
    tier_order = ["Critical", "High", "Medium", "Low"]

    cols = st.columns(4)
    for i, tier in enumerate(tier_order):
        count = int(tier_counts.get(tier, 0))
        pct = count / total * 100
        cols[i].metric(
            f"{tier} Risk",
            f"{count:,}",
            f"{pct:.1f}%",
            delta_color="inverse" if tier in ("High", "Critical") else "normal",
        )

    st.markdown("---")
    st.markdown(
        "**Navigate the sidebar pages to explore:**\n"
        "- **1 Executive Summary** — headline KPIs and churn rate trends\n"
        "- **2 Customer Risk Table** — sortable list with per-customer SHAP drill-down\n"
        "- **3 Model Comparison** — ROC curves and metrics for all 6 models\n"
        "- **4 SHAP Explainability** — global feature importance and beeswarm plot\n"
        "- **5 Retention Playbook** — actions per tier and ROI calculator\n"
        "- **6 Score New Customers** — upload a CSV and download predictions"
    )

except FileNotFoundError:
    st.warning(
        "Pipeline artefacts not found. Run the training pipeline first:\n\n"
        "```\npython -m src.pipeline\n```"
    )
