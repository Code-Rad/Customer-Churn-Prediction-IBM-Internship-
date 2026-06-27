"""
Page 5: Retention Playbook

Provides:
- Actionable retention strategy per risk tier
- Segment analysis (churn rate by contract type, tenure, charges)
- Interactive ROI calculator for a campaign budget
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_loader import (
    format_currency,
    load_config_obj,
    load_test_predictions,
    tier_color_map,
)

st.set_page_config(page_title="Retention Playbook", page_icon="🎯", layout="wide")
st.title("🎯 Retention Playbook")
st.caption("Tier-specific actions, segment analysis, and interactive ROI calculator")
st.markdown("---")

PLAYBOOK = {
    "Critical": {
        "icon": "🔴",
        "action": "Immediate personal retention call within 24 hours",
        "offer": "Loyalty discount (20–30%) + contract upgrade incentive",
        "priority": "CEO/VP escalation for high-value customers",
        "timeline": "0–24 hours",
    },
    "High": {
        "icon": "🟠",
        "action": "Proactive outreach — email + SMS within 48 hours",
        "offer": "Bundle upgrade, free month, or plan downgrade option",
        "priority": "CRM team priority queue",
        "timeline": "24–72 hours",
    },
    "Medium": {
        "icon": "🟡",
        "action": "Targeted engagement campaign — loyalty programme reminder",
        "offer": "Value-add feature trial (e.g. premium tech support)",
        "priority": "Marketing automation",
        "timeline": "Weekly cadence",
    },
    "Low": {
        "icon": "🟢",
        "action": "Routine nurture communications",
        "offer": "Referral programme, upsell opportunities",
        "priority": "Standard marketing",
        "timeline": "Monthly",
    },
}

try:
    cfg = load_config_obj()
    predictions = load_test_predictions()
    colors = tier_color_map()
    monthly_val = cfg.business.avg_customer_monthly_value
    currency = cfg.business.currency
    success_rate = cfg.business.retention_success_rate

    # ---- Playbook cards ----
    st.subheader("Action Playbook by Risk Tier")
    for tier in ["Critical", "High", "Medium", "Low"]:
        pb = PLAYBOOK[tier]
        count = int((predictions["risk_tier"] == tier).sum())
        with st.expander(f"{pb['icon']} **{tier} Risk** — {count:,} customers", expanded=(tier in ("Critical", "High"))):
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(f"**Action**\n\n{pb['action']}")
            c2.markdown(f"**Offer**\n\n{pb['offer']}")
            c3.markdown(f"**Priority**\n\n{pb['priority']}")
            c4.markdown(f"**Timeline**\n\n{pb['timeline']}")

    st.markdown("---")

    # ---- Segment analysis ----
    st.subheader("Segment Analysis")
    st.caption("Actual churn rate and predicted risk distribution across key segments")

    if "actual_churn" in predictions.columns:
        tab1, tab2 = st.tabs(["By Risk Tier", "Tier Composition"])

        with tab1:
            tier_summary = (
                predictions.groupby("risk_tier")
                .agg(
                    count=("churn_probability", "count"),
                    avg_prob=("churn_probability", "mean"),
                    actual_churn_rate=("actual_churn", "mean"),
                )
                .reindex(["Critical", "High", "Medium", "Low"])
                .dropna()
                .reset_index()
            )
            fig = px.bar(
                tier_summary,
                x="risk_tier",
                y=["avg_prob", "actual_churn_rate"],
                barmode="group",
                color_discrete_map={"avg_prob": "#3498DB", "actual_churn_rate": "#E74C3C"},
                labels={"value": "Rate", "variable": "Metric", "risk_tier": "Tier"},
            )
            fig.update_layout(height=350, margin=dict(t=10, b=40))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(tier_summary.style.format({
                "avg_prob": "{:.4f}", "actual_churn_rate": "{:.4f}",
            }), use_container_width=True, hide_index=True)

        with tab2:
            tier_counts = predictions["risk_tier"].value_counts().reset_index()
            tier_counts.columns = ["tier", "count"]
            fig2 = px.bar(
                tier_counts.sort_values("count", ascending=True),
                x="count", y="tier", orientation="h",
                color="tier",
                color_discrete_map=colors,
            )
            fig2.update_layout(height=300, showlegend=False, margin=dict(t=10, b=40, l=100))
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # ---- ROI Calculator ----
    st.subheader("Interactive Retention ROI Calculator")
    st.caption("Adjust the parameters to estimate campaign ROI for your budget.")

    calc_col1, calc_col2, calc_col3 = st.columns(3)
    with calc_col1:
        target_tiers = st.multiselect(
            "Target Tiers",
            ["Critical", "High", "Medium", "Low"],
            default=["Critical", "High"],
        )
    with calc_col2:
        custom_success_rate = st.slider(
            "Retention Success Rate",
            0.0, 1.0, float(success_rate), 0.01,
            help="% of targeted churners who are retained",
        )
    with calc_col3:
        campaign_cost_pct = st.slider(
            "Campaign Cost (% of monthly value)",
            0.0, 2.0, 0.5, 0.1,
            help="Cost per customer as fraction of avg monthly value",
        )

    targeted = predictions[predictions["risk_tier"].isin(target_tiers)] if target_tiers else predictions.head(0)
    n_targeted = len(targeted)

    if "actual_churn" in targeted.columns:
        n_true_churners = int(targeted["actual_churn"].sum())
    else:
        n_true_churners = int(targeted["churn_prediction"].sum())

    saved = int(n_true_churners * custom_success_rate)
    revenue_saved = saved * monthly_val * 12
    campaign_cost = n_targeted * monthly_val * campaign_cost_pct
    net_roi = revenue_saved - campaign_cost
    roi_pct = (net_roi / campaign_cost * 100) if campaign_cost > 0 else 0

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Customers Targeted", f"{n_targeted:,}")
    r2.metric("Estimated True Churners", f"{n_true_churners:,}")
    r3.metric("Customers Retained (Est.)", f"{saved:,}")
    r4.metric("Annual Revenue Saved", format_currency(revenue_saved, currency))
    r5.metric("Net ROI", format_currency(net_roi, currency), delta=f"{roi_pct:.0f}%")

    # Sensitivity analysis chart
    st.markdown("**Sensitivity: ROI vs. Success Rate**")
    rates = np.linspace(0, 1, 50)
    net_rois = [
        int(n_true_churners * r) * monthly_val * 12 - campaign_cost
        for r in rates
    ]
    sens_df = pd.DataFrame({"success_rate": rates, "net_roi": net_rois})
    fig_sens = px.line(
        sens_df, x="success_rate", y="net_roi",
        labels={"success_rate": "Retention Success Rate", "net_roi": f"Net ROI ({currency})"},
    )
    fig_sens.add_vline(x=custom_success_rate, line_dash="dash", line_color="red",
                       annotation_text=f"Current: {custom_success_rate:.2f}")
    fig_sens.add_hline(y=0, line_dash="dot", line_color="grey")
    fig_sens.update_layout(height=300, margin=dict(t=10, b=40))
    st.plotly_chart(fig_sens, use_container_width=True)

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
