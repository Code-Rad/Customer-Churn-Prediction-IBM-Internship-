"""
Page 1: Executive Summary

Shows the key headline metrics for a CRM/marketing executive:
- Churn rate trend (per risk tier)
- Revenue at risk breakdown
- Model accuracy summary (best model)
- Risk tier donut chart
"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_loader import (
    format_currency,
    load_config_obj,
    load_model_comparison,
    load_pipeline_meta,
    load_test_predictions,
    tier_color_map,
)

st.set_page_config(page_title="Executive Summary", page_icon="📈", layout="wide")
st.title("📈 Executive Summary")
st.caption("Key performance indicators for leadership and CRM strategy")
st.markdown("---")

try:
    cfg = load_config_obj()
    predictions = load_test_predictions()
    comparison = load_model_comparison()
    meta = load_pipeline_meta()
    colors = tier_color_map()
    currency = cfg.business.currency
    monthly_val = cfg.business.avg_customer_monthly_value

    total = len(predictions)
    churners = int(predictions["churn_prediction"].sum())
    churn_rate = churners / total * 100
    revenue_at_risk = churners * monthly_val
    best_auc = float(comparison.iloc[0]["roc_auc"])
    best_f1 = float(comparison.iloc[0]["f1_score"])
    best_ks = float(comparison.iloc[0]["ks_statistic"])
    best_model = meta["best_model"].replace("_", " ").title()
    success_rate = cfg.business.retention_success_rate

    # ---- KPI row ----
    st.subheader("Headline KPIs")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Customers Scored", f"{total:,}")
    k2.metric("Churn Rate", f"{churn_rate:.1f}%", f"{churners:,} customers")
    k3.metric("Monthly Revenue at Risk", format_currency(revenue_at_risk, currency))
    k4.metric("Best Model AUC", f"{best_auc:.4f}")
    k5.metric("KS Statistic", f"{best_ks:.1f}")
    st.markdown("---")

    # ---- Two-column layout ----
    left, right = st.columns([1, 1])

    # Donut chart of risk tiers
    with left:
        st.subheader("Risk Tier Distribution")
        tier_counts = predictions["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["tier", "count"]
        tier_order = ["Critical", "High", "Medium", "Low"]
        tier_counts["tier"] = pd.Categorical(tier_counts["tier"], categories=tier_order, ordered=True)
        tier_counts = tier_counts.sort_values("tier")

        fig_donut = go.Figure(go.Pie(
            labels=tier_counts["tier"],
            values=tier_counts["count"],
            hole=0.55,
            marker=dict(colors=[colors[t] for t in tier_counts["tier"]]),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} customers (%{percent})<extra></extra>",
        ))
        fig_donut.update_layout(
            showlegend=True,
            height=380,
            margin=dict(t=20, b=20, l=20, r=20),
            annotations=[dict(
                text=f"<b>{churners}</b><br>at risk",
                x=0.5, y=0.5,
                font_size=16,
                showarrow=False,
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # Revenue at risk bar chart per tier
    with right:
        st.subheader("Monthly Revenue at Risk by Tier")
        tier_order = ["Critical", "High", "Medium", "Low"]
        rev_data = []
        for tier in tier_order:
            mask = predictions["risk_tier"] == tier
            count = int(mask.sum())
            rev = count * monthly_val
            rev_data.append({"tier": tier, "count": count, "revenue": rev})

        import pandas as pd
        rev_df = pd.DataFrame(rev_data)
        fig_bar = go.Figure(go.Bar(
            x=rev_df["tier"],
            y=rev_df["revenue"],
            marker_color=[colors[t] for t in rev_df["tier"]],
            text=[format_currency(v, currency) for v in rev_df["revenue"]],
            textposition="outside",
            hovertemplate="%{x}: %{text}<extra></extra>",
        ))
        fig_bar.update_layout(
            xaxis_title="Risk Tier",
            yaxis_title=f"Monthly Revenue at Risk ({currency})",
            height=380,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # ---- Model performance summary ----
    st.subheader("Model Performance Summary")
    display_cols = ["model_name", "roc_auc", "pr_auc", "f1_score", "precision", "recall", "ks_statistic", "brier_score"]
    display_df = comparison[display_cols].copy()
    display_df.columns = ["Model", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "KS", "Brier"]
    display_df["Model"] = display_df["Model"].str.replace("_", " ").str.title()

    st.dataframe(
        display_df.style.highlight_max(
            subset=["ROC-AUC", "PR-AUC", "F1", "KS"],
            color="#d4edda",
        ).highlight_min(
            subset=["Brier"],
            color="#d4edda",
        ).format({
            "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "F1": "{:.4f}",
            "Precision": "{:.4f}", "Recall": "{:.4f}", "KS": "{:.1f}", "Brier": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ---- Business impact callout ----
    st.subheader("Estimated Retention ROI")
    high_critical = predictions[predictions["risk_tier"].isin(["High", "Critical"])]
    n_targeted = len(high_critical)
    actual_actual_churners = int(high_critical["actual_churn"].sum()) if "actual_churn" in high_critical.columns else 0
    saved_customers = int(actual_actual_churners * success_rate)
    revenue_saved = saved_customers * monthly_val * 12
    campaign_cost = n_targeted * monthly_val * 0.5
    net_roi = revenue_saved - campaign_cost

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Customers Targeted", f"{n_targeted:,}", "High + Critical tier")
    r2.metric("Est. Revenue Saved (Annual)", format_currency(revenue_saved, currency))
    r3.metric("Campaign Cost (Est.)", format_currency(campaign_cost, currency))
    r4.metric("Net ROI", format_currency(net_roi, currency),
              delta=f"{net_roi / campaign_cost * 100:.0f}%" if campaign_cost > 0 else "N/A")

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
