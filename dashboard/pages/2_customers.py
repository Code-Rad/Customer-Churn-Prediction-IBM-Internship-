"""
Page 2: Customer Risk Table

Sortable, filterable table of all scored customers with their churn
probability, risk tier, and binary prediction. Click any row to see
a per-customer SHAP waterfall breakdown explaining why they're at risk.
"""

import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    load_shap_values,
    load_test_predictions,
    tier_color_map,
)

st.set_page_config(page_title="Customer Risk Table", page_icon="👥", layout="wide")
st.title("👥 Customer Risk Table")
st.caption("Sortable, filterable view of all scored customers with SHAP explanations")
st.markdown("---")

try:
    predictions = load_test_predictions()
    shap_vals, feat_names = load_shap_values()
    colors = tier_color_map()

    # ---- Filters ----
    col1, col2, col3 = st.columns(3)
    with col1:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["Critical", "High", "Medium", "Low"],
            default=["Critical", "High"],
        )
    with col2:
        prob_min = st.slider("Min Churn Probability", 0.0, 1.0, 0.0, 0.01)
    with col3:
        sort_col = st.selectbox("Sort by", ["churn_probability", "risk_tier"], index=0)

    filtered = predictions.copy()
    if tier_filter:
        filtered = filtered[filtered["risk_tier"].isin(tier_filter)]
    filtered = filtered[filtered["churn_probability"] >= prob_min]
    filtered = filtered.sort_values(sort_col, ascending=False).reset_index(drop=True)

    st.markdown(f"**Showing {len(filtered):,} of {len(predictions):,} customers**")

    # Colour the risk tier column
    def highlight_tier(row):
        tier = row["risk_tier"]
        col = colors.get(tier, "#ffffff")
        return [f"background-color: {col}22" if c == "risk_tier" else "" for c in row.index]

    display_cols = ["customer_id", "churn_probability", "churn_prediction", "risk_tier"]
    if "actual_churn" in filtered.columns:
        display_cols.append("actual_churn")

    styled = (
        filtered[display_cols]
        .head(500)  # cap display at 500 rows for performance
        .style
        .apply(highlight_tier, axis=1)
        .format({"churn_probability": "{:.4f}"})
    )

    st.dataframe(styled, use_container_width=True, hide_index=True, height=400)

    st.markdown("---")

    # ---- Per-customer SHAP drill-down ----
    st.subheader("Per-Customer SHAP Explanation")
    st.caption("Enter a row number from the table above (0-indexed) to see why that customer is at risk.")

    max_idx = len(filtered) - 1
    row_idx = st.number_input(
        f"Row index (0 – {min(max_idx, 499)})",
        min_value=0,
        max_value=min(max_idx, 499),
        value=0,
        step=1,
    )

    if st.button("Show SHAP Explanation") or True:
        # Map filtered row back to original predictions index for SHAP lookup
        orig_idx = filtered.index[int(row_idx)]

        customer_id = filtered.iloc[int(row_idx)].get("customer_id", orig_idx)
        prob = float(filtered.iloc[int(row_idx)]["churn_probability"])
        tier = filtered.iloc[int(row_idx)]["risk_tier"]

        st.markdown(f"**Customer:** `{customer_id}` | **Tier:** {tier} | **Churn Probability:** {prob:.4f}")

        # SHAP waterfall for this customer
        shap_row = shap_vals[orig_idx]
        shap_df = pd.DataFrame({
            "feature": feat_names,
            "shap_value": shap_row,
        }).sort_values("shap_value", key=abs, ascending=False).head(15)

        fig = go.Figure(go.Bar(
            x=shap_df["shap_value"],
            y=shap_df["feature"],
            orientation="h",
            marker_color=["#E74C3C" if v > 0 else "#2ECC71" for v in shap_df["shap_value"]],
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        fig.update_layout(
            title=f"Top 15 SHAP Drivers — Customer {customer_id}",
            xaxis_title="SHAP Value (positive = pushes toward churn)",
            yaxis=dict(autorange="reversed"),
            height=450,
            margin=dict(t=40, b=40, l=220, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Red bars push the prediction toward churn. "
            "Green bars push it away from churn."
        )

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
