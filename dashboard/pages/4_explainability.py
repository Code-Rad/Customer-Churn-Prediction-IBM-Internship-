"""
Page 4: SHAP Explainability

Global model explainability using SHAP TreeExplainer values computed on
the test set. Shows:
- Global feature importance bar chart (mean |SHAP|)
- SHAP value distribution (beeswarm-style dot plot)
- Feature value vs SHAP correlation scatter
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_loader import load_shap_summary, load_shap_values

st.set_page_config(page_title="SHAP Explainability", page_icon="🔍", layout="wide")
st.title("🔍 SHAP Explainability")
st.caption(
    "TreeExplainer values computed on the held-out test set using the tuned XGBoost model. "
    "Positive SHAP = pushes toward churn. Negative SHAP = pushes away from churn."
)
st.markdown("---")

try:
    shap_summary = load_shap_summary()
    shap_vals, feat_names = load_shap_values()

    top_features_df = pd.DataFrame(shap_summary["top_features"])
    expected_val = shap_summary["expected_value"]

    st.caption(f"**Baseline prediction (expected value):** {expected_val:.4f}")

    # ---- Top N selector ----
    top_n = st.slider("Number of top features to display", min_value=5, max_value=30, value=15, step=1)

    # ---- Global importance bar chart ----
    st.subheader("Global Feature Importance (Mean |SHAP|)")
    top_df = top_features_df.head(top_n).sort_values("mean_abs_shap")

    fig_importance = go.Figure(go.Bar(
        x=top_df["mean_abs_shap"],
        y=top_df["feature"],
        orientation="h",
        marker_color="#3498DB",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig_importance.update_layout(
        xaxis_title="Mean |SHAP Value|",
        height=max(300, top_n * 25),
        margin=dict(t=10, b=40, l=220, r=20),
    )
    st.plotly_chart(fig_importance, use_container_width=True)

    st.markdown("---")

    # ---- SHAP distribution (beeswarm-style) ----
    st.subheader("SHAP Value Distribution per Feature")
    st.caption("Each point is one test customer. Spread shows how much this feature moves different customers.")

    top_feat_names = top_features_df["feature"].head(top_n).tolist()
    feat_indices = [feat_names.index(f) for f in top_feat_names if f in feat_names]

    # Build a long-form DataFrame for Plotly
    rows = []
    sample_size = min(500, shap_vals.shape[0])
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(shap_vals.shape[0], size=sample_size, replace=False)

    for fi in feat_indices:
        fname = feat_names[fi]
        for sv in shap_vals[sample_idx, fi]:
            rows.append({"feature": fname, "shap_value": float(sv)})

    dist_df = pd.DataFrame(rows)

    fig_bee = px.strip(
        dist_df,
        x="shap_value",
        y="feature",
        color="shap_value",
        color_continuous_scale=["#2ECC71", "#ECF0F1", "#E74C3C"],
        range_color=[-0.3, 0.3],
        orientation="h",
    )
    fig_bee.update_traces(marker=dict(size=4, opacity=0.5))
    fig_bee.update_layout(
        xaxis_title="SHAP Value",
        coloraxis_showscale=True,
        coloraxis_colorbar=dict(title="SHAP"),
        height=max(300, top_n * 25),
        margin=dict(t=10, b=40, l=220, r=20),
        showlegend=False,
        yaxis=dict(categoryorder="array", categoryarray=top_feat_names[::-1]),
    )
    st.plotly_chart(fig_bee, use_container_width=True)

    st.markdown("---")

    # ---- SHAP vs feature value scatter for selected feature ----
    st.subheader("Feature Value vs. SHAP Impact")
    st.caption("Select a feature to see how its raw value correlates with its SHAP contribution.")

    selected_feat = st.selectbox("Feature", options=top_feat_names, index=0)
    if selected_feat in feat_names:
        fi = feat_names.index(selected_feat)
        feat_shap = shap_vals[:, fi]

        scatter_df = pd.DataFrame({
            "shap_value": feat_shap,
            "customer": range(len(feat_shap)),
        })
        fig_scatter = px.histogram(
            scatter_df,
            x="shap_value",
            nbins=40,
            color_discrete_sequence=["#3498DB"],
            labels={"shap_value": f"SHAP value for '{selected_feat}'"},
        )
        fig_scatter.update_layout(
            height=300,
            margin=dict(t=10, b=40, l=50, r=10),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        mean_shap = float(np.abs(feat_shap).mean())
        positive_pct = float((feat_shap > 0).mean() * 100)
        st.markdown(
            f"**{selected_feat}**: mean |SHAP| = **{mean_shap:.4f}** | "
            f"pushes toward churn in **{positive_pct:.1f}%** of customers"
        )

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
