"""
Page 3: Model Comparison

Side-by-side comparison of all 6 models:
- ROC curves (all models on one chart)
- Precision-Recall curves
- Metrics table with highlights
- Confusion matrices for best model
"""

import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    load_evaluation_report,
    load_model_comparison,
    load_pipeline_meta,
    load_roc_curves,
)

st.set_page_config(page_title="Model Comparison", page_icon="🔬", layout="wide")
st.title("🔬 Model Comparison")
st.caption("ROC curves, PR curves, and metric table for all trained models")
st.markdown("---")

# Consistent colour palette per model
MODEL_COLORS = {
    "logistic_regression": "#3498DB",
    "random_forest": "#2ECC71",
    "neural_network": "#9B59B6",
    "lightgbm": "#F39C12",
    "xgboost": "#E74C3C",
    "xgboost_tuned": "#C0392B",
    "stacked_ensemble": "#1ABC9C",
    "xgboost_calibrated": "#E67E22",
}

try:
    roc_data = load_roc_curves()
    comparison = load_model_comparison()
    report = load_evaluation_report()
    meta = load_pipeline_meta()

    # ---- ROC and PR curves ----
    left, right = st.columns(2)

    with left:
        st.subheader("ROC Curves")
        fig_roc = go.Figure()
        # Diagonal reference
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(dash="dash", color="grey", width=1),
            name="Random",
            showlegend=True,
        ))
        for model_name, curves in roc_data.items():
            auc = report.get(model_name, {}).get("roc_auc", 0)
            label = f"{model_name.replace('_', ' ').title()} (AUC={auc:.4f})"
            fig_roc.add_trace(go.Scatter(
                x=curves["fpr"],
                y=curves["tpr"],
                mode="lines",
                name=label,
                line=dict(color=MODEL_COLORS.get(model_name, "#888888"), width=2),
                hovertemplate=f"{label}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            ))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=420,
            legend=dict(x=0.55, y=0.05, font=dict(size=10)),
            margin=dict(t=10, b=40, l=50, r=10),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with right:
        st.subheader("Precision-Recall Curves")
        fig_pr = go.Figure()
        for model_name, curves in roc_data.items():
            pr_auc = report.get(model_name, {}).get("pr_auc", 0)
            label = f"{model_name.replace('_', ' ').title()} (PR-AUC={pr_auc:.4f})"
            fig_pr.add_trace(go.Scatter(
                x=curves["recall"],
                y=curves["precision"],
                mode="lines",
                name=label,
                line=dict(color=MODEL_COLORS.get(model_name, "#888888"), width=2),
                hovertemplate=f"{label}<br>Recall: %{{x:.3f}}<br>Precision: %{{y:.3f}}<extra></extra>",
            ))
        fig_pr.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=420,
            legend=dict(x=0.35, y=0.95, font=dict(size=10)),
            margin=dict(t=10, b=40, l=50, r=10),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("---")

    # ---- Full metrics table ----
    st.subheader("Full Metrics Comparison")
    metrics_cols = [
        "model_name", "roc_auc", "pr_auc", "f1_score",
        "precision", "recall", "mcc", "ks_statistic", "brier_score",
        "revenue_at_risk", "retention_roi_net", "retention_roi_pct",
    ]
    display = comparison[[c for c in metrics_cols if c in comparison.columns]].copy()
    display["model_name"] = display["model_name"].str.replace("_", " ").str.title()
    display.columns = [
        c.replace("_", " ").title() for c in display.columns
    ]

    st.dataframe(
        display.style
        .highlight_max(
            subset=["Roc Auc", "Pr Auc", "F1 Score", "Ks Statistic", "Mcc"],
            color="#d4edda",
        )
        .highlight_min(subset=["Brier Score"], color="#d4edda")
        .format({
            "Roc Auc": "{:.4f}", "Pr Auc": "{:.4f}", "F1 Score": "{:.4f}",
            "Precision": "{:.4f}", "Recall": "{:.4f}", "Mcc": "{:.4f}",
            "Ks Statistic": "{:.1f}", "Brier Score": "{:.4f}",
            "Revenue At Risk": "${:,.0f}",
            "Retention Roi Net": "${:,.0f}", "Retention Roi Pct": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ---- Radar chart ----
    st.subheader("Model Capability Radar")
    radar_metrics = ["roc_auc", "pr_auc", "f1_score", "recall", "mcc"]
    radar_labels = ["ROC-AUC", "PR-AUC", "F1", "Recall", "MCC"]

    fig_radar = go.Figure()
    for _, row in comparison.iterrows():
        name = row["model_name"]
        values = [float(row.get(m, 0)) for m in radar_metrics]
        # Normalise MCC from [-1,1] to [0,1]
        mcc_idx = radar_metrics.index("mcc")
        values[mcc_idx] = (values[mcc_idx] + 1) / 2

        fig_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=radar_labels + [radar_labels[0]],
            mode="lines+markers",
            name=name.replace("_", " ").title(),
            line=dict(color=MODEL_COLORS.get(name, "#888888")),
        ))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=450,
        showlegend=True,
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
