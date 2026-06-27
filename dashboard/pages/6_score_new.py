"""
Page 6: Score New Customers

Upload a CSV of new customers in the same format as the IBM Telco dataset
(with or without the Churn column). The pipeline preprocesses them and
returns churn probabilities, risk tiers, and a downloadable results CSV.

Required columns in the uploaded CSV:
    Same 19 feature columns as the training set (customerID optional,
    Churn column is ignored if present).
"""

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data_loader import (
    format_currency,
    load_best_model,
    load_config_obj,
    load_pipeline_meta,
    load_preprocessors,
    tier_color_map,
)
from src.models.predictor import assign_risk_tiers, get_tier_summary

st.set_page_config(page_title="Score New Customers", page_icon="🆕", layout="wide")
st.title("🆕 Score New Customers")
st.caption("Upload a CSV of new customers to get churn predictions and risk tiers")
st.markdown("---")

REQUIRED_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges",
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def _preprocess_upload(df: pd.DataFrame, prep_bundle: dict, cfg) -> tuple:
    """
    Run the same feature engineering + preprocessing as the training pipeline.

    Returns:
        Tuple of (X_processed numpy array, customer_ids list).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.data.preprocessor import _fix_known_issues

    # Strip irrelevant columns
    id_col = cfg.dataset.customer_id_column
    target_col = cfg.dataset.target_column

    customer_ids = df[id_col].astype(str).tolist() if id_col in df.columns else [str(i) for i in range(len(df))]
    X = df.drop(columns=[id_col, target_col], errors="ignore")

    # Fix known issues (TotalCharges, SeniorCitizen)
    X = _fix_known_issues(X)

    # Feature engineering with fitted transformer
    fe = prep_bundle["feature_engineer"]
    X_fe = fe.transform(X)

    # Preprocessing
    prep = prep_bundle["preprocessor_tree"]
    X_proc = prep.transform(X_fe)

    return X_proc, customer_ids


try:
    cfg = load_config_obj()
    prep_bundle = load_preprocessors()
    model = load_best_model()
    meta = load_pipeline_meta()
    colors = tier_color_map()
    threshold = meta.get("threshold", 0.5)

    st.info(
        f"Using model: **{meta['best_model'].replace('_', ' ').title()}** "
        f"| Decision threshold: **{threshold:.4f}** (cost-optimal)"
    )

    # ---- Template download ----
    with st.expander("Download CSV template"):
        template_df = pd.DataFrame(columns=["customerID"] + REQUIRED_COLS)
        template_csv = template_df.to_csv(index=False)
        st.download_button(
            "Download blank template",
            data=template_csv,
            file_name="new_customers_template.csv",
            mime="text/csv",
        )
        st.caption(f"Required columns: {', '.join(REQUIRED_COLS)}")

    # ---- File upload ----
    st.subheader("Upload Customer Data")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(raw_df):,} rows**, **{len(raw_df.columns)} columns**")

        # Validate required columns
        missing_cols = [c for c in REQUIRED_COLS if c not in raw_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()

        with st.spinner("Scoring customers..."):
            X_proc, customer_ids = _preprocess_upload(raw_df, prep_bundle, cfg)
            probs = model.predict_proba(X_proc)[:, 1]
            predictions = (probs >= threshold).astype(int)
            tiers = assign_risk_tiers(probs, cfg)

        results_df = pd.DataFrame({
            "customer_id": customer_ids,
            "churn_probability": probs.round(4),
            "churn_prediction": predictions,
            "risk_tier": tiers,
        })

        st.success(f"Scored {len(results_df):,} customers successfully!")

        # ---- KPI summary ----
        st.markdown("---")
        st.subheader("Scoring Summary")
        total = len(results_df)
        churners = int(predictions.sum())
        churn_rate = churners / total * 100
        rev_at_risk = churners * cfg.business.avg_customer_monthly_value

        k1, k2, k3 = st.columns(3)
        k1.metric("Predicted Churners", f"{churners:,}", f"{churn_rate:.1f}%")
        k2.metric("Revenue at Risk (Monthly)", format_currency(rev_at_risk, cfg.business.currency))
        k3.metric("Customers Scored", f"{total:,}")

        # Risk tier breakdown chart
        tier_sum = get_tier_summary(results_df)
        fig = px.bar(
            tier_sum,
            x="risk_tier", y="count",
            color="risk_tier",
            color_discrete_map=colors,
            text="count",
            labels={"risk_tier": "Tier", "count": "Customers"},
        )
        fig.update_layout(showlegend=False, height=280, margin=dict(t=10, b=40))
        st.plotly_chart(fig, use_container_width=True)

        # ---- Results table preview ----
        st.markdown("---")
        st.subheader("Results Preview")
        st.dataframe(
            results_df.head(100).style.format({"churn_probability": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        # ---- Download ----
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Predictions CSV",
            data=csv_bytes,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )

    else:
        st.markdown(
            "Upload a CSV with the customer features listed below to get started.\n\n"
            f"**Required columns:** {', '.join(REQUIRED_COLS)}"
        )

except FileNotFoundError:
    st.error("Pipeline artefacts not found. Run `python -m src.pipeline` first.")
