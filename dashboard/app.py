"""Customer Churn Prediction System — single-page application"""
from __future__ import annotations
import io, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from dashboard.data_loader import (
    format_currency, get_demo_dir, load_best_model, load_config_obj,
    load_preprocessors, load_session, session_ready,
    load_registry_for_active_session,
)
from dashboard.styles import MODEL_COLORS, TIER_COLORS, chart_layout, get_css
from src.models.registry import compare_to_active, promote_version

# ── setup ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Churn Prediction System", page_icon="◈",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(get_css(), unsafe_allow_html=True)

# Fix Streamlit's injected green/red delta badge colors —
# override to neutral so they don't clash with the dark theme
st.markdown("""
<style>
/* Neutralise delta badge pill colors injected by Streamlit */
[data-testid="stMetricDelta"] > div {
    background-color: transparent !important;
    color: #3E4D5C !important;
}
[data-testid="stMetricDelta"] svg {
    display: none !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    color: #3E4D5C !important;
    font-size: 0.72rem !important;
}
</style>
""", unsafe_allow_html=True)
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
    return f"Schedule a personal outreach call — this customer's '{feature.replace('_',' ')}' profile shows elevated churn risk."

def _set(k, v): st.session_state[k] = v
def _has() -> bool:
    return (st.session_state.get("analysis_done") and
            st.session_state.get("session_dir") and
            session_ready(Path(st.session_state["session_dir"])))

# ── brand bar ─────────────────────────────────────────────────────────────────
bl, br = st.columns([6, 4])
with bl:
    st.markdown(
        '<p style="font-size:0.72rem;font-weight:800;letter-spacing:0.22em;'
        'text-transform:uppercase;color:#00C2D4;margin:0;padding:6px 0 14px;">CHURN AI</p>',
        unsafe_allow_html=True)
with br:
    st.markdown(
        '<p style="font-size:0.69rem;color:#3E4D5C;text-align:right;margin:0;'
        'padding:6px 0 14px;letter-spacing:0.03em;">'
        'IBM Innovation Center &nbsp;·&nbsp; UPES × Phemesoft &nbsp;·&nbsp; 2026</p>',
        unsafe_allow_html=True)

# ── navigation ────────────────────────────────────────────────────────────────
tab_ov, tab_an, tab_md, tab_ver = st.tabs(
    ["  Overview  ", "  Analyse  ", "  Model Performance  ", "  Versions  "]
)


# ═══════════════════════════════════════════════════════════════════════════════
#  OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ov:
    # ── resolve data source: active session > demo > empty state ─────────────
    _ov_session_active = _has()
    _ov_demo_available = session_ready(_demo_dir)

    if _ov_session_active:
        _ov_dir      = Path(st.session_state["session_dir"])
        _ov_is_demo  = st.session_state.get("demo_mode", False)
        _ov_src_label = "IBM Telco Demo" if _ov_is_demo else f"Session: {_ov_dir.name}"
    elif _ov_demo_available:
        _ov_dir      = _demo_dir
        _ov_is_demo  = True
        _ov_src_label = "IBM Telco Demo (pre-computed)"
    else:
        # No session, no demo — show empty state
        st.markdown(
            '<div style="padding:80px 0;text-align:center;">'
            '<p style="font-size:1.1rem;color:#3E4D5C;margin-bottom:10px;">No analysis loaded yet.</p>'
            '<p style="font-size:0.82rem;color:#3E4D5C;">Go to the <b style="color:#00C2D4;">Analyse</b> tab '
            'to upload your dataset or load the IBM Telco demo.</p>'
            '</div>',
            unsafe_allow_html=True)
        st.stop()

    ov_meta, ov_rpt, ov_shap, ov_preds = {}, {}, {}, pd.DataFrame()
    try:
        ov_data  = load_session(_ov_dir)
        ov_meta  = ov_data["meta"]
        ov_rpt   = ov_data["report"]
        ov_shap  = ov_data["shap_summary"]
        ov_preds = ov_data["predictions"]
    except Exception: pass

    ov_best = ov_meta.get("best_model","xgboost_tuned")
    ov_auc  = ov_meta.get("best_auc", 0.8481)
    ov_tc   = ov_preds["risk_tier"].value_counts().to_dict() if not ov_preds.empty else {}
    ov_nt   = ov_meta.get("n_test", 1409)
    ov_nr   = ov_meta.get("n_train", 5634)
    ov_nm   = ov_best.replace("_"," ").title()
    ov_crit = ov_tc.get("Critical",0); ov_high = ov_tc.get("High",0)
    ov_rev  = (ov_crit + ov_high) * cfg.business.avg_customer_monthly_value

    # ── source label ──────────────────────────────────────────────────────────
    _badge_color = "#00C2D4" if _ov_is_demo else "#22D57A"
    st.markdown(
        f'<p style="font-size:0.68rem;color:#3E4D5C;margin:0 0 10px;letter-spacing:0.04em;">'
        f'Showing results for: <span style="color:{_badge_color};font-weight:600;">'
        f'{_ov_src_label}</span></p>',
        unsafe_allow_html=True)

    # ── stats band ────────────────────────────────────────────────────────────
    def _stat(label, value, sub, color="#EDF0F5"):
        return (
            f'<div style="flex:1;padding:16px 22px;border-right:1px solid #1E2538;background:#111520;min-width:0;">'
            f'<div style="font-size:0.59rem;font-weight:700;text-transform:uppercase;letter-spacing:0.11em;color:#3E4D5C;margin-bottom:6px;">{label}</div>'
            f'<div style="font-size:1.65rem;font-weight:700;color:{color};font-variant-numeric:tabular-nums;line-height:1;white-space:nowrap;">{value}</div>'
            f'<div style="font-size:0.68rem;color:#3E4D5C;margin-top:5px;">{sub}</div>'
            f'</div>'
        )
    _ov_qual = "Excellent" if ov_auc >= 0.90 else ("Good" if ov_auc >= 0.80 else "Fair")
    st.markdown(
        '<div style="display:flex;border:1px solid #1E2538;border-radius:7px;overflow:hidden;margin-bottom:30px;">'
        + _stat("Customers Analysed", f"{ov_nt:,}", f"{ov_nr:,} used for training")
        + _stat("Critical + High Risk", f"{ov_crit+ov_high:,}", "customers need action", "#EF4444")
        + f'<div style="flex:1;padding:16px 22px;background:#111520;min-width:0;">'
        + f'<div style="font-size:0.59rem;font-weight:700;text-transform:uppercase;letter-spacing:0.11em;color:#3E4D5C;margin-bottom:6px;">Revenue at Risk</div>'
        + f'<div style="font-size:1.65rem;font-weight:700;color:#F0B429;font-variant-numeric:tabular-nums;line-height:1;">${ov_rev:,.0f}</div>'
        + f'<div style="font-size:0.68rem;color:#3E4D5C;margin-top:5px;">{(ov_crit+ov_high)/max(ov_nt,1):.1%} high-risk customers</div>'
        + '</div>'
        + _stat("Model Quality", _ov_qual, f"AUC {ov_auc:.4f} · {ov_nm.replace('_',' ').title()}")
        + '</div>',
        unsafe_allow_html=True,
    )

    # ── tiers | top churn reasons ──────────────────────────────────────────────
    ov_l, ov_r = st.columns([42, 58], gap="large")

    with ov_l:
        st.markdown('<span class="sec">Customer Risk Breakdown</span>', unsafe_allow_html=True)
        tier_ord = ["Critical","High","Medium","Low"]
        tot = sum(ov_tc.get(t,0) for t in tier_ord) or 1
        for tier in tier_ord:
            cnt = ov_tc.get(tier,0); pct = cnt/tot; col = TIER_COLORS[tier]
            w   = max(4, int(pct*100))
            st.markdown(
                f'<div style="margin-bottom:15px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px;">'
                f'<span style="font-size:0.74rem;font-weight:600;color:{col};letter-spacing:0.04em;">{tier}</span>'
                f'<span style="font-size:0.71rem;color:#7A8898;font-variant-numeric:tabular-nums;">{cnt:,} &nbsp; {pct:.1%}</span>'
                f'</div>'
                f'<div style="height:4px;background:#1E2538;border-radius:3px;">'
                f'<div style="width:{w}%;height:100%;background:{col};border-radius:3px;opacity:0.75;"></div>'
                f'</div></div>',
                unsafe_allow_html=True)

    with ov_r:
        st.markdown('<span class="sec">Top Reasons Customers Leave</span>', unsafe_allow_html=True)
        top_f = ov_shap.get("top_features",[])
        if top_f:
            df_s = pd.DataFrame(top_f).head(8).sort_values("mean_abs_shap")
            mx   = df_s["mean_abs_shap"].max()
            fig_s = go.Figure(go.Bar(
                x=df_s["mean_abs_shap"],
                y=df_s["feature"].str.replace("_"," ").str.replace("  "," "),
                orientation="h",
                marker_color=[f"rgba(0,194,212,{0.28+0.72*v/mx:.2f})" for v in df_s["mean_abs_shap"]],
                marker_line_width=0,
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            ))
            fig_s.update_layout(**chart_layout(
                height=310, margin=dict(t=4,b=4,l=160,r=12),
                xaxis=dict(gridcolor="#1E2538",linecolor="#28334A",zerolinecolor="#28334A",
                           tickfont=dict(color="#3E4D5C",size=9),title_font=dict(color="#3E4D5C")),
                yaxis=dict(gridcolor="#1E2538",linecolor="#28334A",zerolinecolor="#28334A",
                           tickfont=dict(color="#7A8898",size=10),title_font=dict(color="#7A8898")),
            ))
            st.plotly_chart(fig_s, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_an:

    # ── training ──────────────────────────────────────────────────────────────
    if st.session_state.get("run_training") and not _has():
        _set("run_training", False)
        with st.status("Running analysis...", expanded=True) as status:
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
                    status.update(
                        label=f"Loaded from cache — Best AUC: {result['best_auc']:.4f} "
                              f"(this dataset was already trained — results loaded instantly)",
                        state="complete")
                else:
                    status.update(label=f"Done — Best AUC: {result['best_auc']:.4f}", state="complete")
            except Exception as e:
                status.update(label=f"Error: {e}", state="error"); st.exception(e); st.stop()
        st.rerun()

    # ── empty state ───────────────────────────────────────────────────────────
    if not _has():
        st.write("")
        # preview numbers from demo
        _dm, _dp = {}, None
        try:
            _dm = json.loads((_demo_dir / "pipeline_meta.json").read_text())
            _dp = pd.read_csv(_demo_dir / "test_predictions.csv")
        except Exception: pass

        up_col, div_col, dm_col = st.columns([10, 1, 10])

        with up_col:
            st.markdown('<span class="sec">Upload Your Dataset</span>', unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:0.82rem;color:#7A8898;line-height:1.75;margin:0 0 14px;">'
                'Drop any CSV with customer data. The system auto-detects the churn column, '
                'ID column, and handles every column type automatically — numeric, categorical, '
                'datetime, missing values, high-cardinality encodings.'
                '</p>', unsafe_allow_html=True)
            uploaded = st.file_uploader("Drop CSV here", type=["csv"],
                                        label_visibility="collapsed")
            st.caption("Any domain · Any column names · Any encoding")

        with div_col:
            st.markdown(
                '<div style="border-left:1px solid #1E2538;height:200px;'
                'margin:20px auto;width:1px;"></div>',
                unsafe_allow_html=True)

        with dm_col:
            st.markdown('<span class="sec">IBM Telco Demo</span>', unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:0.82rem;color:#7A8898;line-height:1.75;margin:0 0 14px;">'
                'Pre-computed results on 7,043 IBM Telco customers. '
                'Full SHAP explanations, risk tiers, and retention playbook — loads instantly.'
                '</p>', unsafe_allow_html=True)
            dm1, dm2, dm3 = st.columns(3)
            with dm1: st.metric("Customers", "7,043")
            _dm_conf = "Excellent" if _dm.get("best_auc",0)>=0.90 else ("Good" if _dm.get("best_auc",0)>=0.80 else "Fair")
            with dm2: st.metric("Prediction Quality", _dm_conf)
            with dm3: st.metric("Churn Rate", "26.5%")
            st.write("")
            if st.button("Load Demo →", type="primary", use_container_width=True):
                if session_ready(_demo_dir):
                    _set("analysis_done", True); _set("session_dir", str(_demo_dir))
                    _set("demo_mode", True); st.rerun()
                else:
                    st.error("Demo data not found — run `python -m src.pipeline --demo` first.")

        # sample output strip
        if _dp is not None and not _dp.empty:
            st.write(""); st.write("")
            st.markdown('<span class="sec">Sample Output Preview</span>', unsafe_allow_html=True)
            _tc2   = _dp["risk_tier"].value_counts().to_dict()
            _nt2   = len(_dp)
            _na2   = _tc2.get("Critical", 0) + _tc2.get("High", 0)
            _rev2  = _na2 * cfg.business.avg_customer_monthly_value
            s1,s2,s3,s4,s5 = st.columns(5)
            with s1: st.metric("Customers Analysed", f"{_nt2:,}")
            with s2: st.metric("Needs Action", f"{_na2:,}",
                                f"{_tc2.get('Critical',0):,} Critical · {_tc2.get('High',0):,} High")
            with s3: st.metric("Critical Risk", f"{_tc2.get('Critical',0):,}")
            with s4: st.metric("High Risk", f"{_tc2.get('High',0):,}")
            with s5: st.metric("Revenue at Risk", f"${_rev2:,.0f}", "monthly")

        # ── file uploaded flow ─────────────────────────────────────────────────
        if uploaded:
            st.markdown("---")
            try:
                raw   = uploaded.read(); df_up = None
                for enc in ["utf-8","utf-8-sig","latin-1","cp1252"]:
                    try:
                        df_up = pd.read_csv(io.BytesIO(raw), encoding=enc)
                        if df_up.shape[1] > 1: break
                    except Exception: continue
            except Exception as e:
                st.error(f"Read error: {e}"); st.stop()

            tmp = _ROOT / "data" / "sessions" / "_upload_tmp.csv"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(raw)

            from src.intelligence.churn_detector import detect_churn_column, detect_id_column, encode_target
            churn_col = (cfg.dataset.target_column if cfg.dataset.target_column in df_up.columns
                         else detect_churn_column(df_up,
                             hints=list(cfg.intelligence.churn_column_hints),
                             churn_rate_min=cfg.intelligence.churn_rate_min,
                             churn_rate_max=cfg.intelligence.churn_rate_max))
            id_col = (cfg.dataset.customer_id_column if cfg.dataset.customer_id_column in df_up.columns
                      else detect_id_column(df_up, hints=list(cfg.intelligence.id_column_hints)))

            if not churn_col:
                st.error("Churn column not detected. Set `dataset.target_column` in config.yaml."); st.stop()

            y_prev     = encode_target(df_up[churn_col])
            churn_rate = float(y_prev.dropna().mean())

            st.markdown('<span class="sec">Dataset Profile</span>', unsafe_allow_html=True)
            d1,d2,d3,d4 = st.columns(4)
            with d1: st.metric("Customers", f"{len(df_up):,}")
            with d2: st.metric("Columns",   f"{len(df_up.columns)}")
            with d3: st.metric("Churn Column", f"'{churn_col}'")
            with d4: st.metric("Churn Rate",   f"{churn_rate:.1%}")
            if id_col: st.caption(f"ID column detected: `{id_col}` — excluded from features")

            st.write("")
            st.markdown('<span class="sec">Training Mode</span>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            with m1:
                mode = st.radio("mode", ["quick","deep"], label_visibility="collapsed",
                                format_func=lambda x: (
                                    "Quick  ·  3–5 min  ·  ~0.84 AUC" if x=="quick"
                                    else "Best Accuracy  ·  15–25 min  ·  Full Optuna"))
            with m2:
                st.caption("Quick: 6 models + ensemble, parallel, SMOTE — solid results fast.\n\n"
                           "Best Accuracy: Optuna tunes LightGBM, XGBoost, CatBoost — maximum AUC.")
            st.write("")
            if st.button("Start Analysis", type="primary"):
                _set("upload_path", str(tmp)); _set("quick_mode", mode=="quick")
                _set("demo_mode", False); _set("run_training", True); st.rerun()

    # ── results state ─────────────────────────────────────────────────────────
    if _has():
        session_dir = Path(st.session_state["session_dir"])
        demo_mode   = st.session_state.get("demo_mode", False)
        data        = load_session(session_dir)
        meta        = data["meta"]; preds = data["predictions"]
        shap_sum    = data["shap_summary"]; shap_vals = data["shap_values"]
        feat_names  = data["feat_names"]

        def _fmt_feat(name):
            parts = name.split("__")
            return ": ".join(" ".join(w[0].upper()+w[1:] if w else "" for w in p.split("_")) for p in parts)

        n_total   = len(preds)
        tier_ct   = preds["risk_tier"].value_counts().to_dict()
        tier_ord  = ["Critical","High","Medium","Low"]
        n_action  = tier_ct.get("Critical", 0) + tier_ct.get("High", 0)
        rev_risk  = n_action * cfg.business.avg_customer_monthly_value

        # header
        rh_l, rh_r = st.columns([7,1])
        with rh_l:
            tag = "IBM Telco Demo" if demo_mode else "Custom Dataset"
            st.markdown(
                f'<p style="font-size:1.35rem;font-weight:700;color:#EDF0F5;'
                f'letter-spacing:-0.02em;margin:0;">{tag} — Churn Analysis</p>',
                unsafe_allow_html=True)
            st.markdown(
                f'<p style="font-size:0.78rem;color:#3E4D5C;margin:3px 0 18px;">'
                f'{n_total:,} customers &nbsp;·&nbsp; Best: '
                f'{meta.get("best_model","").replace("_"," ").title()} '
                f'(AUC {meta.get("best_auc",0):.4f})</p>', unsafe_allow_html=True)
        with rh_r:
            st.write("")
            if st.button("↺ Reset", type="secondary"):
                for k in ["analysis_done","session_dir","demo_mode","upload_path","quick_mode"]:
                    st.session_state.pop(k, None)
                st.rerun()

        # KPIs
        k1,k2,k3,k4,k5 = st.columns(5)
        _conf_label = "Excellent" if meta.get("best_auc",0) >= 0.90 else ("Good" if meta.get("best_auc",0) >= 0.80 else "Fair")
        with k1: st.metric("Customers Analysed", f"{n_total:,}")
        with k2: st.metric("Immediate Action Needed", f"{n_action:,}",
                            f"{tier_ct.get('Critical',0):,} Critical · {tier_ct.get('High',0):,} High Risk")
        with k3: st.metric("Critical Risk", f"{tier_ct.get('Critical',0):,}",
                            f"+ {tier_ct.get('High',0):,} High Risk")
        with k4: st.metric("Revenue at Risk", format_currency(rev_risk, cfg.business.currency), "Monthly")
        with k5: st.metric("Prediction Confidence", _conf_label, f"AUC {meta.get('best_auc',0):.4f}")

        st.write(""); st.write("")

        # customer table
        st.markdown('<span class="sec">Customer Risk Table</span>', unsafe_allow_html=True)
        f1,f2,f3,f4 = st.columns(4)
        with f1: tf    = st.multiselect("Risk tier", tier_ord, default=["Critical","High"])
        with f2: _pmin_pct = st.slider("Min churn risk", 0, 100, 0, 5, format="%d%%"); pmin = _pmin_pct / 100
        with f3: sc    = st.selectbox("Sort by", ["churn_probability","risk_tier"])
        with f4: _srch = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG")

        filt = preds.copy()
        if tf:    filt = filt[filt["risk_tier"].isin(tf)]
        filt = filt[filt["churn_probability"] >= pmin]
        if _srch: filt = filt[filt["customer_id"].astype(str).str.contains(_srch, case=False, na=False)]
        filt = filt.sort_values(sc, ascending=(sc=="risk_tier")).reset_index(drop=True)
        st.caption(f"{len(filt):,} of {n_total:,} customers shown")

        dcols = ["customer_id","churn_probability","risk_tier"]
        if "actual_churn" in filt.columns: dcols.append("actual_churn")

        def _hl(row):
            c = TIER_COLORS.get(row["Risk Tier"],"")
            return [f"color:{c};font-weight:600" if col=="Risk Tier" else "" for col in row.index]

        _disp = filt[dcols].head(500).copy()
        _disp["churn_probability"] = (_disp["churn_probability"] * 100).round(1).astype(str) + "%"
        _disp.columns = ["Customer ID", "Churn Risk", "Risk Tier"] + (["Actual Churn"] if "actual_churn" in dcols else [])
        st.dataframe(
            _disp.style.apply(_hl, axis=1),
            use_container_width=True, hide_index=True, height=300,
        )

        st.write(""); st.write("")

        # risk distribution
        st.markdown('<span class="sec">Risk Distribution</span>', unsafe_allow_html=True)
        rc1, rc2 = st.columns([4, 6], gap="large")

        with rc1:
            tc_vals = [tier_ct.get(t,0) for t in tier_ord]
            ttl = sum(tc_vals) or 1
            fig_d = go.Figure(go.Pie(
                labels=tier_ord, values=tc_vals,
                marker_colors=[TIER_COLORS[t] for t in tier_ord],
                hole=0.60, textinfo="percent+label",
                textfont=dict(size=12,color="#EDF0F5"),
                hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
            ))
            fig_d.add_annotation(text=f"<b>{ttl:,}</b>", x=0.5, y=0.55,
                                  font=dict(size=20,color="#EDF0F5"), showarrow=False)
            fig_d.add_annotation(text="total", x=0.5, y=0.42,
                                  font=dict(size=11,color="#7A8898"), showarrow=False)
            fig_d.update_layout(**chart_layout(height=270, showlegend=False,
                                               margin=dict(t=8,b=8,l=8,r=8)))
            st.plotly_chart(fig_d, use_container_width=True)

        with rc2:
            st.markdown('<p style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#3E4D5C;margin-bottom:12px;">What each tier means</p>', unsafe_allow_html=True)
            tier_desc = {
                "Critical": ("Probability > 70%", "Immediate action needed — at very high risk of leaving this month."),
                "High":     ("Probability 40–70%", "Strong churn signals — proactive outreach recommended within 72 hours."),
                "Medium":   ("Probability 20–40%", "Moderate risk — enroll in loyalty programme or targeted nudge campaign."),
                "Low":      ("Probability < 20%",  "Stable customers — routine communications and upsell opportunities."),
            }
            for tier in tier_ord:
                prob_range, desc = tier_desc[tier]
                col_c = TIER_COLORS[tier]
                cnt   = tier_ct.get(tier, 0)
                st.markdown(
                    f'<div style="border-left:3px solid {col_c};padding:7px 12px;margin-bottom:8px;background:#111520;border-radius:0 5px 5px 0;">'
                    f'<span style="font-size:0.76rem;font-weight:700;color:{col_c};">{tier}</span>'
                    f'<span style="font-size:0.72rem;color:#3E4D5C;margin-left:8px;">{prob_range} · {cnt:,} customers</span>'
                    f'<p style="font-size:0.72rem;color:#7A8898;margin:3px 0 0;line-height:1.4;">{desc}</p>'
                    f'</div>', unsafe_allow_html=True)

        st.write(""); st.write("")

        # Customer insight
        st.markdown('<span class="sec">Customer Churn Insight</span>', unsafe_allow_html=True)
        sL, sR = st.columns([4,6], gap="large")

        with sL:
            st.write("**Top Reasons Customers Leave**")
            top_f = pd.DataFrame(shap_sum.get("top_features",[]))
            if not top_f.empty:
                df_g = top_f.head(10).sort_values("mean_abs_shap")
                mx   = df_g["mean_abs_shap"].max()
                fig_g = go.Figure(go.Bar(
                    x=df_g["mean_abs_shap"],
                    y=df_g["feature"].str.replace("_"," ").str.replace("  "," "),
                    orientation="h",
                    marker_color=[f"rgba(0,194,212,{0.30+0.70*v/mx:.2f})" for v in df_g["mean_abs_shap"]],
                    marker_line_width=0,
                    hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
                ))
                fig_g.update_layout(**chart_layout(height=320, margin=dict(t=8,b=8,l=160,r=20),
                                                    xaxis_title="Importance"))
                st.plotly_chart(fig_g, use_container_width=True)

        with sR:
            st.write("**Why is this customer at risk?**")
            max_r = min(len(filt)-1, 499) if len(filt) > 0 else 0
            if max_r >= 0 and len(filt) > 0:
                row_i  = st.number_input(f"Select row from the table above (0 – {max_r})",
                                          min_value=0, max_value=max_r, value=0, step=1)
                orig_i = filt.index[int(row_i)]; rd = filt.iloc[int(row_i)]
                cid    = rd.get("customer_id", orig_i)
                prob   = float(rd["churn_probability"]); tier = rd["risk_tier"]
                tier_c = TIER_COLORS.get(tier, "#7A8898")

                ci1,ci2,ci3 = st.columns(3)
                with ci1: st.metric("Customer ID", str(cid))
                with ci2: st.metric("Churn Risk", f"{prob:.0%}")
                with ci3: st.metric("Risk Tier", tier)

                if orig_i < shap_vals.shape[0]:
                    shap_row = shap_vals[orig_i]
                    shap_df  = pd.DataFrame({"feature": feat_names, "shap_value": shap_row})
                    pos_df   = shap_df[shap_df["shap_value"] > 0].sort_values("shap_value", ascending=False)
                    neg_df   = shap_df[shap_df["shap_value"] < 0].sort_values("shap_value")

                    st.write("")
                    if not pos_df.empty:
                        st.markdown('<p style="font-size:0.76rem;font-weight:600;color:#EDF0F5;margin:0 0 6px;">Factors increasing churn risk:</p>', unsafe_allow_html=True)
                        for _, frow in pos_df.head(5).iterrows():
                            plain = _fmt_feat(frow["feature"])
                            st.markdown(
                                f'<div style="padding:6px 12px;margin-bottom:5px;border-left:3px solid #EF4444;'
                                f'background:#1a1014;border-radius:0 5px 5px 0;font-size:0.82rem;color:#EDF0F5;">🔴 {plain}</div>',
                                unsafe_allow_html=True)

                    if not neg_df.empty:
                        st.markdown('<p style="font-size:0.76rem;font-weight:600;color:#EDF0F5;margin:10px 0 6px;">Protective factors:</p>', unsafe_allow_html=True)
                        for _, frow in neg_df.head(3).iterrows():
                            plain = _fmt_feat(frow["feature"])
                            st.markdown(
                                f'<div style="padding:6px 12px;margin-bottom:5px;border-left:3px solid #22D57A;'
                                f'background:#0f1a12;border-radius:0 5px 5px 0;font-size:0.82rem;color:#EDF0F5;">🟢 {plain}</div>',
                                unsafe_allow_html=True)

                    top_pos = [feat_names[i] for i in np.argsort(shap_row)[::-1] if shap_row[i]>0]
                    if top_pos and prob >= cfg.thresholds.low_risk:
                        st.write("")
                        st.success(f"**Recommended Action:** {_rec(top_pos[0])}")

        st.write(""); st.write("")

        # ── AI Retention Priorities ──────────────────────────────────────────
        st.markdown('<span class="sec">AI Retention Priorities</span>',
                    unsafe_allow_html=True)
        st.caption(
            "Most common primary churn driver per tier, "
            "with recommended action for your retention team."
        )

        _priority_cols = st.columns(2, gap="large")
        for _col_idx, _tier in enumerate(["Critical", "High"]):
            _tier_mask = preds["risk_tier"] == _tier
            _tier_count = int(_tier_mask.sum())
            with _priority_cols[_col_idx]:
                if _tier_count == 0:
                    st.info(f"No {_tier}-risk customers in this dataset.")
                    continue

                _tier_indices = np.where(_tier_mask.values)[0]
                _tier_shap = shap_vals[_tier_indices]

                _top_features_per_cust = []
                for _row in _tier_shap:
                    _pos_idx = [i for i in np.argsort(_row)[::-1] if _row[i] > 0]
                    if _pos_idx:
                        _top_features_per_cust.append(feat_names[_pos_idx[0]])

                if not _top_features_per_cust:
                    st.info(f"No dominant positive driver found for {_tier} tier.")
                    continue

                from collections import Counter as _Counter
                _feat_counts = _Counter(_top_features_per_cust)
                _top_feat, _top_count = _feat_counts.most_common(1)[0]
                _top_pct = _top_count / _tier_count * 100

                _tier_color = "#EF4444" if _tier == "Critical" else "#F07B39"
                st.markdown(
                    f'<div style="border-left:3px solid {_tier_color};'
                    f'padding:10px 14px;border-radius:0 6px 6px 0;'
                    f'background:#111520;margin-bottom:8px;">'
                    f'<p style="font-weight:700;color:#EDF0F5;margin:0;">'
                    f'{_tier} — {_tier_count:,} customers</p>'
                    f'<p style="color:#8B949E;font-size:0.78rem;margin:4px 0;">'
                    f'Top driver: <b style="color:#EDF0F5;">'
                    f'{_top_feat.replace("_"," ")}</b> '
                    f'({_top_count} of {_tier_count} customers, {_top_pct:.0f}%)</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                _action = _rec(_top_feat)
                st.info(f"**Recommended action:** {_action}")

        st.write(""); st.write("")

        # download + score
        st.markdown('<span class="sec">Download & Score New Customers</span>', unsafe_allow_html=True)
        dl1, dl2 = st.columns(2, gap="large")

        with dl1:
            st.write("**Download Predictions**")
            st.download_button("Download predictions.csv",
                               preds.to_csv(index=False).encode(),
                               "churn_predictions.csv", "text/csv",
                               use_container_width=True)
            st.caption(f"{len(preds):,} rows · customer_id, churn_probability, churn_prediction, risk_tier")

        with dl2:
            st.write("**Score New Customers**")
            nf = st.file_uploader("Upload CSV (no churn column)", type=["csv"],
                                   key="score_new", label_visibility="collapsed")
            if nf:
                try:
                    raw_n = nf.read(); new_df = None
                    for enc in ["utf-8","latin-1","cp1252"]:
                        try:
                            new_df = pd.read_csv(io.BytesIO(raw_n), encoding=enc)
                            if new_df.shape[1] > 1: break
                        except Exception: continue
                    from src.models.predictor import assign_risk_tiers
                    prep  = load_preprocessors(session_dir)
                    model = load_best_model(session_dir)
                    X_ = prep["feature_engineer"].transform(new_df)
                    X_ = prep["preprocessor_tree"].transform(X_)
                    X_ = prep["selector"].transform(X_)
                    probs  = model.predict_proba(X_)[:,1]
                    tiers_ = assign_risk_tiers(probs, cfg)
                    thresh = meta.get("oof_threshold", meta.get("threshold", 0.5))
                    out    = new_df[[c for c in [cfg.dataset.customer_id_column] if c in new_df.columns]].copy()
                    out["churn_probability"] = np.round(probs,4)
                    out["churn_prediction"]  = (probs>=thresh).astype(int)
                    out["risk_tier"]         = tiers_
                    st.success(f"Scored {len(out):,} customers")
                    st.dataframe(out.head(50), use_container_width=True, hide_index=True)
                    st.download_button("Download scored_customers.csv",
                                       out.to_csv(index=False).encode(),
                                       "scored_customers.csv", "text/csv",
                                       use_container_width=True)
                except Exception as e:
                    st.error(f"Scoring failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_md:
    # resolve data
    _ms = st.session_state.get("session_dir")
    if _ms and session_ready(Path(_ms)):
        md_dir = Path(_ms); md_demo = st.session_state.get("demo_mode", False)
    else:
        md_dir = _demo_dir; md_demo = True

    if not session_ready(md_dir):
        st.error("No data found. Load the demo or analyse a dataset first.")
        st.stop()

    md_data = load_session(md_dir)
    roc_d   = md_data["roc_curves"]
    comp    = md_data["comparison"]
    md_rpt  = md_data["report"]
    md_meta = md_data["meta"]

    md_best = md_meta.get("best_model","")
    md_auc  = md_meta.get("best_auc", 0)
    md_rows = sorted(md_rpt.items(), key=lambda x: x[1].get("roc_auc",0), reverse=True)
    md_f1   = md_rows[0][1].get("f1_score",0) if md_rows else 0
    md_pr   = max((v.get("pr_auc",0) for v in md_rpt.values()), default=0)
    md_rec  = max((v.get("recall",0) for v in md_rpt.values()), default=0)

    # header row
    mh_l, mh_r = st.columns([7,1])
    with mh_l:
        src = "IBM Telco Demo" if md_demo else f"Session: {md_dir.name}"
        st.markdown(
            f'<p style="font-size:1.35rem;font-weight:700;color:#EDF0F5;'
            f'letter-spacing:-0.02em;margin:0;">Model Performance</p>',
            unsafe_allow_html=True)
        st.markdown(
            f'<p style="font-size:0.78rem;color:#3E4D5C;margin:3px 0 18px;">'
            f'{src} &nbsp;·&nbsp; {len(md_rpt)} models &nbsp;·&nbsp; '
            f'Best: {md_best.replace("_"," ").title()} (AUC {md_auc:.4f})</p>',
            unsafe_allow_html=True)
    with mh_r:
        if md_demo:
            st.markdown('<div style="text-align:right;padding-top:8px;">'
                        '<span class="badge-cy">Demo</span></div>',
                        unsafe_allow_html=True)

    # KPIs
    mk1,mk2,mk3,mk4,mk5 = st.columns(5)
    with mk1: st.metric("Best ROC-AUC", f"{md_auc:.4f}", md_best.replace("_"," ").title())
    with mk2: st.metric("Best F1", f"{md_f1:.4f}")
    with mk3: st.metric("Best PR-AUC", f"{md_pr:.4f}")
    with mk4: st.metric("Best Recall", f"{md_rec:.4f}")
    with mk5: st.metric("Models", str(len(md_rpt)), "evaluated")

    st.write(""); st.write("")

    # view tabs
    _vt = st.tabs(["ROC Curves", "PR Curves", "Metrics Table", "Radar Chart", "Rankings"])

    with _vt[0]:  # ROC Curves
      if True:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                 line=dict(dash="dash",color="#28334A",width=1),
                                 name="Random baseline",hoverinfo="skip"))
        for nm, curves in roc_d.items():
            auc = md_rpt.get(nm,{}).get("roc_auc",0)
            if auc < 0.01: continue  # skip calibrated wrappers with no independent ROC data
            ib = nm==md_best
            fig.add_trace(go.Scatter(
                x=curves["fpr"],y=curves["tpr"],mode="lines",
                name=f"{nm.replace('_',' ').title()}  {auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm,"#7A8898"),width=2.5 if ib else 1.5),
                opacity=1 if ib else 0.65,
                hovertemplate=f"<b>{nm.replace('_',' ').title()}</b><br>FPR:%{{x:.3f}}<br>TPR:%{{y:.3f}}<extra></extra>",
            ))
        fig.update_layout(**chart_layout(
            height=520, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            margin=dict(t=12,b=50,l=65,r=20),
            legend=dict(x=0.36,y=0.06,bgcolor="rgba(17,21,32,0.85)",
                        bordercolor="#1E2538",borderwidth=1,font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True)

    with _vt[1]:  # PR Curves
      if True:
        fig = go.Figure()
        for nm, curves in roc_d.items():
            pr_auc = md_rpt.get(nm,{}).get("pr_auc",0)
            if pr_auc < 0.01: continue  # skip calibrated wrappers
            ib = nm==md_best
            fig.add_trace(go.Scatter(
                x=curves["recall"],y=curves["precision"],mode="lines",
                name=f"{nm.replace('_',' ').title()}  {pr_auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm,"#7A8898"),width=2.5 if ib else 1.5),
                opacity=1 if ib else 0.65,
                hovertemplate=f"<b>{nm.replace('_',' ').title()}</b><br>Recall:%{{x:.3f}}<br>Precision:%{{y:.3f}}<extra></extra>",
            ))
        fig.update_layout(**chart_layout(
            height=520, xaxis_title="Recall", yaxis_title="Precision",
            margin=dict(t=12,b=50,l=65,r=20),
            legend=dict(x=0.36,y=0.98,bgcolor="rgba(17,21,32,0.85)",
                        bordercolor="#1E2538",borderwidth=1,font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True)

    with _vt[2]:  # Metrics Table
      if True:
        keep = ["model_name","roc_auc","pr_auc","f1_score","precision","recall",
                "mcc","ks_statistic","brier_score","threshold_f1_optimal",
                "revenue_at_risk","retention_roi_pct"]
        disp = (comp[[c for c in keep if c in comp.columns]]
                .sort_values("roc_auc",ascending=False).reset_index(drop=True).copy())
        disp["model_name"] = disp["model_name"].str.replace("_"," ").str.title()
        disp.columns = [c.replace("_"," ").title() for c in disp.columns]
        _col_names = {
            "Roc Auc": "ROC-AUC", "Pr Auc": "PR-AUC", "F1 Score": "F1",
            "Mcc": "MCC", "Ks Statistic": "KS Statistic", "Brier Score": "Brier Score",
            "Threshold F1 Optimal": "Threshold", "Revenue At Risk": "Revenue at Risk",
            "Retention Roi Pct": "Retention ROI %", "Model Name": "Model",
        }
        disp.columns = [_col_names.get(c, c) for c in disp.columns]
        fmt = {"ROC-AUC":"{:.4f}","PR-AUC":"{:.4f}","F1":"{:.4f}",
               "Precision":"{:.4f}","Recall":"{:.4f}","MCC":"{:.4f}",
               "KS Statistic":"{:.2f}","Brier Score":"{:.4f}",
               "Threshold":"{:.4f}","Revenue at Risk":"${:,.0f}",
               "Retention ROI %":"{:.1f}%"}
        hi = ["ROC-AUC","PR-AUC","F1","KS Statistic","MCC","Recall","Precision"]
        lo = ["Brier Score"]
        vf = {k:v for k,v in fmt.items() if k in disp.columns}
        vh = [c for c in hi if c in disp.columns]
        vl = [c for c in lo if c in disp.columns]
        st.caption("Sorted by ROC-AUC · Green = best in column")
        st.dataframe(
            disp.style.highlight_max(subset=vh,color="#0F2A1A")
                      .highlight_min(subset=vl,color="#0F2A1A")
                      .format(vf),
            use_container_width=True, hide_index=True, height=440)

    with _vt[3]:  # Radar Chart
      if True:
        rm = ["roc_auc","pr_auc","f1_score","recall","mcc"]
        rl = ["ROC-AUC","PR-AUC","F1","Recall","MCC"]
        fig = go.Figure()
        for _, row in comp.iterrows():
            nm  = row["model_name"]; ib = nm==md_best
            vals = [float(row.get(m,0)) for m in rm]
            vals[rm.index("mcc")] = (vals[rm.index("mcc")]+1)/2
            fig.add_trace(go.Scatterpolar(
                r=vals+[vals[0]], theta=rl+[rl[0]], mode="lines"+("+markers" if ib else ""),
                name=nm.replace("_"," ").title(),
                line=dict(color=MODEL_COLORS.get(nm,"#7A8898"),width=2.5 if ib else 1),
                opacity=1 if ib else 0.45,
                fill="toself" if ib else "none",
                fillcolor="rgba(0,194,212,0.05)" if ib else "rgba(0,0,0,0)",
            ))
        fig.update_layout(
            **chart_layout(
                height=540, margin=dict(t=24,b=24,l=24,r=24),
                legend=dict(x=1.02,y=1,font=dict(size=11,color="#7A8898"),bgcolor="rgba(0,0,0,0)"),
            ),
            polar=dict(
                bgcolor="rgba(17,21,32,0.6)",
                radialaxis=dict(visible=True,range=[0,1],gridcolor="#1E2538",
                                linecolor="#1E2538",tickfont=dict(color="#3E4D5C",size=9),
                                tickvals=[0.2,0.4,0.6,0.8,1.0]),
                angularaxis=dict(gridcolor="#1E2538",linecolor="#1E2538",
                                 tickfont=dict(color="#7A8898",size=12)),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    with _vt[4]:  # Rankings
      if True:
        r1, r2 = st.columns(2, gap="large")
        with r1:
            st.write("**ROC-AUC by Model**")
            df_r = comp[["model_name","roc_auc"]].sort_values("roc_auc",ascending=True)
            fig  = go.Figure(go.Bar(
                x=df_r["roc_auc"],
                y=df_r["model_name"].str.replace("_"," ").str.title(),
                orientation="h",
                marker_color=["#00C2D4" if n==md_best else MODEL_COLORS.get(n,"#7A8898")
                              for n in df_r["model_name"]],
                marker_line_width=0,
                text=df_r["roc_auc"].map("{:.4f}".format),
                textposition="outside",textfont=dict(color="#7A8898",size=10),
                hovertemplate="<b>%{y}</b><br>ROC-AUC: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.65, df_r["roc_auc"].min()-0.02)
            fig.update_layout(**chart_layout(height=440,margin=dict(t=8,b=8,l=10,r=70),
                               xaxis=dict(range=[xm,1.01],gridcolor="#1E2538",
                                          tickfont=dict(color="#7A8898",size=11))))
            st.plotly_chart(fig, use_container_width=True)

        with r2:
            st.write("**F1 Score by Model**")
            df_f = comp[["model_name","f1_score"]].sort_values("f1_score",ascending=True)
            bfm  = df_f.iloc[-1]["model_name"]
            fig  = go.Figure(go.Bar(
                x=df_f["f1_score"],
                y=df_f["model_name"].str.replace("_"," ").str.title(),
                orientation="h",
                marker_color=["#22D57A" if n==bfm else MODEL_COLORS.get(n,"#7A8898")
                              for n in df_f["model_name"]],
                marker_line_width=0,
                text=df_f["f1_score"].map("{:.4f}".format),
                textposition="outside",textfont=dict(color="#7A8898",size=10),
                hovertemplate="<b>%{y}</b><br>F1: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.40, df_f["f1_score"].min()-0.02)
            fig.update_layout(**chart_layout(height=440,margin=dict(t=8,b=8,l=10,r=70),
                               xaxis=dict(range=[xm,1.01],gridcolor="#1E2538",
                                          tickfont=dict(color="#7A8898",size=11))))
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  VERSIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ver:
    versions, dataset_key = load_registry_for_active_session()

    if not versions:
        st.markdown(
            '<div style="padding:80px 0;text-align:center;">'
            '<p style="font-size:1.1rem;color:#3E4D5C;margin-bottom:10px;">'
            'No version history yet for the active dataset.</p>'
            '<p style="font-size:0.82rem;color:#3E4D5C;">Train a model in the '
            '<b style="color:#00C2D4;">Analyse</b> tab to start building version history.</p>'
            '</div>',
            unsafe_allow_html=True)
    else:
        st.markdown('<p class="pg-title">Model Versions</p>', unsafe_allow_html=True)
        label = "IBM Telco Demo" if dataset_key == "demo" else f"Dataset {dataset_key[:12]}..."
        st.markdown(f'<p class="pg-sub">{label} · {len(versions)} version(s) trained</p>',
                    unsafe_allow_html=True)
        st.write("")

        active_version = next((v for v in versions if v.get("promoted")), None)

        for _vi, v in enumerate(versions):
            is_active = v.get("promoted", False)
            border_color = "#22D57A" if is_active else "#1E2538"
            badge = (
                '<span style="background:#22D57A22;color:#22D57A;padding:2px 10px;'
                'border-radius:4px;font-size:0.7rem;font-weight:600;">ACTIVE</span>'
                if is_active else ""
            )
            mode_label = "Quick" if v.get("quick_mode") else "Deep"

            col_info, col_action = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f'<div style="border:1px solid {border_color};border-radius:8px;'
                    f'padding:14px 18px;margin-bottom:10px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span style="font-weight:600;color:#EDF0F5;">{v["model_name"].replace("_"," ").title()}'
                    f'</span>{badge}</div>'
                    f'<p style="color:#8B949E;font-size:0.78rem;margin:6px 0 0;">'
                    f'AUC {v["auc"]:.4f} · {mode_label} mode · '
                    f'{v["n_train"]} train / {v["n_test"]} test rows · '
                    f'{v["registered_at"][:19].replace("T", " ")}</p>'
                    f'</div>', unsafe_allow_html=True)
            with col_action:
                if not is_active:
                    if st.button("Promote", key=f"promote_{_vi}_{dataset_key}"):
                        comparison = compare_to_active(v["auc"], dataset_key, load_config_obj())
                        success = promote_version(v["session_dir"], dataset_key, load_config_obj())
                        if success:
                            st.success(f"Promoted — AUC {comparison['improvement']:+.4f} vs previous active")
                            st.rerun()
                        else:
                            st.error("Promotion failed")

        if active_version and len(versions) > 1:
            best_other = max(
                (v for v in versions if not v.get("promoted")),
                key=lambda v: v["auc"],
                default=None,
            )
            if best_other and best_other["auc"] > active_version["auc"]:
                margin = best_other["auc"] - active_version["auc"]
                st.info(
                    f"A non-active version scores {margin:+.4f} AUC higher than "
                    f"the currently active version. Consider promoting it."
                )
