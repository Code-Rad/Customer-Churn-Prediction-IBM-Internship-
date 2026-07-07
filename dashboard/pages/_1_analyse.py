"""Page 1 — Analyse: Customer Churn Analysis"""
from __future__ import annotations
import io, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))

from dashboard.data_loader import (
    format_currency, get_demo_dir, load_best_model,
    load_config_obj, load_preprocessors, load_session, session_ready,
)
from dashboard.styles import TIER_COLORS, chart_layout, get_css

st.set_page_config(page_title="Analyse — Churn Prediction",
                   page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(get_css(), unsafe_allow_html=True)

cfg = load_config_obj()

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

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<span class="sidebar-brand">CHURN · AI</span>', unsafe_allow_html=True)
    st.markdown('<span class="sidebar-label">Navigation</span>', unsafe_allow_html=True)
    if _has():
        lbl = "IBM Telco Demo" if st.session_state.get("demo_mode") else "Custom Dataset"
        st.markdown(f'<span class="sidebar-label" style="color:#00C2D4;">{lbl}</span>',
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# EMPTY STATE
# ─────────────────────────────────────────────────────────────────────────────
if not _has():
    st.markdown('<p class="pg-title">Analyse Customer Churn</p>', unsafe_allow_html=True)
    st.markdown('<p class="pg-sub">Works with any customer dataset — '
                'any domain, any columns, churn column detected automatically</p>',
                unsafe_allow_html=True)
    st.write("")

    # ── pre-load demo preview numbers ──────────────────────────────────────────
    dd = get_demo_dir()
    _dm, _dp = {}, None
    try:
        _dm = json.loads((dd / "pipeline_meta.json").read_text())
        _dp = pd.read_csv(dd / "test_predictions.csv")
    except Exception:
        pass

    # ── upload | divider | demo ────────────────────────────────────────────────
    up_col, div_col, demo_col = st.columns([10, 1, 10])

    with up_col:
        st.markdown('<p class="sec">Your Dataset</p>', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.82rem;color:#8B949E;line-height:1.7;margin-bottom:12px;">'
            'Upload any CSV with customer data. The system automatically identifies '
            'the churn column, ID column, and handles mixed column types, '
            'missing values, and categorical encoding.'
            '</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop CSV here", type=["csv"],
                                    label_visibility="collapsed")
        st.caption("Any domain · Any column names · Any encoding")

    with div_col:
        st.markdown(
            '<div style="border-left:1px solid #21262D;height:180px;margin:24px auto;width:1px;"></div>',
            unsafe_allow_html=True)

    with demo_col:
        st.markdown('<p class="sec">IBM Telco Demo</p>', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.82rem;color:#8B949E;line-height:1.7;margin-bottom:12px;">'
            'Pre-computed results on 7,043 IBM Telco customers. Loads in under 2 seconds — '
            'full results, SHAP explanations, and retention playbook included.'
            '</p>', unsafe_allow_html=True)
        dm1, dm2, dm3 = st.columns(3)
        with dm1: st.metric("Customers", "7,043")
        _dm_conf2 = "Excellent" if _dm.get("best_auc",0)>=0.90 else ("Good" if _dm.get("best_auc",0)>=0.80 else "Fair")
        with dm2: st.metric("Prediction Quality", _dm_conf2)
        with dm3: st.metric("Churn Rate","26.5%")
        st.write("")
        if st.button("Load Demo →", type="primary", use_container_width=True):
            if session_ready(dd):
                _set("analysis_done", True); _set("session_dir", str(dd)); _set("demo_mode", True)
                st.rerun()
            else:
                st.error("Demo data missing — run `python -m src.pipeline --demo`")

    # ── sample output preview (from demo data) ─────────────────────────────────
    if _dp is not None and not _dp.empty:
        st.write(""); st.write("")
        st.markdown('<p class="sec">Sample Output — IBM Telco Demo</p>', unsafe_allow_html=True)

        _tc   = _dp["risk_tier"].value_counts().to_dict()
        _nt   = len(_dp)
        _na   = _tc.get("Critical", 0) + _tc.get("High", 0)
        _revr = _na * cfg.business.avg_customer_monthly_value

        s1,s2,s3,s4,s5 = st.columns(5)
        with s1: st.metric("Customers Analysed",  f"{_nt:,}")
        with s2: st.metric("Needs Action", f"{_na:,}",
                            f"{_tc.get('Critical',0):,} Critical · {_tc.get('High',0):,} High")
        with s3: st.metric("Critical Risk",   f"{_tc.get('Critical',0):,}")
        with s4: st.metric("High Risk",       f"{_tc.get('High',0):,}")
        with s5: st.metric("Revenue at Risk", f"${_revr:,.0f}", "monthly estimate")

    if uploaded:
        st.markdown("---")
        try:
            raw = uploaded.read()
            df_up = None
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
        id_col    = (cfg.dataset.customer_id_column if cfg.dataset.customer_id_column in df_up.columns
                     else detect_id_column(df_up, hints=list(cfg.intelligence.id_column_hints)))

        if not churn_col:
            st.error("Churn column not detected. Set `dataset.target_column` in config/config.yaml."); st.stop()

        y_prev      = encode_target(df_up[churn_col])
        churn_rate  = float(y_prev.dropna().mean())

        st.markdown('<p class="sec">Dataset Profile</p>', unsafe_allow_html=True)
        d1,d2,d3,d4 = st.columns(4)
        with d1: st.metric("Customers", f"{len(df_up):,}")
        with d2: st.metric("Columns",   f"{len(df_up.columns)}")
        with d3: st.metric("Churn Column", f"'{churn_col}'")
        with d4: st.metric("Churn Rate",   f"{churn_rate:.1%}")
        if id_col:
            st.caption(f"ID column: `{id_col}` — excluded from features")

        st.write("")
        st.markdown('<p class="sec">Training Mode</p>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            mode = st.radio("mode", ["quick","deep"], label_visibility="collapsed",
                            format_func=lambda x: (
                                "Quick  ·  3–5 min  ·  ~0.84 AUC" if x == "quick"
                                else "Best Accuracy  ·  15–25 min  ·  Full Optuna"))
        with m2:
            st.caption("Quick: 6 models + ensemble, parallel, SMOTE — solid results fast.\n\n"
                       "Best Accuracy: Optuna tunes LightGBM, XGBoost, CatBoost — maximum AUC.")

        st.write("")
        if st.button("Start Analysis", type="primary"):
            _set("upload_path", str(tmp)); _set("quick_mode", mode=="quick")
            _set("demo_mode", False); _set("run_training", True); st.rerun()

# ── training ──────────────────────────────────────────────────────────────────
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
            _set("analysis_done", True); _set("session_dir", str(result["session_dir"]))
            status.update(label=f"Done — Best AUC: {result['best_auc']:.4f}", state="complete")
        except Exception as e:
            status.update(label=f"Error: {e}", state="error"); st.exception(e); st.stop()
    st.rerun()

if not _has(): st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────
session_dir = Path(st.session_state["session_dir"])
demo_mode   = st.session_state.get("demo_mode", False)
data        = load_session(session_dir)

meta        = data["meta"]
preds       = data["predictions"]
shap_sum    = data["shap_summary"]
shap_vals   = data["shap_values"]
feat_names  = data["feat_names"]

def _fmt_feat(name):
    parts = name.split("__")
    return ": ".join(" ".join(w[0].upper()+w[1:] if w else "" for w in p.split("_")) for p in parts)

n_total  = len(preds)
tier_ct  = preds["risk_tier"].value_counts().to_dict()
tier_ord = ["Critical","High","Medium","Low"]
n_action = tier_ct.get("Critical", 0) + tier_ct.get("High", 0)
rev_risk = n_action * cfg.business.avg_customer_monthly_value

# ── header ────────────────────────────────────────────────────────────────────
hL, hR = st.columns([5,1])
with hL:
    tag = "IBM Telco Demo" if demo_mode else "Custom Dataset"
    st.markdown(f'<p class="pg-title">Churn Analysis Results</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="pg-sub">{tag} · {n_total:,} customers · '
                f'Best: {meta.get("best_model","").replace("_"," ").title()} '
                f'(AUC {meta.get("best_auc",0):.4f})</p>', unsafe_allow_html=True)
with hR:
    st.write("")
    if st.button("↺ New Analysis", type="secondary"):
        for k in ["analysis_done","session_dir","demo_mode","upload_path","quick_mode"]:
            st.session_state.pop(k, None)
        st.rerun()

st.write("")

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5 = st.columns(5)
_conf_label = "Excellent" if meta.get("best_auc",0) >= 0.90 else ("Good" if meta.get("best_auc",0) >= 0.80 else "Fair")
with k1: st.metric("Customers Analysed", f"{n_total:,}")
with k2: st.metric("Immediate Action Needed", f"{n_action:,}",
                   f"{tier_ct.get('Critical',0):,} Critical · {tier_ct.get('High',0):,} High Risk")
with k3: st.metric("Critical Risk",      f"{tier_ct.get('Critical',0):,}",
                   f"+ {tier_ct.get('High',0):,} High Risk")
with k4: st.metric("Revenue at Risk",    format_currency(rev_risk, cfg.business.currency), "Monthly")
with k5: st.metric("Prediction Confidence", _conf_label, f"AUC {meta.get('best_auc',0):.4f}")

st.write(""); st.write("")

# ── customer risk table ───────────────────────────────────────────────────────
st.markdown('<p class="sec">Customer Risk Table</p>', unsafe_allow_html=True)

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
    use_container_width=True, hide_index=True, height=320,
)

st.write(""); st.write("")

# ── risk distribution ─────────────────────────────────────────────────────────
st.markdown('<p class="sec">Risk Distribution</p>', unsafe_allow_html=True)
rc1, rc2 = st.columns([4, 6], gap="large")

with rc1:
    tc_vals = [tier_ct.get(t,0) for t in tier_ord]
    ttl = sum(tc_vals) or 1
    fig_d = go.Figure(go.Pie(
        labels=tier_ord, values=tc_vals,
        marker_colors=[TIER_COLORS[t] for t in tier_ord],
        hole=0.60, textinfo="percent+label",
        textfont=dict(size=12, color="#E6EDF3"),
        hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
    ))
    fig_d.add_annotation(text=f"<b>{ttl:,}</b>", x=0.5, y=0.55,
                         font=dict(size=20, color="#E6EDF3"), showarrow=False)
    fig_d.add_annotation(text="total", x=0.5, y=0.42,
                         font=dict(size=11, color="#8B949E"), showarrow=False)
    fig_d.update_layout(**chart_layout(height=280, showlegend=False,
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

# ── Customer insight ──────────────────────────────────────────────────────────
st.markdown('<p class="sec">Customer Churn Insight</p>', unsafe_allow_html=True)
sL, sR = st.columns([4, 6], gap="large")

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
            marker_color=[f"rgba(88,166,255,{0.35+0.65*v/mx:.2f})"
                          for v in df_g["mean_abs_shap"]],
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
        row_i = st.number_input(f"Select row from the table above (0 – {max_r})",
                                min_value=0, max_value=max_r, value=0, step=1)
        orig_i  = filt.index[int(row_i)]
        rd      = filt.iloc[int(row_i)]
        cid     = rd.get("customer_id", orig_i)
        prob    = float(rd["churn_probability"])
        tier    = rd["risk_tier"]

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
                        f'<div style="padding:6px 12px;margin-bottom:5px;border-left:3px solid #F85149;'
                        f'background:#1a1014;border-radius:0 5px 5px 0;font-size:0.82rem;color:#EDF0F5;">🔴 {plain}</div>',
                        unsafe_allow_html=True)

            if not neg_df.empty:
                st.markdown('<p style="font-size:0.76rem;font-weight:600;color:#EDF0F5;margin:10px 0 6px;">Protective factors:</p>', unsafe_allow_html=True)
                for _, frow in neg_df.head(3).iterrows():
                    plain = _fmt_feat(frow["feature"])
                    st.markdown(
                        f'<div style="padding:6px 12px;margin-bottom:5px;border-left:3px solid #3FB950;'
                        f'background:#0f1a12;border-radius:0 5px 5px 0;font-size:0.82rem;color:#EDF0F5;">🟢 {plain}</div>',
                        unsafe_allow_html=True)

            top_pos = [feat_names[i] for i in np.argsort(shap_row)[::-1] if shap_row[i]>0]
            if top_pos and prob >= cfg.thresholds.low_risk:
                st.write("")
                st.success(f"**Recommended Action:** {_rec(top_pos[0])}")

st.write(""); st.write("")

# ── AI Retention Priorities ───────────────────────────────────────────────────
st.markdown('<p class="sec">AI Retention Priorities</p>', unsafe_allow_html=True)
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

        _tier_color = "#F85149" if _tier == "Critical" else "#DB6D28"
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
            unsafe_allow_html=True,
        )
        _action = _rec(_top_feat)
        st.info(f"**Recommended action:** {_action}")

st.write(""); st.write("")

# ── download & score ──────────────────────────────────────────────────────────
st.markdown('<p class="sec">Download & Score New Customers</p>', unsafe_allow_html=True)
dl1, dl2 = st.columns(2, gap="large")

with dl1:
    st.write("**Download Predictions**")
    st.download_button("Download predictions.csv",
                       preds.to_csv(index=False).encode(),
                       "churn_predictions.csv", "text/csv",
                       use_container_width=True)
    st.caption(f"{len(preds):,} rows · customer_id, churn_probability, "
               "churn_prediction, risk_tier")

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
