"""Customer Churn Prediction System — CHURN·AI Instrument Theme"""
from __future__ import annotations
import io, json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from dashboard.data_loader import (
    format_currency, get_demo_dir, load_best_model, load_config_obj,
    load_preprocessors, load_session, session_ready,
)
from dashboard.styles import MODEL_COLORS, TIER_COLORS, _fmt_feat, chart_layout, get_css

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CHURN·AI — Customer Churn Prediction",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(get_css(), unsafe_allow_html=True)

cfg       = load_config_obj()
_demo_dir = get_demo_dir()

# ── helpers ───────────────────────────────────────────────────────────────────
def _rec(feature: str) -> str:
    f = feature.lower()
    for kws, msg in [
        (["contract", "subscription", "plan"],
         "Offer an incentive to switch to a longer-term commitment plan."),
        (["charge", "price", "cost", "fee", "monthly", "bill", "payment", "invoice", "auto"],
         "Review pricing — offer a loyalty discount or a plan better suited to their usage."),
        (["support", "tech", "help", "complaint", "ticket", "issue"],
         "Proactively reach out — assign a dedicated support contact and resolve any open issues."),
        (["tenure", "new", "join", "days", "onboard", "start"],
         "Early-life churn risk — schedule a 30-day check-in call and strengthen onboarding."),
        (["internet", "fiber", "speed", "network", "connection", "signal", "quality"],
         "Address service quality concerns — offer a free upgrade trial or service credit."),
        (["age", "senior", "young", "birth", "demographic"],
         "Age is a primary churn signal — offer a premium tier or dedicated relationship manager."),
        (["active", "activity", "login", "usage", "engage", "visit", "session", "frequency"],
         "Declining engagement detected — trigger a personalised re-engagement campaign immediately."),
        (["balance", "revenue", "salary", "income", "value", "spend", "amount", "deposit"],
         "High-value customer at risk — offer VIP loyalty rewards or exclusive account benefits."),
        (["geography", "region", "country", "location", "city", "state", "zone"],
         "Regional churn pattern detected — review local service quality and competitor offers."),
        (["product", "service", "numof", "num_of", "number_of", "item", "feature", "addon"],
         "Product fit issue — schedule a needs assessment and introduce relevant products."),
        (["credit", "score", "debt", "rating", "financial"],
         "Financial health signal — offer flexible payment options or a financial wellness consultation."),
        (["gender", "male", "female", "sex"],
         "Demographic churn pattern — personalise communication style and offers for this segment."),
    ]:
        if any(k in f for k in kws):
            return msg
    return (f"Schedule a personal outreach call — this customer's "
            f"'{feature.replace('_', ' ')}' profile shows elevated churn risk.")


def _set(k, v):
    st.session_state[k] = v


def _has() -> bool:
    return (st.session_state.get("analysis_done") and
            st.session_state.get("session_dir") and
            session_ready(Path(st.session_state["session_dir"])))


def _tier_pill(tier: str) -> str:
    cls = {"Critical": "tc", "High": "th", "Medium": "tm", "Low": "tl"}.get(tier, "tm")
    return f'<span class="tier-pill {cls}">{tier}</span>'


def _rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"{int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)}"


_TIER_HEX = {
    "Critical": "#C73535",
    "High":     "#C87020",
    "Medium":   "#006D64",
    "Low":      "#286E4C",
}

# ── brand bar ─────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="padding:10px 0 10px;">'
    '<span style="font-size:13px;font-weight:900;letter-spacing:.16em;color:#111110;">'
    'CHURN<span style="color:#006D64;">·AI</span></span>'
    '<span style="font-size:11px;color:#9C9C9A;margin-left:14px;font-weight:400;'
    'letter-spacing:.04em;">Customer Churn Prediction System</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ── 5-tab navigation ──────────────────────────────────────────────────────────
tab_db, tab_cu, tab_sg, tab_md, tab_an = st.tabs([
    "  Dashboard  ",
    "  Customers  ",
    "  Segments  ",
    "  Models  ",
    "  Analyse  ",
])


# ═══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab_db:
    if _has():
        _db_dir     = Path(st.session_state["session_dir"])
        _db_is_demo = st.session_state.get("demo_mode", False)
        _db_src     = "IBM Telco Demo" if _db_is_demo else f"Session: {_db_dir.name}"
    elif session_ready(_demo_dir):
        _db_dir     = _demo_dir
        _db_is_demo = True
        _db_src     = "IBM Telco Demo (pre-computed)"
    else:
        st.markdown(
            '<div style="padding:80px 0;text-align:center;">'
            '<p style="font-size:1rem;color:var(--t2);margin-bottom:10px;">No analysis loaded.</p>'
            '<p style="font-size:13px;color:var(--t3);">Go to the <b style="color:var(--acc);">Analyse</b> '
            'tab to upload your dataset or load the IBM Telco demo.</p></div>',
            unsafe_allow_html=True)
        st.stop()

    _db_data  = load_session(_db_dir)
    _db_meta  = _db_data["meta"]
    _db_preds = _db_data["predictions"]
    _db_shap  = _db_data["shap_summary"]

    _db_auc   = _db_meta.get("best_auc", 0)
    _db_best  = _db_meta.get("best_model", "")
    _db_tc    = _db_preds["risk_tier"].value_counts().to_dict() if not _db_preds.empty else {}
    _db_nt    = len(_db_preds)
    _db_crit  = _db_tc.get("Critical", 0)
    _db_high  = _db_tc.get("High", 0)
    _db_action = _db_crit + _db_high
    _db_rev   = _db_action * cfg.business.avg_customer_monthly_value

    # header
    hL, hR = st.columns([7, 3])
    with hL:
        st.markdown('<p class="page-title">Dashboard</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="page-sub">{_db_src} &nbsp;·&nbsp; '
            f'{_db_nt:,} customers analysed</p>',
            unsafe_allow_html=True)
    with hR:
        st.write("")
        _bc = st.columns(2)
        with _bc[1]:
            if st.button("↺  Reset", type="secondary", use_container_width=True, key="db_reset"):
                for k in ["analysis_done", "session_dir", "demo_mode", "upload_path", "quick_mode"]:
                    st.session_state.pop(k, None)
                st.rerun()

    # KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    _conf = "Excellent" if _db_auc >= 0.90 else ("Good" if _db_auc >= 0.80 else "Fair")
    with k1: st.metric("Total Customers", f"{_db_nt:,}")
    with k2: st.metric("Best Model AUC", f"{_db_auc:.4f}", _db_best.replace("_", " ").title())
    with k3: st.metric("Immediate Action Needed", f"{_db_action:,}",
                        f"{_db_crit:,} Critical · {_db_high:,} High")
    with k4: st.metric("Revenue at Risk",
                        format_currency(_db_rev, cfg.business.currency), "monthly")
    with k5: st.metric("Prediction Quality", _conf, f"AUC {_db_auc:.4f}")

    st.write("")

    # Risk distribution + AI Priority Actions
    rd_l, rd_r = st.columns([40, 60], gap="large")

    with rd_l:
        st.markdown('<span class="sec">Risk Distribution</span>', unsafe_allow_html=True)
        _tier_ord = ["Critical", "High", "Medium", "Low"]
        _tot = sum(_db_tc.get(t, 0) for t in _tier_ord) or 1
        for _tier in _tier_ord:
            _cnt  = _db_tc.get(_tier, 0)
            _pct  = _cnt / _tot
            _col  = _TIER_HEX[_tier]
            _w    = max(3, int(_pct * 100))
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;padding:11px 0;'
                f'border-bottom:1px solid var(--bd);">'
                f'<div style="width:8px;height:8px;border-radius:2px;background:{_col};flex-shrink:0;"></div>'
                f'<span style="font-size:13px;color:var(--t2);flex:1;font-weight:500;">{_tier}</span>'
                f'<div style="width:110px;height:5px;background:var(--s2);border-radius:3px;overflow:hidden;">'
                f'<div style="width:{_w}%;height:100%;background:{_col};border-radius:3px;"></div></div>'
                f'<span style="font-size:14px;font-weight:700;color:var(--t1);'
                f'min-width:42px;text-align:right;font-variant-numeric:tabular-nums;">{_cnt:,}</span>'
                f'<span style="font-size:12px;color:var(--t3);min-width:38px;text-align:right;">{_pct:.0%}</span>'
                f'</div>',
                unsafe_allow_html=True)

    with rd_r:
        st.markdown('<span class="sec">AI Priority Actions</span>', unsafe_allow_html=True)
        _top_f = _db_shap.get("top_features", [])
        _top_feat_name = _top_f[0]["feature"] if _top_f else "charges"
        _actions = [
            ("Critical tier — immediate outreach",
             f"{_db_crit:,} customers in Critical tier. "
             f"Primary driver: {_fmt_feat(_top_feat_name)}.",
             _rec(_top_feat_name),
             "#C73535"),
            ("High-risk intervention window",
             f"{_db_high:,} High-risk customers are receptive to proactive contact "
             f"before they decide to leave.",
             "Schedule targeted outreach campaign within 72 hours.",
             "#C87020"),
            ("Revenue protection",
             f"{format_currency(_db_rev, cfg.business.currency)} monthly revenue at risk "
             f"across Critical + High tiers.",
             "Engage retention playbook for top 20% highest-value at-risk customers.",
             "#006D64"),
        ]
        for title, body, action, color in _actions:
            rgb = _rgb(color)
            st.markdown(
                f'<div style="padding:13px 16px;border-radius:6px;margin-bottom:10px;'
                f'background:rgba({rgb},.07);border:1px solid rgba({rgb},.16);">'
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">'
                f'<div style="width:6px;height:6px;border-radius:1px;background:{color};flex-shrink:0;"></div>'
                f'<span style="font-size:12.5px;font-weight:700;color:var(--t1);">{title}</span>'
                f'</div>'
                f'<div style="font-size:12px;color:var(--t2);line-height:1.6;">{body}</div>'
                f'<div style="font-size:11.5px;color:var(--t3);margin-top:5px;font-style:italic;">'
                f'{action}</div>'
                f'</div>',
                unsafe_allow_html=True)

    st.write("")

    # Global SHAP + Model summary
    gs_l, gs_r = st.columns([55, 45], gap="large")

    with gs_l:
        st.markdown('<span class="sec">Top Churn Drivers — Global SHAP</span>',
                    unsafe_allow_html=True)
        if _top_f:
            _df_s = pd.DataFrame(_top_f).head(10).sort_values("mean_abs_shap")
            _mx   = _df_s["mean_abs_shap"].max() or 1
            fig_shap = go.Figure(go.Bar(
                x=_df_s["mean_abs_shap"],
                y=_df_s["feature"].map(_fmt_feat),
                orientation="h",
                marker_color=[
                    f"rgba(0,109,100,{0.28 + 0.72 * v / _mx:.2f})"
                    for v in _df_s["mean_abs_shap"]
                ],
                marker_line_width=0,
                hovertemplate="<b>%{y}</b><br>SHAP importance: %{x:.4f}<extra></extra>",
            ))
            fig_shap.update_layout(**chart_layout(
                height=300,
                margin=dict(t=8, b=8, l=200, r=20),
                xaxis_title="Mean |SHAP value|",
            ))
            st.plotly_chart(fig_shap, use_container_width=True,
                            config={"displayModeBar": False})

    with gs_r:
        st.markdown('<span class="sec">Model Performance Summary</span>',
                    unsafe_allow_html=True)
        _best_rpt = _db_data["report"].get(_db_best, {})
        _ks  = _best_rpt.get("ks_statistic", _db_meta.get("ks_statistic", 0))
        _f1  = _best_rpt.get("f1_score",     _db_meta.get("f1_score", 0))
        _mcc = _best_rpt.get("mcc",          _db_meta.get("mcc", 0))
        _thr = _db_meta.get("oof_threshold", _db_meta.get("threshold", 0.5))
        for _label, _val in [
            ("Best Model",          _db_best.replace("_", " ").title()),
            ("ROC-AUC",             f"{_db_auc:.4f}"),
            ("KS Statistic",        f"{_ks:.2f}"),
            ("F1 Score",            f"{_f1:.4f}"),
            ("MCC",                 f"{_mcc:.4f}"),
            ("Decision Threshold",  f"{_thr:.4f}  (cost-optimal OOF)"),
            ("Training Rows",       f"{_db_meta.get('n_train', 0):,}"),
        ]:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:9px 0;border-bottom:1px solid var(--bd);">'
                f'<span style="font-size:12.5px;color:var(--t3);">{_label}</span>'
                f'<span style="font-size:12.5px;font-weight:600;color:var(--t1);">{_val}</span>'
                f'</div>',
                unsafe_allow_html=True)

    st.write("")

    # Customers needing immediate action (top 20)
    st.markdown('<span class="sec">Customers Needing Immediate Action</span>',
                unsafe_allow_html=True)
    _action_df = (_db_preds[_db_preds["risk_tier"].isin(["Critical", "High"])]
                  .sort_values("churn_probability", ascending=False)
                  .head(20).reset_index(drop=True))

    if not _action_df.empty:
        _disp_df = _action_df[["customer_id", "churn_probability", "risk_tier"]].copy()
        _disp_df["churn_probability"] = (
            (_disp_df["churn_probability"] * 100).round(1).astype(str) + "%"
        )
        _disp_df.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
        st.dataframe(_disp_df, use_container_width=True, hide_index=True, height=340)
        st.caption(
            f"Top {len(_action_df)} of {_db_action:,} Critical+High customers · "
            f"Go to Customers tab for full list with SHAP detail")
    else:
        st.info("No Critical or High risk customers detected.")


# ═══════════════════════════════════════════════════════════════════════════════
#  CUSTOMERS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cu:
    if not _has() and not session_ready(_demo_dir):
        st.info("Load a dataset in the Analyse tab first.")
        st.stop()

    _cu_dir  = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    _cu_data = load_session(_cu_dir)
    _cu_meta = _cu_data["meta"]
    _cu_preds    = _cu_data["predictions"]
    _cu_shap_vals  = _cu_data["shap_values"]
    _cu_feat_names = _cu_data["feat_names"]

    # header
    st.markdown('<p class="page-title">Customers</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="page-sub">{len(_cu_preds):,} customers analysed · '
        f'Select a row number below the table to view individual SHAP drivers</p>',
        unsafe_allow_html=True)
    st.write("")

    # download button
    _dh_l, _dh_r = st.columns([7, 3])
    with _dh_r:
        st.download_button(
            "Download predictions.csv",
            _cu_preds.to_csv(index=False).encode(),
            "churn_predictions.csv", "text/csv",
            use_container_width=True,
            key="cu_dl_preds",
        )

    # filter bar
    _f1, _f2, _f3, _f4 = st.columns([3, 2, 2, 3])
    with _f1:
        _cu_tf = st.multiselect(
            "Risk tier", ["Critical", "High", "Medium", "Low"],
            default=["Critical", "High"],
            label_visibility="collapsed",
            placeholder="Filter by tier...",
            key="cu_tier_filter")
    with _f2:
        _cu_pmin_pct = st.slider("Min risk %", 0, 100, 0, 5, format="%d%%",
                                  label_visibility="collapsed", key="cu_pmin")
    with _f3:
        _cu_sort = st.selectbox(
            "Sort", ["churn_probability", "risk_tier"],
            format_func=lambda x: "Churn Risk (highest)" if x == "churn_probability" else "Risk Tier",
            label_visibility="collapsed", key="cu_sort")
    with _f4:
        _cu_srch = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG",
                                  label_visibility="collapsed", key="cu_search")

    # apply filters — preserve original index for SHAP lookup
    _cu_filt = _cu_preds.copy()
    if _cu_tf:
        _cu_filt = _cu_filt[_cu_filt["risk_tier"].isin(_cu_tf)]
    _cu_filt = _cu_filt[_cu_filt["churn_probability"] >= _cu_pmin_pct / 100]
    if _cu_srch:
        _cu_filt = _cu_filt[
            _cu_filt["customer_id"].astype(str).str.contains(_cu_srch, case=False, na=False)
        ]
    _cu_filt = _cu_filt.sort_values(
        _cu_sort, ascending=(_cu_sort == "risk_tier")
    )  # intentionally no reset_index — preserves row→SHAP alignment

    st.caption(f"{len(_cu_filt):,} of {len(_cu_preds):,} customers")

    # table (display with reset index)
    _cu_disp = _cu_filt.head(500)[["customer_id", "churn_probability", "risk_tier"]].copy()
    _cu_disp["churn_probability"] = (
        (_cu_disp["churn_probability"] * 100).round(1).astype(str) + "%"
    )
    _cu_disp.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
    _cu_disp = _cu_disp.reset_index(drop=True)
    st.dataframe(_cu_disp, use_container_width=True, hide_index=True, height=300)

    st.write("")
    st.markdown("---")

    # customer detail panel
    st.markdown('<span class="sec">Customer Detail — SHAP Drivers & Recommendation</span>',
                unsafe_allow_html=True)

    _max_row = max(0, min(len(_cu_filt) - 1, 499))
    if len(_cu_filt) == 0:
        st.info("No customers match the current filters.")
    else:
        _row_i = st.number_input(
            f"Select row number from table above (0 – {_max_row})",
            min_value=0, max_value=_max_row, value=0, step=1, key="cu_row_sel")

        _orig_i = int(_cu_filt.index[int(_row_i)])  # original row in predictions CSV
        _rd     = _cu_filt.iloc[int(_row_i)]
        _cid    = _rd.get("customer_id", _orig_i)
        _prob   = float(_rd["churn_probability"])
        _tier   = _rd["risk_tier"]
        _tc_col = _TIER_HEX.get(_tier, "#006D64")

        _ch1, _ch2, _ch3 = st.columns(3)
        with _ch1: st.metric("Customer ID", str(_cid))
        with _ch2: st.metric("Churn Risk", f"{_prob:.0%}")
        with _ch3: st.metric("Risk Tier", _tier)

        if _orig_i < _cu_shap_vals.shape[0]:
            _shap_row = _cu_shap_vals[_orig_i]
            _shap_df  = pd.DataFrame({
                "feature":    _cu_feat_names,
                "shap_value": _shap_row,
            })
            _pos_df = (_shap_df[_shap_df["shap_value"] > 0]
                       .sort_values("shap_value", ascending=False).head(7))
            _neg_df = (_shap_df[_shap_df["shap_value"] < 0]
                       .sort_values("shap_value").head(4))

            _wl, _wr = st.columns([55, 45], gap="large")

            with _wl:
                st.markdown(
                    '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                    'margin:16px 0 12px;">Factors driving churn risk</p>',
                    unsafe_allow_html=True)
                _all_shap = pd.concat([_pos_df, _neg_df]).reset_index(drop=True)
                _mx_abs   = _all_shap["shap_value"].abs().max() or 1
                for _, _fr in _all_shap.iterrows():
                    _sv    = float(_fr["shap_value"])
                    _fname = _fmt_feat(_fr["feature"])
                    _color = "#C73535" if _sv > 0 else "#286E4C"
                    _label = "increases risk" if _sv > 0 else "reduces risk"
                    _bw    = int(abs(_sv) / _mx_abs * 120)
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px;">'
                        f'<span style="font-size:12px;color:var(--t2);width:190px;text-align:right;'
                        f'flex-shrink:0;line-height:1.3;">{_fname}</span>'
                        f'<div style="width:120px;height:6px;background:var(--s2);border-radius:3px;overflow:hidden;">'
                        f'<div style="width:{_bw}px;height:100%;background:{_color};border-radius:3px;"></div></div>'
                        f'<span style="font-size:11.5px;color:var(--t3);width:80px;">{_label}</span>'
                        f'</div>',
                        unsafe_allow_html=True)

            with _wr:
                st.markdown(
                    '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                    'margin:16px 0 12px;">Recommended action</p>',
                    unsafe_allow_html=True)
                _top_pos_feats = [
                    _cu_feat_names[i]
                    for i in np.argsort(_shap_row)[::-1]
                    if _shap_row[i] > 0
                ]
                if _top_pos_feats and _prob >= cfg.thresholds.low_risk:
                    _action_txt   = _rec(_top_pos_feats[0])
                    _act_rgb      = _rgb(_tc_col)
                    st.markdown(
                        f'<div style="padding:14px 16px;border-radius:6px;'
                        f'background:rgba({_act_rgb},.07);border:1px solid rgba({_act_rgb},.18);">'
                        f'<p style="font-size:12.5px;font-weight:700;color:var(--t1);margin:0 0 6px;">'
                        f'Primary driver: {_fmt_feat(_top_pos_feats[0])}</p>'
                        f'<p style="font-size:12.5px;color:var(--t2);line-height:1.65;margin:0;">'
                        f'{_action_txt}</p>'
                        f'</div>',
                        unsafe_allow_html=True)
                else:
                    st.info("Customer is below action threshold.")


# ═══════════════════════════════════════════════════════════════════════════════
#  SEGMENTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sg:
    if not _has() and not session_ready(_demo_dir):
        st.info("Load a dataset in the Analyse tab first.")
        st.stop()

    _sg_dir   = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    _sg_data  = load_session(_sg_dir)
    _sg_preds = _sg_data["predictions"]

    st.markdown('<p class="page-title">Segments</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-sub">Customer groups by churn behavior — '
        'auto-detected via clustering on churn probability</p>',
        unsafe_allow_html=True)
    st.write("")

    _sg_cache_key = f"segments_{_sg_dir}"
    if _sg_cache_key not in st.session_state or st.button(
            "Recompute Segments", type="secondary"):
        _probs  = _sg_preds["churn_probability"].values.reshape(-1, 1)
        _n_seg  = max(3, min(5, len(_sg_preds) // 50))
        _scaler = StandardScaler()
        _X_sc   = _scaler.fit_transform(_probs)
        _km     = KMeans(n_clusters=_n_seg, random_state=42, n_init=10)
        _labels = _km.fit_predict(_X_sc)
        _sg_tmp = _sg_preds.copy()
        _sg_tmp["_segment"] = _labels

        _seg_stats: dict = {}
        for _sid in sorted(_sg_tmp["_segment"].unique()):
            _mask  = _sg_tmp["_segment"] == _sid
            _sp    = _sg_tmp[_mask]
            _avg_p = float(_sp["churn_probability"].mean())
            _td    = _sp["risk_tier"].value_counts().to_dict()
            _dom   = max(_td, key=_td.get) if _td else "Low"
            if _avg_p >= 0.60:
                _sname = "Immediate Intervention Needed"
            elif _avg_p >= 0.40:
                _sname = "High-Risk Monitor Group"
            elif _avg_p >= 0.20:
                _sname = "Moderate Risk — Watch List"
            else:
                _sname = "Stable — Low Churn Signal"
            _seg_stats[_sid] = {
                "name":          _sname,
                "count":         int(_mask.sum()),
                "avg_prob":      _avg_p,
                "dominant_tier": _dom,
                "tier_dist":     _td,
            }
        st.session_state[_sg_cache_key] = _seg_stats
    else:
        _seg_stats = st.session_state[_sg_cache_key]

    _n_segs   = len(_seg_stats)
    _all_cnts = [s["count"] for s in _seg_stats.values()]
    _avg_size = int(sum(_all_cnts) / _n_segs) if _n_segs else 0
    _riskiest = max(_seg_stats.values(), key=lambda s: s["avg_prob"])

    _sk1, _sk2, _sk3, _sk4 = st.columns(4)
    with _sk1: st.metric("Segments Found", str(_n_segs))
    with _sk2: st.metric("Avg Segment Size", f"{_avg_size:,}")
    with _sk3:
        _rn = _riskiest["name"]
        st.metric("Highest Risk Segment",
                  (_rn[:26] + "…") if len(_rn) > 26 else _rn,
                  f"{_riskiest['avg_prob']:.0%} avg churn risk")
    with _sk4: st.metric("Total Customers", f"{sum(_all_cnts):,}")

    st.write("")

    st.markdown('<span class="sec">Segment Profiles</span>', unsafe_allow_html=True)
    _sg_cols = st.columns(2, gap="large")
    for _idx, (_sid, _s) in enumerate(_seg_stats.items()):
        _col    = _sg_cols[_idx % 2]
        _tcolor = _TIER_HEX.get(_s["dominant_tier"], "#006D64")
        _tpct   = _s["count"] / max(sum(_all_cnts), 1)
        with _col:
            _tier_rows_html = "".join(
                f'<div style="display:flex;justify-content:space-between;padding:4px 0;">'
                f'<span style="font-size:11.5px;color:{_TIER_HEX.get(t,"#9C9C9A")};">{t}</span>'
                f'<span style="font-size:11.5px;font-weight:600;color:var(--t1);">{c:,}</span>'
                f'</div>'
                for t, c in sorted(
                    _s["tier_dist"].items(),
                    key=lambda x: ["Critical", "High", "Medium", "Low"].index(x[0])
                    if x[0] in ["Critical", "High", "Medium", "Low"] else 99)
            )
            _rec_action = _rec("charges" if _s["avg_prob"] >= 0.5 else "tenure")
            st.markdown(
                f'<div style="background:var(--s1);border:1px solid var(--bd);'
                f'border-radius:5px;overflow:hidden;box-shadow:0 1px 3px rgba(17,17,16,.04);'
                f'margin-bottom:14px;">'
                f'<div style="padding:12px 18px;border-bottom:1px solid var(--bd);'
                f'display:flex;align-items:center;justify-content:space-between;">'
                f'<span style="font-size:10.5px;font-weight:700;text-transform:uppercase;'
                f'letter-spacing:.11em;color:var(--t3);">Segment {_sid + 1}</span>'
                f'<span style="font-size:12px;color:var(--t3);">{_tpct:.0%} of customers</span>'
                f'</div>'
                f'<div style="padding:18px;">'
                f'<p style="font-size:15px;font-weight:700;color:var(--t1);margin:0 0 10px;'
                f'line-height:1.3;">{_s["name"]}</p>'
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">'
                f'<span style="font-size:28px;font-weight:800;color:{_tcolor};'
                f'font-variant-numeric:tabular-nums;">{_s["avg_prob"]:.0%}</span>'
                f'<span style="font-size:12px;color:var(--t3);">avg churn<br>probability</span>'
                f'</div>'
                f'<div style="border-top:1px solid var(--bd);padding-top:10px;margin-bottom:12px;">'
                f'{_tier_rows_html}</div>'
                f'<div style="font-size:11.5px;color:var(--t2);font-style:italic;line-height:1.55;">'
                f'{_rec_action}</div>'
                f'</div></div>',
                unsafe_allow_html=True)

    st.write("")
    st.markdown('<span class="sec">Segment Comparison</span>', unsafe_allow_html=True)
    _comp_rows = []
    for _sid, _s in _seg_stats.items():
        _comp_rows.append({
            "Segment":       f"{_sid + 1} — {_s['name']}",
            "Customers":     _s["count"],
            "Avg Churn %":   f"{_s['avg_prob']:.0%}",
            "Dominant Tier": _s["dominant_tier"],
            "Critical":      _s["tier_dist"].get("Critical", 0),
            "High":          _s["tier_dist"].get("High", 0),
            "Medium":        _s["tier_dist"].get("Medium", 0),
            "Low":           _s["tier_dist"].get("Low", 0),
        })
    st.dataframe(
        pd.DataFrame(_comp_rows),
        use_container_width=True,
        hide_index=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  MODELS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_md:
    _md_dir = Path(st.session_state["session_dir"]) if _has() else _demo_dir
    if not session_ready(_md_dir):
        st.error("No data found. Load the demo or analyse a dataset first.")
        st.stop()

    _md_data = load_session(_md_dir)
    _roc_d   = _md_data["roc_curves"]
    _comp    = _md_data["comparison"]
    _md_rpt  = _md_data["report"]
    _md_meta = _md_data["meta"]

    _md_best = _md_meta.get("best_model", "")
    _md_auc  = _md_meta.get("best_auc", 0)
    _md_rows = sorted(_md_rpt.items(), key=lambda x: x[1].get("roc_auc", 0), reverse=True)
    _md_f1   = _md_rows[0][1].get("f1_score", 0) if _md_rows else 0
    _md_pr   = max((v.get("pr_auc", 0) for v in _md_rpt.values()), default=0)

    st.markdown('<p class="page-title">Models</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="page-sub">{len(_md_rpt)} models evaluated · '
        f'Best: {_md_best.replace("_", " ").title()} (AUC {_md_auc:.4f})</p>',
        unsafe_allow_html=True)
    st.write("")

    _mk1, _mk2, _mk3, _mk4 = st.columns(4)
    with _mk1: st.metric("Best ROC-AUC", f"{_md_auc:.4f}",
                          _md_best.replace("_", " ").title())
    with _mk2: st.metric("Best F1", f"{_md_f1:.4f}")
    with _mk3: st.metric("Best PR-AUC", f"{_md_pr:.4f}")
    with _mk4: st.metric("Models Evaluated", str(len(_md_rpt)))

    st.write("")

    _qual_tier = (
        "top-quartile for telecom churn (AUC > 0.84)" if _md_auc >= 0.84
        else "above industry median (AUC > 0.80)" if _md_auc >= 0.80
        else "industry median range (AUC 0.72–0.80)"
    )
    st.markdown(
        f'<div style="background:var(--acc-lo);border:1px solid var(--acc-md);'
        f'border-radius:6px;padding:14px 20px;margin-bottom:22px;">'
        f'<p style="font-size:12.5px;font-weight:700;color:var(--acc);margin:0 0 4px;">'
        f'Industry Benchmark Context</p>'
        f'<p style="font-size:12.5px;color:var(--t2);margin:0;line-height:1.65;">'
        f'AUC {_md_auc:.4f} is <b>{_qual_tier}</b>. '
        f'Industry median: 0.72–0.78 · Top practitioners: 0.84–0.90. '
        f'Metrics reflect real operational performance — cost-optimal OOF thresholding applied.</p>'
        f'</div>',
        unsafe_allow_html=True)

    _vt = st.tabs(["ROC Curves", "PR Curves", "Metrics Table", "Radar Chart", "Rankings"])

    with _vt[0]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="#E2E2DF", width=1),
            name="Random baseline", hoverinfo="skip"))
        for nm, curves in _roc_d.items():
            auc = _md_rpt.get(nm, {}).get("roc_auc", 0)
            if auc < 0.01:
                continue
            ib = nm == _md_best
            fig.add_trace(go.Scatter(
                x=curves["fpr"], y=curves["tpr"], mode="lines",
                name=f"{nm.replace('_', ' ').title()}  {auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm, "#9C9C9A"),
                          width=2.5 if ib else 1.5),
                opacity=1.0 if ib else 0.65,
                hovertemplate=(f"<b>{nm.replace('_', ' ').title()}</b><br>"
                               f"FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>"),
            ))
        fig.update_layout(**chart_layout(
            height=500,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=12, b=50, l=65, r=20),
            legend=dict(x=0.36, y=0.06,
                        bgcolor="rgba(255,255,255,0.92)",
                        bordercolor="#E2E2DF", borderwidth=1,
                        font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[1]:
        fig = go.Figure()
        for nm, curves in _roc_d.items():
            pr_auc = _md_rpt.get(nm, {}).get("pr_auc", 0)
            if pr_auc < 0.01:
                continue
            ib = nm == _md_best
            fig.add_trace(go.Scatter(
                x=curves.get("recall", []), y=curves.get("precision", []),
                mode="lines",
                name=f"{nm.replace('_', ' ').title()}  {pr_auc:.4f}",
                line=dict(color=MODEL_COLORS.get(nm, "#9C9C9A"),
                          width=2.5 if ib else 1.5),
                opacity=1.0 if ib else 0.65,
                hovertemplate=(f"<b>{nm.replace('_', ' ').title()}</b><br>"
                               f"Recall: %{{x:.3f}}<br>Precision: %{{y:.3f}}<extra></extra>"),
            ))
        fig.update_layout(**chart_layout(
            height=500,
            xaxis_title="Recall", yaxis_title="Precision",
            margin=dict(t=12, b=50, l=65, r=20),
            legend=dict(x=0.36, y=0.98,
                        bgcolor="rgba(255,255,255,0.92)",
                        bordercolor="#E2E2DF", borderwidth=1,
                        font=dict(size=11)),
        ))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[2]:
        _keep = ["model_name", "roc_auc", "pr_auc", "f1_score", "precision",
                 "recall", "mcc", "ks_statistic", "brier_score",
                 "revenue_at_risk", "retention_roi_pct"]
        _disp = (_comp[[c for c in _keep if c in _comp.columns]]
                 .sort_values("roc_auc", ascending=False)
                 .reset_index(drop=True).copy())
        _disp["model_name"] = _disp["model_name"].str.replace("_", " ").str.title()
        _col_renames = {
            "model_name": "Model", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
            "f1_score": "F1", "mcc": "MCC", "ks_statistic": "KS",
            "brier_score": "Brier", "revenue_at_risk": "Revenue at Risk",
            "retention_roi_pct": "ROI %",
        }
        _disp.columns = [_col_renames.get(c, c.replace("_", " ").title())
                         for c in _disp.columns]
        _fmt = {
            "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "F1": "{:.4f}",
            "Precision": "{:.4f}", "Recall": "{:.4f}", "MCC": "{:.4f}",
            "KS": "{:.2f}", "Brier": "{:.4f}",
            "Revenue at Risk": "${:,.0f}", "ROI %": "{:.1f}%",
        }
        _hi = [c for c in ["ROC-AUC", "PR-AUC", "F1", "KS", "MCC", "Recall"] if c in _disp.columns]
        _lo = [c for c in ["Brier"] if c in _disp.columns]
        st.caption("Sorted by ROC-AUC · Best values highlighted green")
        st.dataframe(
            _disp.style
                 .highlight_max(subset=_hi, color="#D1FAE5")
                 .highlight_min(subset=_lo, color="#D1FAE5")
                 .format({k: v for k, v in _fmt.items() if k in _disp.columns}),
            use_container_width=True, hide_index=True, height=440)

    with _vt[3]:
        _rm = ["roc_auc", "pr_auc", "f1_score", "recall", "mcc"]
        _rl = ["ROC-AUC", "PR-AUC", "F1", "Recall", "MCC"]
        fig = go.Figure()
        for _, row in _comp.iterrows():
            nm  = row["model_name"]
            ib  = nm == _md_best
            vals = [float(row.get(m, 0)) for m in _rm]
            if "mcc" in _rm:
                mi = _rm.index("mcc")
                vals[mi] = (vals[mi] + 1) / 2
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=_rl + [_rl[0]],
                mode="lines" + ("+markers" if ib else ""),
                name=nm.replace("_", " ").title(),
                line=dict(color=MODEL_COLORS.get(nm, "#9C9C9A"),
                          width=2.5 if ib else 1.0),
                opacity=1.0 if ib else 0.40,
                fill="toself" if ib else "none",
                fillcolor="rgba(0,109,100,.08)" if ib else "rgba(0,0,0,0)",
            ))
        fig.update_layout(
            **chart_layout(height=520, margin=dict(t=24, b=24, l=24, r=24),
                           legend=dict(x=1.02, y=1, font=dict(size=11),
                                       bgcolor="rgba(0,0,0,0)")),
            polar=dict(
                bgcolor="#FFFFFF",
                radialaxis=dict(
                    visible=True, range=[0, 1],
                    gridcolor="#F0F0EE", linecolor="#E2E2DF",
                    tickfont=dict(color="#9C9C9A", size=9),
                    tickvals=[0.2, 0.4, 0.6, 0.8, 1.0]),
                angularaxis=dict(
                    gridcolor="#F0F0EE", linecolor="#E2E2DF",
                    tickfont=dict(color="#6E6E6C", size=12)),
            ),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with _vt[4]:
        _r1, _r2 = st.columns(2, gap="large")
        with _r1:
            st.markdown('<span class="sec">ROC-AUC by Model</span>', unsafe_allow_html=True)
            df_r = _comp[["model_name", "roc_auc"]].sort_values("roc_auc", ascending=True)
            fig  = go.Figure(go.Bar(
                x=df_r["roc_auc"],
                y=df_r["model_name"].str.replace("_", " ").str.title(),
                orientation="h",
                marker_color=[
                    "#006D64" if n == _md_best else MODEL_COLORS.get(n, "#9C9C9A")
                    for n in df_r["model_name"]
                ],
                marker_line_width=0,
                text=df_r["roc_auc"].map("{:.4f}".format),
                textposition="outside",
                textfont=dict(color="#6E6E6C", size=10),
                hovertemplate="<b>%{y}</b><br>ROC-AUC: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.65, float(df_r["roc_auc"].min()) - 0.02)
            fig.update_layout(**chart_layout(
                height=420, margin=dict(t=8, b=8, l=10, r=70),
                xaxis=dict(range=[xm, 1.01])))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with _r2:
            st.markdown('<span class="sec">F1 Score by Model</span>', unsafe_allow_html=True)
            df_f = _comp[["model_name", "f1_score"]].sort_values("f1_score", ascending=True)
            bfm  = df_f.iloc[-1]["model_name"]
            fig  = go.Figure(go.Bar(
                x=df_f["f1_score"],
                y=df_f["model_name"].str.replace("_", " ").str.title(),
                orientation="h",
                marker_color=[
                    "#286E4C" if n == bfm else MODEL_COLORS.get(n, "#9C9C9A")
                    for n in df_f["model_name"]
                ],
                marker_line_width=0,
                text=df_f["f1_score"].map("{:.4f}".format),
                textposition="outside",
                textfont=dict(color="#6E6E6C", size=10),
                hovertemplate="<b>%{y}</b><br>F1: %{x:.4f}<extra></extra>",
            ))
            xm = max(0.40, float(df_f["f1_score"].min()) - 0.02)
            fig.update_layout(**chart_layout(
                height=420, margin=dict(t=8, b=8, l=10, r=70),
                xaxis=dict(range=[xm, 1.01])))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_an:

    # training run (triggered by button click, clears on rerun)
    if st.session_state.get("run_training") and not _has():
        _set("run_training", False)
        with st.status("Running analysis...", expanded=True) as _status:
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
                    _status.update(
                        label=f"Loaded from cache — Best AUC: {result['best_auc']:.4f} (instant)",
                        state="complete")
                else:
                    _status.update(
                        label=f"Done — Best AUC: {result['best_auc']:.4f}",
                        state="complete")
            except Exception as _e:
                _status.update(label=f"Error: {_e}", state="error")
                st.exception(_e)
                st.stop()
        st.rerun()

    # ── empty state: upload or demo ───────────────────────────────────────────
    if not _has():
        st.markdown('<p class="page-title">Analyse</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-sub">Upload any customer CSV — auto-detects churn column, '
            'ID column, and all feature types. Or load the IBM Telco demo instantly.</p>',
            unsafe_allow_html=True)
        st.write("")

        # demo preview numbers
        _dm_meta, _dm_preds = {}, None
        try:
            _dm_meta  = json.loads((_demo_dir / "pipeline_meta.json").read_text())
            _dm_preds = pd.read_csv(_demo_dir / "test_predictions.csv")
        except Exception:
            pass

        _up_col, _div_col, _dm_col = st.columns([10, 1, 10])

        with _up_col:
            st.markdown('<span class="sec">Upload Your Dataset</span>',
                        unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:13px;color:var(--t2);line-height:1.75;margin:0 0 14px;">'
                'Drop any CSV with customer data. Numeric, categorical, datetime, '
                'high-cardinality — all handled automatically.</p>',
                unsafe_allow_html=True)
            _uploaded = st.file_uploader("Drop CSV here", type=["csv"],
                                          label_visibility="collapsed")
            st.caption("Any domain · Any column names · Any encoding")

        with _div_col:
            st.markdown(
                '<div style="border-left:1px solid var(--bd);height:200px;'
                'margin:20px auto;width:1px;"></div>',
                unsafe_allow_html=True)

        with _dm_col:
            st.markdown('<span class="sec">IBM Telco Demo</span>', unsafe_allow_html=True)
            st.markdown(
                '<p style="font-size:13px;color:var(--t2);line-height:1.75;margin:0 0 14px;">'
                'Pre-computed results on 7,043 IBM Telco customers. '
                'Full SHAP, risk tiers, retention playbook — loads instantly.</p>',
                unsafe_allow_html=True)
            _dm_q = ("Excellent" if _dm_meta.get("best_auc", 0) >= 0.90
                     else "Good" if _dm_meta.get("best_auc", 0) >= 0.80 else "Fair")
            _dk1, _dk2, _dk3 = st.columns(3)
            with _dk1: st.metric("Customers", "7,043")
            with _dk2: st.metric("Quality", _dm_q)
            with _dk3: st.metric("Churn Rate", "26.5%")
            st.write("")
            if st.button("Load Demo →", type="primary", use_container_width=True):
                if session_ready(_demo_dir):
                    _set("analysis_done", True)
                    _set("session_dir", str(_demo_dir))
                    _set("demo_mode", True)
                    st.rerun()
                else:
                    st.error("Demo data not found — run the pipeline first.")

        # sample output preview
        if _dm_preds is not None and not _dm_preds.empty:
            st.write(""); st.write("")
            st.markdown('<span class="sec">Sample Output Preview</span>',
                        unsafe_allow_html=True)
            _tc2  = _dm_preds["risk_tier"].value_counts().to_dict()
            _nt2  = len(_dm_preds)
            _na2  = _tc2.get("Critical", 0) + _tc2.get("High", 0)
            _rev2 = _na2 * cfg.business.avg_customer_monthly_value
            _ps1, _ps2, _ps3, _ps4, _ps5 = st.columns(5)
            with _ps1: st.metric("Customers Analysed", f"{_nt2:,}")
            with _ps2: st.metric("Needs Action", f"{_na2:,}",
                                  f"{_tc2.get('Critical',0):,} Critical")
            with _ps3: st.metric("Critical Risk", f"{_tc2.get('Critical',0):,}")
            with _ps4: st.metric("High Risk", f"{_tc2.get('High',0):,}")
            with _ps5: st.metric("Revenue at Risk",
                                  f"${_rev2:,.0f}", "monthly")

        # upload flow
        if _uploaded:
            st.markdown("---")
            try:
                _raw   = _uploaded.read()
                _df_up = None
                for _enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
                    try:
                        _df_up = pd.read_csv(io.BytesIO(_raw), encoding=_enc)
                        if _df_up.shape[1] > 1:
                            break
                    except Exception:
                        continue
            except Exception as _e:
                st.error(f"Read error: {_e}")
                st.stop()

            _tmp = _ROOT / "data" / "sessions" / "_upload_tmp.csv"
            _tmp.parent.mkdir(parents=True, exist_ok=True)
            _tmp.write_bytes(_raw)

            from src.intelligence.churn_detector import detect_churn_column, detect_id_column, encode_target
            _churn_col = (
                cfg.dataset.target_column
                if cfg.dataset.target_column in _df_up.columns
                else detect_churn_column(
                    _df_up,
                    hints=list(cfg.intelligence.churn_column_hints),
                    churn_rate_min=cfg.intelligence.churn_rate_min,
                    churn_rate_max=cfg.intelligence.churn_rate_max,
                )
            )
            _id_col = (
                cfg.dataset.customer_id_column
                if cfg.dataset.customer_id_column in _df_up.columns
                else detect_id_column(_df_up, hints=list(cfg.intelligence.id_column_hints))
            )

            if not _churn_col:
                st.error("Churn column not detected. Set `dataset.target_column` in config.yaml.")
                st.stop()

            _y_prev     = encode_target(_df_up[_churn_col])
            _churn_rate = float(_y_prev.dropna().mean())

            st.markdown('<span class="sec">Dataset Profile</span>', unsafe_allow_html=True)
            _dp1, _dp2, _dp3, _dp4 = st.columns(4)
            with _dp1: st.metric("Customers", f"{len(_df_up):,}")
            with _dp2: st.metric("Columns", f"{len(_df_up.columns)}")
            with _dp3: st.metric("Churn Column", f"'{_churn_col}'")
            with _dp4: st.metric("Churn Rate", f"{_churn_rate:.1%}")

            if _id_col:
                st.caption(f"ID column detected: `{_id_col}` — excluded from model features")

            st.write("")
            with st.expander("Column detection preview", expanded=False):
                from src.intelligence.dataset_profiler import profile_dataset
                _profile   = profile_dataset(
                    _df_up,
                    id_column_hints=list(cfg.intelligence.id_column_hints),
                    id_range_magnitude_threshold=cfg.intelligence.id_range_magnitude_threshold,
                )
                _ct_df = pd.DataFrame([
                    {"Column": col, "Detected Type": dtype}
                    for col, dtype in _profile.get("column_types", {}).items()
                ])
                st.dataframe(_ct_df, use_container_width=True, hide_index=True)

            st.write("")
            st.markdown('<span class="sec">Training Mode</span>', unsafe_allow_html=True)
            _m1, _m2 = st.columns(2)
            with _m1:
                _mode = st.radio(
                    "mode", ["quick", "deep"],
                    label_visibility="collapsed",
                    format_func=lambda x: (
                        "Quick  ·  3–5 min  ·  ~0.84 AUC" if x == "quick"
                        else "Best Accuracy  ·  15–25 min  ·  Full Optuna"
                    ),
                )
            with _m2:
                st.caption(
                    "Quick: 6 models + stacked ensemble, parallel training, SMOTE.\n\n"
                    "Best Accuracy: Optuna tunes LightGBM, XGBoost, CatBoost for maximum AUC."
                )
            st.write("")
            if st.button("Start Analysis →", type="primary"):
                _set("upload_path", str(_tmp))
                _set("quick_mode", _mode == "quick")
                _set("demo_mode", False)
                _set("run_training", True)
                st.rerun()

    # ── results state ─────────────────────────────────────────────────────────
    if _has():
        _an_dir   = Path(st.session_state["session_dir"])
        _an_demo  = st.session_state.get("demo_mode", False)
        _an_data  = load_session(_an_dir)
        _an_meta  = _an_data["meta"]
        _an_preds = _an_data["predictions"]
        _an_shap  = _an_data["shap_summary"]
        _an_sv    = _an_data["shap_values"]
        _an_fn    = _an_data["feat_names"]
        _dq_warns = _an_meta.get("data_quality_warnings", [])

        _an_nt   = len(_an_preds)
        _an_tc   = _an_preds["risk_tier"].value_counts().to_dict()
        _an_act  = _an_tc.get("Critical", 0) + _an_tc.get("High", 0)
        _an_rev  = _an_act * cfg.business.avg_customer_monthly_value
        _an_auc  = _an_meta.get("best_auc", 0)
        _an_tag  = "IBM Telco Demo" if _an_demo else "Custom Dataset"

        _ah_l, _ah_r = st.columns([7, 1])
        with _ah_l:
            st.markdown(
                f'<p class="page-title">{_an_tag} — Analysis Results</p>',
                unsafe_allow_html=True)
            st.markdown(
                f'<p class="page-sub">{_an_nt:,} customers · Best model: '
                f'{_an_meta.get("best_model","").replace("_"," ").title()} '
                f'(AUC {_an_auc:.4f})</p>',
                unsafe_allow_html=True)
        with _ah_r:
            st.write("")
            if st.button("↺  Reset", type="secondary", key="an_reset"):
                for k in ["analysis_done", "session_dir", "demo_mode",
                          "upload_path", "quick_mode"]:
                    st.session_state.pop(k, None)
                st.rerun()

        _an_conf = "Excellent" if _an_auc >= 0.90 else ("Good" if _an_auc >= 0.80 else "Fair")
        _ak1, _ak2, _ak3, _ak4, _ak5 = st.columns(5)
        with _ak1: st.metric("Customers Analysed", f"{_an_nt:,}")
        with _ak2: st.metric("Immediate Action Needed", f"{_an_act:,}",
                              f"{_an_tc.get('Critical',0):,} Critical · "
                              f"{_an_tc.get('High',0):,} High")
        with _ak3: st.metric("Critical Risk", f"{_an_tc.get('Critical',0):,}")
        with _ak4: st.metric("Revenue at Risk",
                              format_currency(_an_rev, cfg.business.currency), "monthly")
        with _ak5: st.metric("Prediction Quality", _an_conf, f"AUC {_an_auc:.4f}")

        if _dq_warns:
            with st.expander(f"Data Quality Notes ({len(_dq_warns)})", expanded=False):
                for _w in _dq_warns:
                    st.warning(_w)

        st.write("")

        # customer risk table
        st.markdown('<span class="sec">Customer Risk Table</span>', unsafe_allow_html=True)
        _af1, _af2, _af3, _af4 = st.columns(4)
        with _af1:
            _an_tf = st.multiselect(
                "Filter tier", ["Critical", "High", "Medium", "Low"],
                default=["Critical", "High"], key="an_tier_filter")
        with _af2:
            _an_pmin = st.slider("Min risk %", 0, 100, 0, 5, format="%d%%", key="an_pmin") / 100
        with _af3:
            _an_sc = st.selectbox(
                "Sort by",
                ["churn_probability", "risk_tier"],
                format_func=lambda x: "Churn Risk %" if x == "churn_probability" else "Risk Tier",
                key="an_sort")
        with _af4:
            _an_srch = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG",
                                      key="an_search")

        _an_filt = _an_preds.copy()
        if _an_tf:
            _an_filt = _an_filt[_an_filt["risk_tier"].isin(_an_tf)]
        _an_filt = _an_filt[_an_filt["churn_probability"] >= _an_pmin]
        if _an_srch:
            _an_filt = _an_filt[
                _an_filt["customer_id"].astype(str).str.contains(_an_srch, case=False, na=False)
            ]
        _an_filt = _an_filt.sort_values(
            _an_sc, ascending=(_an_sc == "risk_tier")
        )  # no reset_index — preserves SHAP alignment

        st.caption(f"{len(_an_filt):,} of {_an_nt:,} customers shown")

        _an_disp = _an_filt.head(500)[["customer_id", "churn_probability", "risk_tier"]].copy()
        _an_disp["churn_probability"] = (
            (_an_disp["churn_probability"] * 100).round(1).astype(str) + "%"
        )
        _an_disp.columns = ["Customer ID", "Churn Risk %", "Risk Tier"]
        _an_disp = _an_disp.reset_index(drop=True)
        st.dataframe(_an_disp, use_container_width=True, hide_index=True, height=300)

        st.write(""); st.write("")

        # SHAP insight panel
        st.markdown('<span class="sec">Customer Churn Insight</span>',
                    unsafe_allow_html=True)
        _sl, _sr = st.columns([4, 6], gap="large")

        with _sl:
            st.markdown(
                '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                'margin:0 0 12px;">Top Reasons Customers Leave</p>',
                unsafe_allow_html=True)
            _an_topf = pd.DataFrame(_an_shap.get("top_features", []))
            if not _an_topf.empty:
                _df_g = _an_topf.head(10).sort_values("mean_abs_shap")
                _mx   = _df_g["mean_abs_shap"].max() or 1
                fig_g = go.Figure(go.Bar(
                    x=_df_g["mean_abs_shap"],
                    y=_df_g["feature"].map(_fmt_feat),
                    orientation="h",
                    marker_color=[
                        f"rgba(0,109,100,{0.28 + 0.72 * v / _mx:.2f})"
                        for v in _df_g["mean_abs_shap"]
                    ],
                    marker_line_width=0,
                    hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
                ))
                fig_g.update_layout(**chart_layout(
                    height=320, margin=dict(t=8, b=8, l=200, r=20),
                    xaxis_title="Mean |SHAP|"))
                st.plotly_chart(fig_g, use_container_width=True,
                                config={"displayModeBar": False})

        with _sr:
            st.markdown(
                '<p style="font-size:12.5px;font-weight:700;color:var(--t1);'
                'margin:0 0 12px;">Why is this customer at risk?</p>',
                unsafe_allow_html=True)
            _max_r = min(len(_an_filt) - 1, 499) if len(_an_filt) > 0 else 0
            if _max_r >= 0 and len(_an_filt) > 0:
                _row_i2  = st.number_input(
                    f"Row (0 – {_max_r})", min_value=0, max_value=_max_r,
                    value=0, step=1, key="an_row_sel")
                _orig_i2 = int(_an_filt.index[int(_row_i2)])
                _rd2     = _an_filt.iloc[int(_row_i2)]
                _cid2    = _rd2.get("customer_id", _orig_i2)
                _prob2   = float(_rd2["churn_probability"])
                _tier2   = _rd2["risk_tier"]

                _ci1, _ci2, _ci3 = st.columns(3)
                with _ci1: st.metric("Customer ID", str(_cid2))
                with _ci2: st.metric("Churn Risk", f"{_prob2:.0%}")
                with _ci3: st.metric("Risk Tier", _tier2)

                if _orig_i2 < _an_sv.shape[0]:
                    _sr2 = _an_sv[_orig_i2]
                    _sdf = pd.DataFrame({"feature": _an_fn, "shap_value": _sr2})
                    _pos = _sdf[_sdf["shap_value"] > 0].sort_values("shap_value", ascending=False)
                    _neg = _sdf[_sdf["shap_value"] < 0].sort_values("shap_value")

                    if not _pos.empty:
                        st.markdown(
                            '<p style="font-size:12px;font-weight:600;color:var(--t1);'
                            'margin:10px 0 6px;">Increases churn risk:</p>',
                            unsafe_allow_html=True)
                        for _, _fr in _pos.head(5).iterrows():
                            st.markdown(
                                f'<div style="padding:7px 12px;margin-bottom:5px;'
                                f'background:rgba(199,53,53,.07);border-radius:4px;'
                                f'border:1px solid rgba(199,53,53,.16);'
                                f'font-size:12.5px;color:var(--t1);">'
                                f'{_fmt_feat(_fr["feature"])}</div>',
                                unsafe_allow_html=True)

                    if not _neg.empty:
                        st.markdown(
                            '<p style="font-size:12px;font-weight:600;color:var(--t1);'
                            'margin:10px 0 6px;">Protective factors:</p>',
                            unsafe_allow_html=True)
                        for _, _fr in _neg.head(3).iterrows():
                            st.markdown(
                                f'<div style="padding:7px 12px;margin-bottom:5px;'
                                f'background:rgba(40,110,76,.07);border-radius:4px;'
                                f'border:1px solid rgba(40,110,76,.16);'
                                f'font-size:12.5px;color:var(--t1);">'
                                f'{_fmt_feat(_fr["feature"])}</div>',
                                unsafe_allow_html=True)

                    _top_pos2 = [_an_fn[i] for i in np.argsort(_sr2)[::-1] if _sr2[i] > 0]
                    if _top_pos2 and _prob2 >= cfg.thresholds.low_risk:
                        st.write("")
                        st.success(f"**Recommended action:** {_rec(_top_pos2[0])}")

        st.write(""); st.write("")

        # AI retention priorities
        st.markdown('<span class="sec">AI Retention Priorities</span>',
                    unsafe_allow_html=True)
        _pr_cols = st.columns(2, gap="large")
        for _pr_idx, _pr_tier in enumerate(["Critical", "High"]):
            _pr_mask  = _an_preds["risk_tier"] == _pr_tier
            _pr_count = int(_pr_mask.sum())
            with _pr_cols[_pr_idx]:
                if _pr_count == 0:
                    st.info(f"No {_pr_tier}-risk customers.")
                    continue
                _pr_idxs = np.where(_pr_mask.values)[0]
                _pr_shap = _an_sv[_pr_idxs]
                _pr_top_feats = []
                for _pr_row in _pr_shap:
                    _pr_pos = [i for i in np.argsort(_pr_row)[::-1] if _pr_row[i] > 0]
                    if _pr_pos:
                        _pr_top_feats.append(_an_fn[_pr_pos[0]])
                if not _pr_top_feats:
                    st.info(f"No dominant driver for {_pr_tier} tier.")
                    continue
                _pr_feat_counts = Counter(_pr_top_feats)
                _pr_top, _pr_cnt = _pr_feat_counts.most_common(1)[0]
                _pr_pct   = _pr_cnt / _pr_count * 100
                _pr_color = "#C73535" if _pr_tier == "Critical" else "#C87020"
                _pr_rgb   = _rgb(_pr_color)
                st.markdown(
                    f'<div style="background:rgba({_pr_rgb},.07);'
                    f'border:1px solid rgba({_pr_rgb},.18);'
                    f'border-radius:6px;padding:14px 16px;margin-bottom:8px;">'
                    f'<p style="font-weight:700;color:var(--t1);margin:0;">'
                    f'{_pr_tier} — {_pr_count:,} customers</p>'
                    f'<p style="color:var(--t2);font-size:12.5px;margin:4px 0 0;line-height:1.55;">'
                    f'Top driver: <b style="color:var(--t1);">{_fmt_feat(_pr_top)}</b> '
                    f'({_pr_cnt} of {_pr_count}, {_pr_pct:.0f}%)</p>'
                    f'</div>',
                    unsafe_allow_html=True)
                st.info(f"**Recommended action:** {_rec(_pr_top)}")

        st.write(""); st.write("")

        # download + score
        st.markdown('<span class="sec">Download & Score New Customers</span>',
                    unsafe_allow_html=True)
        _dl1, _dl2 = st.columns(2, gap="large")

        with _dl1:
            st.markdown(
                '<p style="font-size:12.5px;font-weight:600;color:var(--t1);'
                'margin:0 0 8px;">Download Predictions</p>',
                unsafe_allow_html=True)
            st.download_button(
                "Download predictions.csv",
                _an_preds.to_csv(index=False).encode(),
                "churn_predictions.csv", "text/csv",
                use_container_width=True,
                key="an_dl_preds",
            )
            st.caption(f"{len(_an_preds):,} rows · customer_id, churn_probability, risk_tier")

        with _dl2:
            st.markdown(
                '<p style="font-size:12.5px;font-weight:600;color:var(--t1);'
                'margin:0 0 8px;">Score New Customers</p>',
                unsafe_allow_html=True)
            _nf = st.file_uploader(
                "Upload CSV (no churn column)", type=["csv"],
                key="score_new", label_visibility="collapsed")
            if _nf:
                try:
                    _raw_n  = _nf.read()
                    _new_df = None
                    for _enc in ["utf-8", "latin-1", "cp1252"]:
                        try:
                            _new_df = pd.read_csv(io.BytesIO(_raw_n), encoding=_enc)
                            if _new_df.shape[1] > 1:
                                break
                        except Exception:
                            continue
                    from src.models.predictor import assign_risk_tiers
                    _prep    = load_preprocessors(_an_dir)
                    _model   = load_best_model(_an_dir)
                    _X_n     = _prep["feature_engineer"].transform(_new_df)
                    _X_n     = _prep["preprocessor_tree"].transform(_X_n)
                    _X_n     = _prep["selector"].transform(_X_n)
                    _probs_n = _model.predict_proba(_X_n)[:, 1]
                    _tiers_n = assign_risk_tiers(_probs_n, cfg)
                    _thresh_n = _an_meta.get("oof_threshold", _an_meta.get("threshold", 0.5))
                    _id_cols  = [c for c in [cfg.dataset.customer_id_column] if c in _new_df.columns]
                    _out_n    = _new_df[_id_cols].copy() if _id_cols else pd.DataFrame()
                    _out_n["churn_probability"] = np.round(_probs_n, 4)
                    _out_n["churn_prediction"]  = (_probs_n >= _thresh_n).astype(int)
                    _out_n["risk_tier"]         = _tiers_n
                    st.success(f"Scored {len(_out_n):,} customers")
                    st.dataframe(_out_n.head(50), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download scored_customers.csv",
                        _out_n.to_csv(index=False).encode(),
                        "scored_customers.csv", "text/csv",
                        use_container_width=True,
                        key="an_dl_scored",
                    )
                except Exception as _e:
                    st.error(f"Scoring failed: {_e}")
