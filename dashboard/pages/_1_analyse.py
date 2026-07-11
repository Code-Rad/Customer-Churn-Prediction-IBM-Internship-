"""Redirect stub — Analyse page is now in the main app (Analyse tab)."""
import streamlit as st

st.set_page_config(page_title="CHURN·AI", page_icon="◈", layout="wide",
                   initial_sidebar_state="collapsed")
st.info("The Analyse page has moved. Open the main dashboard and use the **Analyse** tab.")
st.page_link("app.py", label="← Go to CHURN·AI Dashboard", icon="◈")
