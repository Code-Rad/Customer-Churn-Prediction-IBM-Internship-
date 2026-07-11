"""Redirect stub — Model Performance is now in the main app (Models tab)."""
import streamlit as st

st.set_page_config(page_title="CHURN·AI", page_icon="◈", layout="wide",
                   initial_sidebar_state="collapsed")
st.info("Model Performance has moved. Open the main dashboard and use the **Models** tab.")
st.page_link("app.py", label="← Go to CHURN·AI Dashboard", icon="◈")
