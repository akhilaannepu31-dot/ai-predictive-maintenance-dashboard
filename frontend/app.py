"""Main Streamlit Application: Futuristic Industrial AI Predictive Maintenance Platform."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from frontend.pages_modules.anomaly_detection import render_anomaly_detection
from frontend.pages_modules.command_center import render_command_center
from frontend.pages_modules.explainable_ai import render_explainable_ai
from frontend.pages_modules.failure_prediction import render_failure_prediction
from frontend.pages_modules.industry_analytics import render_industry_analytics
from frontend.pages_modules.landing import render_landing_and_login
from frontend.pages_modules.live_monitoring import render_live_monitoring
from frontend.pages_modules.maintenance_mgmt import render_maintenance_management
from frontend.pages_modules.predictive_analytics import render_predictive_analytics
from frontend.styles import inject_theme

st.set_page_config(
    page_title="AURA-PM | Intelligent Predictive Maintenance AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()

PAGE_DISPATCH = {
    "AI Command Center": render_command_center,
    "Live Machine Monitoring": render_live_monitoring,
    "Failure Prediction": render_failure_prediction,
    "Anomaly Detection": render_anomaly_detection,
    "Explainable AI": render_explainable_ai,
    "Predictive Analytics": render_predictive_analytics,
    "Maintenance Management": render_maintenance_management,
    "Industry Analytics": render_industry_analytics,
}


def main() -> None:
    if "auth_token" not in st.session_state:
        with st.sidebar:
            st.markdown("### AURA-PM Platform")
            st.caption("Industrial AI // ML // SHAP XAI")
            st.info("Sign in on the main panel to unlock your role-based dashboard.")
        render_landing_and_login()
        return

    role = st.session_state.get("role", "Maintenance Engineer")
    full_name = st.session_state.get("full_name", "User")
    allowed_pages = st.session_state.get("allowed_pages") or list(PAGE_DISPATCH.keys())

    with st.sidebar:
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.85rem 1rem;">
              <div style="color:#00f0ff; font-family:'Orbitron', sans-serif; font-size:0.95rem;">AURA-PM AI</div>
              <div style="font-size:0.86rem; font-weight:600; margin-top:0.25rem;">{full_name}</div>
              <div style="font-size:0.76rem; color:#94a3b8;">Role: {role}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            options=[p for p in PAGE_DISPATCH if p in allowed_pages],
            label_visibility="collapsed",
        )
        st.markdown("---")
        if st.button("Sign Out", use_container_width=True):
            for key in ("auth_token", "username", "full_name", "role", "allowed_pages"):
                st.session_state.pop(key, None)
            st.rerun()

    render_fn = PAGE_DISPATCH.get(selected_page, render_command_center)
    render_fn()


if __name__ == "__main__":
    main()
