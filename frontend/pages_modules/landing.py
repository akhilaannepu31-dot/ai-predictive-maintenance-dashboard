"""Futuristic AI Industrial Landing Page & Secure RBAC Login Portal."""

from __future__ import annotations

import streamlit as st

from config.settings import INDUSTRY_SECTORS
from frontend.api_client import BackendAPIError, api_post
from frontend.styles import render_factory_illustration_svg


def render_landing_and_login() -> None:
    """Render the industrial AI landing page and role-based authentication panel."""
    col_hero, col_twin = st.columns([1.25, 1.0], gap="large")

    with col_hero:
        st.markdown(
            """
            <div class="glass-card" style="padding:1.6rem 1.8rem;">
              <div style="color:#00f0ff; font-family:'JetBrains Mono', monospace; font-size:0.82rem; letter-spacing:0.12em;">
                INDUSTRY 4.0 // DIGITAL TWIN & EXPLAINABLE AI PLATFORM
              </div>
              <h1 style="margin-top:0.45rem; margin-bottom:0.7rem; font-size:2.1rem; line-height:1.2;">
                AURA-PM: Intelligent Predictive Maintenance AI
              </h1>
              <p style="color:#b8cbe6; font-size:0.98rem; line-height:1.6;">
                Continuous industrial asset monitoring powered by <b>XGBoost</b>, <b>Random Forest</b>,
                <b>Isolation Forest</b> anomaly detection, <b>NASA C-MAPSS RUL</b> degradation modeling,
                and <b>SHAP Explainable AI</b> — engineered to help maintenance teams anticipate failures
                before unplanned downtime occurs.
              </p>
              <div style="display:flex; flex-wrap:wrap; gap:0.55rem; margin-top:0.9rem;">
                <span class="badge-sim">UCI AI4I 2020 Trained</span>
                <span class="badge-sim">NASA C-MAPSS RUL</span>
                <span class="badge-sim">SHAP XAI</span>
                <span class="badge-sim">MQTT IoT Ready</span>
              </div>
              <div class="ai-pulse-line"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_twin:
        st.markdown(render_factory_illustration_svg(), unsafe_allow_html=True)

    # Login Card + Target Industry Showcase
    col_login, col_sectors = st.columns([1.0, 1.3], gap="large")

    with col_login:
        st.markdown("### Secure Role-Based Access")
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="e.g. ai_engineer, engineer, manager, analyst")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Authenticate & Launch Platform", use_container_width=True)

        if submitted:
            try:
                res = api_post("/auth/login", {"username": username, "password": password})
                st.session_state["auth_token"] = res["access_token"]
                st.session_state["username"] = res["username"]
                st.session_state["full_name"] = res["full_name"]
                st.session_state["role"] = res["role"]
                st.session_state["allowed_pages"] = res["allowed_pages"]
                st.success(f"Authenticated as {res['full_name']} ({res['role']}).")
                st.rerun()
            except BackendAPIError as exc:
                st.error(str(exc))

        with st.expander("Demo Credentials by Role (Academic / Technical Evaluation)"):
            st.markdown(
                """
                | Role | Username | Password | Scope |
                | :--- | :--- | :--- | :--- |
                | **AI Engineer** | `ai_engineer` | `AIEng@2026` | Full platform + ML & SHAP |
                | **Maintenance Engineer** | `engineer` | `Maint@2026` | Health, Alerts, Maintenance |
                | **Factory Manager** | `manager` | `Factory@2026` | Fleet KPIs, RUL, Industry |
                | **Data Analyst** | `analyst` | `Analyst@2026` | Anomalies, Trends, Reports |
                """
            )

    with col_sectors:
        st.markdown("### Target Industrial Sectors Supported")
        sec_cols = st.columns(2)
        for idx, (sector, info) in enumerate(INDUSTRY_SECTORS.items()):
            with sec_cols[idx % 2]:
                orgs = ", ".join(info["reference_organizations"])
                eq = ", ".join(info["equipment_types"][:2])
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding:0.85rem 1rem;">
                      <div style="color:#00f0ff; font-weight:700; font-size:0.92rem;">{sector}</div>
                      <div style="color:#cbd5e1; font-size:0.8rem; margin-top:0.25rem;">Assets: {eq}</div>
                      <div style="color:#7c95b6; font-size:0.75rem; margin-top:0.2rem;">Target benchmarks: {orgs}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
