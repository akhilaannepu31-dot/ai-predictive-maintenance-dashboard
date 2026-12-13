"""Page 1: AI Command Center."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import BackendAPIError, api_get
from frontend.styles import plotly_dark_layout, render_digital_twin_svg, render_kpi_card


def render_command_center() -> None:
    st.markdown("## AI Command Center")
    st.caption("Real-time fleet overview, equipment health distribution, availability, and active system alerts.")

    try:
        data = api_get("/dashboard/overview")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    kpis = data["kpis"]
    machines = data["machines"]
    alerts = data["recent_alerts"]

    # Row 1 & Row 2 KPIs (3x2 layout prevents squeezed wrapping on medium screens)
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Monitored", str(kpis["total_machines"]), "Active Fleet Nodes")
    with c2:
        render_kpi_card("Healthy Assets", str(kpis["healthy_machines"]), "Nominal Envelope", "#34d399")
    with c3:
        render_kpi_card("Warning Assets", str(kpis["warning_machines"]), "Monitor / Inspect", "#fbbf24")

    c4, c5, c6 = st.columns(3)
    with c4:
        render_kpi_card("Critical Assets", str(kpis["critical_machines"]), "Elevated Risk", "#f87171")
    with c5:
        render_kpi_card("Equipment Health", f"{kpis['overall_health_index']}%", "Composite AI Score", "#38bdf8")
    with c6:
        render_kpi_card("Fleet Availability", f"{kpis['avg_availability_pct']}%", "Fleet Uptime", "#00f0ff")

    df_machines = pd.DataFrame(machines)
    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        if not df_machines.empty:
            fig = px.bar(
                df_machines.sort_values("last_failure_prob", ascending=False),
                x="machine_id",
                y="last_failure_prob",
                color="health_status",
                color_discrete_map={
                    "Healthy": "#10b981",
                    "Warning": "#f59e0b",
                    "Critical": "#ef4444",
                },
                hover_data=["name", "industry_sector", "last_anomaly_score", "last_data_source"],
                labels={"last_failure_prob": "Failure Probability", "machine_id": "Machine ID"},
            )
            plotly_dark_layout(fig, "Fleet Failure Risk Profile by Machine", height=360)
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # Highlight highest-risk machine in Digital Twin viewer
        top_risk = max(machines, key=lambda m: m["last_failure_prob"]) if machines else None
        if top_risk:
            st.markdown(
                render_digital_twin_svg(top_risk["machine_id"], top_risk["health_status"]),
                unsafe_allow_html=True,
            )
            st.info(
                f"Focus Asset: **{top_risk['machine_id']}** ({top_risk['name']}) — "
                f"Failure Prob: **{top_risk['last_failure_prob']:.1%}**, "
                f"Source: `{top_risk['last_data_source']}`"
            )

    col_tbl, col_alerts = st.columns([1.4, 1.0], gap="large")
    with col_tbl:
        st.markdown("### Monitored Industrial Fleet")
        if not df_machines.empty:
            display_df = df_machines[
                [
                    "machine_id",
                    "name",
                    "industry_sector",
                    "health_status",
                    "last_health_index",
                    "last_failure_prob",
                    "last_anomaly_score",
                    "availability_pct",
                    "last_data_source",
                ]
            ].rename(
                columns={
                    "machine_id": "Machine ID",
                    "name": "Asset Name",
                    "industry_sector": "Sector",
                    "health_status": "Status",
                    "last_health_index": "Health %",
                    "last_failure_prob": "Fail Prob",
                    "last_anomaly_score": "Anomaly",
                    "availability_pct": "Avail %",
                    "last_data_source": "Data Source",
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col_alerts:
        st.markdown("### Recent Alerts & Audit Stream")
        if alerts:
            for al in alerts[:8]:
                sev = al["severity"]
                border = "#ef4444" if sev == "CRITICAL" else ("#f59e0b" if sev == "WARNING" else "#38bdf8")
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding:0.7rem 0.9rem; border-left:4px solid {border};">
                      <div style="font-size:0.74rem; color:#94a3b8;">{al['timestamp'][:19]} // {al['event_type']}</div>
                      <div style="font-size:0.84rem; color:#e2e8f0; margin-top:0.15rem;">{al['details']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recent system alerts.")
