"""Page 8: Industry Analytics & Business Impact."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import BackendAPIError, api_get
from frontend.styles import plotly_dark_layout, render_kpi_card


def render_industry_analytics() -> None:
    st.markdown("## Industry Analytics & Business Impact")
    st.caption(
        "Cross-sector equipment reliability, availability, downtime hours, maintenance costs, "
        "and modeled avoided outage impact across target industrial domains."
    )

    try:
        ind_data = api_get("/analytics/industry")
        overview = api_get("/dashboard/overview")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    sectors = ind_data["sectors"]
    df_sec = pd.DataFrame(sectors)

    st.info(ind_data["metric_note"])

    total_cost = df_sec["recorded_maintenance_cost_usd"].sum()
    total_dt = df_sec["recorded_downtime_hours"].sum()
    total_saved = df_sec["estimated_avoided_downtime_cost_usd"].sum()
    avg_avail = overview["kpis"]["avg_availability_pct"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Fleet Availability", f"{avg_avail}%", "Database Fleet Avg", "#00f0ff")
    with c2:
        render_kpi_card("Recorded Maint Cost", f"${total_cost:,.0f}", "Logged Work Orders", "#38bdf8")
    with c3:
        render_kpi_card("Planned Downtime", f"{total_dt:.1f} hrs", "Logged Maintenance Hours", "#fbbf24")
    with c4:
        render_kpi_card("Est. Avoided Outage", f"${total_saved:,.0f}", "Modeled Proactive Impact", "#34d399")

    col_1, col_2 = st.columns(2)
    with col_1:
        fig_h = px.bar(
            df_sec,
            x="industry_sector",
            y="avg_health_index",
            color="avg_availability_pct",
            color_continuous_scale="Tealgrn",
            labels={"industry_sector": "Industry Sector", "avg_health_index": "Avg Health Index (%)"},
        )
        plotly_dark_layout(fig_h, "Sector-Wise Equipment Health & Availability", height=360)
        st.plotly_chart(fig_h, use_container_width=True)

    with col_2:
        cost_melt = df_sec.melt(
            id_vars="industry_sector",
            value_vars=["recorded_maintenance_cost_usd", "estimated_avoided_downtime_cost_usd"],
            var_name="Cost Category",
            value_name="USD",
        )
        cost_melt["Cost Category"] = cost_melt["Cost Category"].replace(
            {
                "recorded_maintenance_cost_usd": "Recorded Maintenance Cost (Actual Log)",
                "estimated_avoided_downtime_cost_usd": "Modeled Avoided Outage Cost (Estimated)",
            }
        )
        fig_c = px.bar(
            cost_melt,
            x="industry_sector",
            y="USD",
            color="Cost Category",
            barmode="group",
            color_discrete_sequence=["#3b82f6", "#10b981"],
        )
        plotly_dark_layout(fig_c, "Maintenance Spend vs Modeled Avoided Downtime Cost", height=360)
        st.plotly_chart(fig_c, use_container_width=True)

    st.markdown("### Target Industry Sector Benchmark Summary")
    df_display = df_sec.copy()
    df_display["reference_organizations"] = df_display["reference_organizations"].apply(
        lambda x: ", ".join(x) + " (Target Application)"
    )
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    st.markdown("### Generate & Export Analytical Reports")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.download_button(
            "Download Sector Summary (CSV)",
            data=df_display.to_csv(index=False).encode("utf-8"),
            file_name="aura_pm_industry_analytics.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_r2:
        if st.button("Prepare Full Executive Report (JSON)", use_container_width=True):
            try:
                report_json = api_get("/reports/export")
                st.session_state["exported_report_json"] = json.dumps(report_json, indent=2)
            except BackendAPIError as exc:
                st.error(str(exc))
        if "exported_report_json" in st.session_state:
            st.download_button(
                "Download Full Executive Report (JSON)",
                data=st.session_state["exported_report_json"].encode("utf-8"),
                file_name="aura_pm_executive_report.json",
                mime="application/json",
                use_container_width=True,
            )
