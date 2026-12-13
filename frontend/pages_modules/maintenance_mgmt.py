"""Page 7: Maintenance Management & Advisory Recommendations."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIError, api_get, api_patch, api_post
from frontend.styles import status_badge


def render_maintenance_management() -> None:
    st.markdown("## Maintenance Management & AI Advisories")
    st.caption(
        "Data-driven maintenance recommendations, priority tracking, inspection scheduling, "
        "and historical maintenance logs. Advisories support engineering judgment rather than replacing physical diagnostics."
    )

    try:
        overview = api_get("/dashboard/overview")
        maint = api_get("/maintenance")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    machines = overview["machines"]
    records = maint["records"]

    # Highlight machines needing attention based on current ML status
    at_risk = [m for m in machines if m["health_status"] in {"Critical", "Warning"}]
    st.markdown(f"### AI-Flagged Machines Requiring Review ({len(at_risk)})")
    if at_risk:
        cols = st.columns(min(3, len(at_risk)))
        for idx, m in enumerate(sorted(at_risk, key=lambda x: x["last_failure_prob"], reverse=True)[:3]):
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="glass-card">
                      <div style="display:flex; justify-content:space-between; align-items:center;">
                        <b>{m['machine_id']}</b>
                        {status_badge(m['health_status'])}
                      </div>
                      <div style="font-size:0.85rem; color:#cbd5e1; margin-top:0.35rem;">{m['name']}</div>
                      <div style="font-size:0.8rem; color:#94a3b8; margin-top:0.25rem;">
                        Failure Risk: <b>{m['last_failure_prob']:.1%}</b> | Anomaly: <b>{m['last_anomaly_score']:.2f}</b>
                      </div>
                      <div style="font-size:0.75rem; color:#38bdf8; margin-top:0.3rem;">
                        Recommended: Inspect telemetry & schedule preventive check.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.success("All monitored machines are currently in Healthy baseline status.")

    col_form, col_table = st.columns([1.0, 1.6], gap="large")

    with col_form:
        st.markdown("### Schedule Maintenance / Inspection")
        with st.form("schedule_maint_form"):
            m_id = st.selectbox("Machine ID", [m["machine_id"] for m in machines])
            prio = st.selectbox("Priority", ["High / Immediate Review", "Medium / Preventive", "Low / Routine"])
            action = st.text_area(
                "Recommended Action",
                value="Inspect vibration levels, thermal gradient, and torque load coupling.",
            )
            assignee = st.text_input("Assigned Engineer", value="Arjun Mehta")
            sched_date = st.date_input("Scheduled Date", value=date.today() + timedelta(days=1))
            est_cost = st.number_input("Estimated Cost (USD)", 0.0, 50000.0, 950.0, 50.0)
            dt_hours = st.number_input("Planned Downtime (Hours)", 0.0, 100.0, 2.5, 0.5)
            submit_m = st.form_submit_button("Create Maintenance Work Order", type="primary")

        if submit_m:
            try:
                api_post(
                    "/maintenance",
                    {
                        "machine_id": m_id,
                        "priority": prio,
                        "recommended_action": action,
                        "assigned_to": assignee,
                        "scheduled_date": str(sched_date),
                        "estimated_cost_usd": est_cost,
                        "downtime_hours": dt_hours,
                    },
                )
                st.success(f"Scheduled work order for {m_id}.")
                st.rerun()
            except BackendAPIError as exc:
                st.error(str(exc))

    with col_table:
        st.markdown("### Maintenance Records & Inspection Status")
        if records:
            df_rec = pd.DataFrame(records)
            status_filter = st.multiselect(
                "Filter by Status",
                ["Pending Inspection", "Scheduled", "In Progress", "Completed"],
                default=["Pending Inspection", "Scheduled", "In Progress", "Completed"],
            )
            filtered = df_rec[df_rec["status"].isin(status_filter)]
            st.dataframe(
                filtered[
                    [
                        "id",
                        "machine_id",
                        "priority",
                        "status",
                        "scheduled_date",
                        "assigned_to",
                        "estimated_cost_usd",
                        "downtime_hours",
                        "recommended_action",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Update Work Order Status")
            u1, u2, u3 = st.columns([1.0, 1.2, 1.0])
            with u1:
                rec_id = st.selectbox("Work Order ID", df_rec["id"].tolist())
            with u2:
                new_status = st.selectbox("New Status", ["Pending Inspection", "Scheduled", "In Progress", "Completed"])
            with u3:
                st.write("")
                if st.button("Update Status", use_container_width=True):
                    try:
                        api_patch(f"/maintenance/{rec_id}", {"status": new_status})
                        st.success(f"Updated record #{rec_id} to {new_status}.")
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))
        else:
            st.info("No maintenance records found.")
