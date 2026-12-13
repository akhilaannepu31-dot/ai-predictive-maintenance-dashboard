"""Page 2: Live Machine Monitoring (Simulated Demo & MQTT IoT Integration)."""

from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import BackendAPIError, api_get, api_post
from frontend.styles import plotly_dark_layout, render_digital_twin_svg, render_kpi_card, status_badge


def render_live_monitoring() -> None:
    st.markdown("## Live Machine Monitoring")
    st.caption(
        "Real-time telemetry streaming with automated ML failure prediction, anomaly scoring, "
        "and explicit separation between Simulated Demo telemetry and physical MQTT IoT hardware."
    )

    try:
        overview = api_get("/dashboard/overview")
        mqtt_status = api_get("/iot/mqtt/status")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    machines = overview["machines"]
    machine_ids = [m["machine_id"] for m in machines]

    # Hardware vs Simulated Source Banner
    col_src1, col_src2 = st.columns([1.6, 1.0])
    with col_src1:
        st.markdown(
            """
            <div class="glass-card" style="padding:0.75rem 1rem; border-left:4px solid #38bdf8;">
              <b>Telemetry Source Transparency:</b> Live simulator ticks below are tagged
              <span class="badge-sim">SIMULATED_DEMO</span> for demonstration. Physical sensor feeds
              require an active MQTT hardware broker (<span class="badge-sim">IOT_HARDWARE_MQTT</span>).
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_src2:
        connected = mqtt_status.get("connected", False)
        hw_label = "CONNECTED" if connected else "DISCONNECTED (No Hardware Broker)"
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.75rem 1rem;">
              <div style="font-size:0.78rem; color:#94a3b8;">MQTT IoT HARDWARE GATEWAY</div>
              <div style="font-weight:700; color:{'#34d399' if connected else '#fbbf24'};">{hw_label}</div>
              <div style="font-size:0.75rem; color:#64748b;">Broker: {mqtt_status['broker_host']}:{mqtt_status['broker_port']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Controls
    c_sel, c_mode, c_btn1, c_btn2, c_btn3, c_btn4 = st.columns([1.4, 1.0, 0.95, 0.95, 0.95, 0.85])
    with c_sel:
        selected_id = st.selectbox("Select Machine", machine_ids, key="live_machine_select")
    with c_mode:
        sim_mode = st.selectbox("Simulator Operating Mode", ["normal", "degrading", "critical"])
    with c_btn1:
        st.write("")
        tick_btn = st.button("Stream Live Tick", use_container_width=True, type="primary")
    with c_btn2:
        st.write("")
        fault_btn = st.button("Inject Fault Spike", use_container_width=True)
    with c_btn3:
        st.write("")
        if st.button("Auto-Stream (5x)", use_container_width=True):
            st.session_state["auto_ticks_left"] = 5
            st.session_state["auto_stream_machine"] = selected_id
            st.session_state["auto_stream_mode"] = sim_mode
    with c_btn4:
        st.write("")
        if st.button("Reset Sim", use_container_width=True):
            st.session_state["auto_ticks_left"] = 0
            try:
                api_post("/live/simulate/reset", {"machine_id": selected_id, "health_mode": sim_mode})
                st.toast(f"Reset simulator state for {selected_id} to '{sim_mode}'.")
            except BackendAPIError as exc:
                st.error(str(exc))

    col_mqtt1, col_mqtt2 = st.columns([1.0, 3.0])
    with col_mqtt1:
        if st.button("Test MQTT Broker Connect"):
            try:
                res = api_post("/iot/mqtt/connect", {})
                st.toast(res["message"])
            except BackendAPIError as exc:
                st.warning(str(exc))

    ticks_left = int(st.session_state.get("auto_ticks_left", 0))
    if tick_btn or fault_btn:
        st.session_state["auto_ticks_left"] = 0
        try:
            sim_res = api_post(
                "/live/simulate",
                {
                    "machine_id": selected_id,
                    "health_mode": sim_mode,
                    "inject_fault": fault_btn,
                },
            )
            st.session_state["last_live_result"] = sim_res
        except BackendAPIError as exc:
            st.error(str(exc))
    elif ticks_left > 0:
        target_m = st.session_state.get("auto_stream_machine", selected_id)
        target_mode = st.session_state.get("auto_stream_mode", sim_mode)
        try:
            sim_res = api_post(
                "/live/simulate",
                {"machine_id": target_m, "health_mode": target_mode, "inject_fault": False},
            )
            st.session_state["last_live_result"] = sim_res
            st.session_state["auto_ticks_left"] = ticks_left - 1
        except BackendAPIError as exc:
            st.session_state["auto_ticks_left"] = 0
            st.error(str(exc))

    # Load history for selected machine
    try:
        hist = api_get(f"/machines/{selected_id}/history", params={"limit": 35})
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    readings = hist["readings"]
    preds = hist["predictions"]
    if not readings:
        st.info("No sensor history found yet. Click 'Stream Live Tick' to start live telemetry.")
        return

    latest = readings[-1]
    latest_pred = preds[-1] if preds else {}
    risk_status = latest_pred.get("risk_status", "Healthy")

    # Alert banner if critical/warning
    if risk_status == "Critical":
        st.error(
            f"CRITICAL ALERT on {selected_id}: Failure probability {latest_pred.get('failure_probability', 0):.1%} "
            f"| Anomaly score {latest_pred.get('anomaly_score', 0):.2f} [{latest['data_source']}]"
        )
    elif risk_status == "Warning":
        st.warning(
            f"WARNING on {selected_id}: Elevated risk ({latest_pred.get('failure_probability', 0):.1%}) "
            f"or abnormal reading detected [{latest['data_source']}]"
        )

    # Sensor KPI rows (3x2 layout for crisp readability across screen widths)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Process Temp", f"{latest['process_temp_k']:.1f} K", f"Air: {latest['air_temp_k']:.1f} K")
    with k2:
        render_kpi_card("Vibration", f"{latest['vibration_mm_s']:.2f} mm/s", "ISO Ref < 4.5", "#38bdf8")
    with k3:
        render_kpi_card("Speed (RPM)", f"{latest['rpm']:.0f}", "Rotational Speed")

    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card("Torque", f"{latest['torque_nm']:.1f} Nm", f"Wear: {latest['tool_wear_min']:.0f} min")
    with k5:
        render_kpi_card("Pressure", f"{latest['pressure_bar']:.2f} bar", f"Hours: {latest['operating_hours']:.0f} h")
    with k6:
        fail_p = latest_pred.get("failure_probability", 0.0)
        accent = "#f87171" if risk_status == "Critical" else ("#fbbf24" if risk_status == "Warning" else "#34d399")
        render_kpi_card("ML Fail Prob", f"{fail_p:.1%}", f"Status: {risk_status}", accent)

    df_r = pd.DataFrame(readings)
    df_r["step"] = range(1, len(df_r) + 1)
    df_p = pd.DataFrame(preds)
    if not df_p.empty:
        df_p["step"] = range(1, len(df_p) + 1)

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=df_r["step"], y=df_r["process_temp_k"], name="Process Temp (K)", line=dict(color="#00f0ff", width=2.5)))
        fig1.add_trace(go.Scatter(x=df_r["step"], y=df_r["air_temp_k"], name="Air Temp (K)", line=dict(color="#3b82f6", width=2)))
        plotly_dark_layout(fig1, f"Live Thermal Trend — {selected_id} [{latest['data_source']}]", height=320)
        st.plotly_chart(fig1, use_container_width=True)

    with c_chart2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df_r["step"], y=df_r["vibration_mm_s"], name="Vibration (mm/s)", line=dict(color="#fbbf24", width=2.5)))
        fig2.add_trace(go.Scatter(x=df_r["step"], y=df_r["torque_nm"] / 10.0, name="Torque / 10 (Nm)", line=dict(color="#a855f7", width=2)))
        plotly_dark_layout(fig2, "Vibration & Mechanical Torque Trend", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    c_twin, c_prob = st.columns([1.0, 1.5])
    with c_twin:
        st.markdown(render_digital_twin_svg(selected_id, risk_status), unsafe_allow_html=True)
        st.markdown(
            f"<div style='text-align:center;'>Live Status: {status_badge(risk_status)} &nbsp; "
            f"<span class='badge-sim'>{latest['data_source']}</span></div>",
            unsafe_allow_html=True,
        )
    with c_prob:
        if not df_p.empty:
            fig3 = go.Figure()
            fig3.add_trace(
                go.Scatter(
                    x=df_p["step"],
                    y=df_p["failure_probability"],
                    name="Failure Probability",
                    fill="tozeroy",
                    line=dict(color="#f87171", width=2.5),
                )
            )
            fig3.add_trace(
                go.Scatter(
                    x=df_p["step"],
                    y=df_p["anomaly_score"],
                    name="Anomaly Score",
                    line=dict(color="#00f0ff", width=2, dash="dot"),
                )
            )
            plotly_dark_layout(fig3, "Continuous ML Risk & Anomaly Trajectory", height=310)
            st.plotly_chart(fig3, use_container_width=True)

    c_rpm, c_adv = st.columns([1.2, 1.0])
    with c_rpm:
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=df_r["step"], y=df_r["rpm"], name="Speed (RPM)", line=dict(color="#38bdf8", width=2.2)))
        fig4.add_trace(go.Scatter(x=df_r["step"], y=df_r["pressure_bar"] * 100.0, name="Pressure x100 (bar)", line=dict(color="#10b981", width=2)))
        plotly_dark_layout(fig4, "Live Rotational Speed (RPM) & Line Pressure Trend", height=290)
        st.plotly_chart(fig4, use_container_width=True)

    with c_adv:
        last_live = st.session_state.get("last_live_result")
        if last_live and last_live.get("sensor_reading", {}).get("machine_id") == selected_id:
            rec = last_live.get("recommendations", {})
            actions_html = "".join(f"<li>{a}</li>" for a in rec.get("recommended_actions", [])[:4])
            st.markdown(
                f"""
                <div class="glass-card">
                  <div style="color:#00f0ff; font-weight:700; font-size:0.9rem;">LIVE ADVISORY RECOMMENDATIONS</div>
                  <div style="font-size:0.84rem; margin-top:0.35rem;"><b>Priority:</b> {rec.get('priority', 'N/A')}</div>
                  <p style="font-size:0.82rem; color:#cbd5e1; margin-top:0.25rem;">{rec.get('advisory_summary', '')}</p>
                  <ul style="font-size:0.8rem; padding-left:1.1rem;">{actions_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Stream a live tick to view real-time ML advisory actions for this asset.")

    # Continue live auto-stream if ticks remain
    if int(st.session_state.get("auto_ticks_left", 0)) > 0:
        time.sleep(0.55)
        st.rerun()
