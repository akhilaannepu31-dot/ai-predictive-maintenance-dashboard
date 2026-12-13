"""Page 4: Anomaly Detection (Isolation Forest)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import BackendAPIError, api_get
from frontend.styles import plotly_dark_layout, render_kpi_card


def render_anomaly_detection() -> None:
    st.markdown("## Anomaly Detection (Isolation Forest)")
    st.caption(
        "Unsupervised anomaly detection calibrated strictly on healthy training operating baselines "
        "to surface abnormal sensor combinations and early drift."
    )

    try:
        eval_data = api_get("/models/evaluation")
        overview = api_get("/dashboard/overview")
        test_preds = api_get("/models/test-predictions", params={"limit": 400})
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    anom = eval_data["anomaly_detection"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Healthy Baseline", str(anom["trained_on_healthy_samples"]), "Training Samples")
    with c2:
        render_kpi_card("Test Anomalies", str(anom["test_anomalies_detected"]), f"Out of {anom['test_total_samples']}", "#fbbf24")
    with c3:
        render_kpi_card("Failure Capture", f"{anom['test_failure_anomaly_capture_rate']:.1%}", "True Failures Flagged", "#00f0ff")
    with c4:
        render_kpi_card("Healthy False Alarm", f"{anom['test_healthy_false_alarm_rate']:.1%}", "Baseline Contamination", "#38bdf8")

    # Fleet anomaly view
    df_fleet = pd.DataFrame(overview["machines"])
    col_l, col_r = st.columns(2)

    with col_l:
        if not df_fleet.empty:
            fig_f = px.bar(
                df_fleet.sort_values("last_anomaly_score", ascending=False),
                x="machine_id",
                y="last_anomaly_score",
                color="health_status",
                color_discrete_map={"Healthy": "#10b981", "Warning": "#f59e0b", "Critical": "#ef4444"},
                labels={"last_anomaly_score": "Normalized Anomaly Score", "machine_id": "Machine ID"},
            )
            plotly_dark_layout(fig_f, "Fleet Anomaly Score Ranking", height=350)
            st.plotly_chart(fig_f, use_container_width=True)

    with col_r:
        records = test_preds.get("records", [])
        if records:
            df_t = pd.DataFrame(records)
            df_t["Outcome"] = df_t["actual_failure"].map({0: "Healthy Sample", 1: "Actual Failure"})
            fig_sc = px.scatter(
                df_t,
                x="Rotational speed (rpm)",
                y="Torque (Nm)",
                color="Outcome",
                size="failure_probability",
                color_discrete_map={"Healthy Sample": "#38bdf8", "Actual Failure": "#ef4444"},
                hover_data=["Tool wear (min)", "Temp_diff (K)", "failure_probability"],
            )
            plotly_dark_layout(fig_sc, "AI4I Test Set Operating Envelope (Torque vs RPM)", height=350)
            st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("### Abnormal Machine Conditions & Warning Notifications")
    flagged = df_fleet[df_fleet["last_anomaly_score"] >= 0.45] if not df_fleet.empty else pd.DataFrame()
    if not flagged.empty:
        st.dataframe(
            flagged[["machine_id", "name", "industry_sector", "health_status", "last_anomaly_score", "last_failure_prob", "last_data_source"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No fleet machines are currently exceeding the anomaly alert threshold.")
