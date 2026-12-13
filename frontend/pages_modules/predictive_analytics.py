"""Page 6: Predictive Analytics & Remaining Useful Life (NASA C-MAPSS)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import BackendAPIError, api_get
from frontend.styles import plotly_dark_layout, render_kpi_card


def render_predictive_analytics() -> None:
    st.markdown("## Predictive Analytics & Remaining Useful Life (RUL)")
    st.caption(
        "Sequential equipment degradation analysis and Remaining Useful Life (RUL) estimation "
        "trained on the NASA C-MAPSS Turbofan Engine Dataset (FD001)."
    )

    try:
        rul_data = api_get("/analytics/rul")
        eval_data = api_get("/models/evaluation")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    report = rul_data["report"]
    st.warning(f"Scientific Scope Note: {report['applicability_note']}")

    best_name = report["best_model_name"]
    best_metrics = next(m for m in report["models"] if m["model_name"] == best_name)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Best RUL Model", best_name.replace(" Regressor", ""), "C-MAPSS FD001")
    with c2:
        render_kpi_card("RMSE", f"{best_metrics['rmse_cycles']} cyc", "Test Last-Cycle Error", "#00f0ff")
    with c3:
        render_kpi_card("MAE", f"{best_metrics['mae_cycles']} cyc", "Mean Absolute Error", "#38bdf8")
    with c4:
        render_kpi_card("R2 Score", f"{best_metrics['r2_score']}", f"{report['test_engines_evaluated']} Engines Tested", "#34d399")

    # RUL Model Comparison Table & Predicted vs Actual Scatter
    col_l, col_r = st.columns([1.0, 1.35])
    with col_l:
        st.markdown("### RUL Regression Models Comparison")
        st.dataframe(pd.DataFrame(report["models"]), use_container_width=True, hide_index=True)

        eda = eval_data.get("eda_summary", {})
        if eda:
            st.markdown("### AI4I Failure Mode Breakdown (Historical EDA)")
            fm = pd.DataFrame(
                list(eda.get("failure_mode_breakdown", {}).items()),
                columns=["Failure Mode", "Occurrences"],
            )
            fig_fm = px.bar(fm, x="Failure Mode", y="Occurrences", color="Occurrences", color_continuous_scale="Blues")
            plotly_dark_layout(fig_fm, "AI4I 2020 Dataset Failure Modes (TWF/HDF/PWF/OSF/RNF)", height=270)
            st.plotly_chart(fig_fm, use_container_width=True)

    with col_r:
        df_preds = pd.DataFrame(rul_data.get("test_engine_predictions", []))
        if not df_preds.empty:
            fig_sc = px.scatter(
                df_preds,
                x="RUL",
                y="predicted_RUL",
                color=(df_preds["predicted_RUL"] <= 30).map({True: "Maintenance Due (<=30 cyc)", False: "Adequate Life (>30 cyc)"}),
                color_discrete_map={"Maintenance Due (<=30 cyc)": "#ef4444", "Adequate Life (>30 cyc)": "#00f0ff"},
                hover_data=["unit_id", "cycle"],
                labels={"RUL": "True RUL (cycles)", "predicted_RUL": "Predicted RUL (cycles)"},
            )
            fig_sc.add_trace(
                go.Scatter(x=[0, 125], y=[0, 125], mode="lines", name="Ideal y=x", line=dict(color="#94a3b8", dash="dash"))
            )
            plotly_dark_layout(fig_sc, "NASA C-MAPSS FD001 Test Engines: Predicted vs Actual RUL", height=420)
            st.plotly_chart(fig_sc, use_container_width=True)

    # Engine sensor degradation trajectories
    trajs = rul_data.get("sample_trajectories", {})
    if trajs:
        st.markdown("### Sequential Degradation Sensor Trajectories")
        eng_choice = st.selectbox("Select NASA C-MAPSS Engine Unit", list(trajs.keys()))
        df_tr = pd.DataFrame(trajs[eng_choice])

        t1, t2 = st.columns(2)
        with t1:
            fig_t1 = go.Figure()
            fig_t1.add_trace(go.Scatter(x=df_tr["cycle"], y=df_tr["sensor_11"], name="Sensor 11 (Static Pressure)", line=dict(color="#f59e0b", width=2.2)))
            fig_t1.add_trace(go.Scatter(x=df_tr["cycle"], y=df_tr["sensor_4"] / 30.0, name="Sensor 4 / 30 (LPT Temp)", line=dict(color="#00f0ff", width=2.2)))
            plotly_dark_layout(fig_t1, f"{eng_choice} — Run-to-Failure Sensor Degradation", height=320)
            st.plotly_chart(fig_t1, use_container_width=True)
        with t2:
            fig_t2 = px.area(df_tr, x="cycle", y="RUL", color_discrete_sequence=["#38bdf8"])
            plotly_dark_layout(fig_t2, f"{eng_choice} — Remaining Useful Life Countdown (Cycles)", height=320)
            st.plotly_chart(fig_t2, use_container_width=True)

    # Engines needing near-term maintenance
    if not df_preds.empty:
        due = df_preds[df_preds["predicted_RUL"] <= 35].sort_values("predicted_RUL")
        st.markdown(f"### Turbofan Units Approaching Maintenance Window ({len(due)} engines <= 35 predicted cycles)")
        st.dataframe(due, use_container_width=True, hide_index=True)
