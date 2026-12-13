"""Page 3: Failure Prediction & ML Model Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import BackendAPIError, api_get, api_post
from frontend.styles import plotly_dark_layout, status_badge


def render_failure_prediction() -> None:
    st.markdown("## Failure Prediction & Model Evaluation")
    st.caption(
        "Real ML predictions trained on UCI AI4I 2020 (leak-free 80/20 stratified split) "
        "comparing Logistic Regression, Random Forest, and XGBoost with Recall prioritized."
    )

    try:
        eval_data = api_get("/models/evaluation")
        overview = api_get("/dashboard/overview")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    clf_report = eval_data["classification"]
    models = clf_report["models"]
    best_name = clf_report["best_model_name"]

    st.success(
        f"Active Production Classifier: **{best_name}** | Selection Criterion: `{clf_report['selection_criterion']}` "
        f"| Train Samples: {clf_report['train_samples']} | Test Samples: {clf_report['test_samples']}"
    )

    tab1, tab2, tab3 = st.tabs([
        "Interactive Machine Risk Predictor",
        "Fleet Prediction Matrix",
        "ML Model Benchmark & Confusion Matrices",
    ])

    with tab1:
        st.markdown("### Run Real-Time Failure Prediction")
        machines = overview["machines"]
        m_ids = [m["machine_id"] for m in machines]

        with st.form("predict_form"):
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                machine_id = st.selectbox("Target Machine", m_ids)
                machine_type = st.selectbox("Quality Class (AI4I Type)", ["L", "M", "H"], index=1)
            with c2:
                air_temp = st.number_input("Air Temp (K)", 260.0, 340.0, 300.2, 0.2)
                proc_temp = st.number_input("Process Temp (K)", 270.0, 350.0, 310.5, 0.2)
            with c3:
                rpm = st.number_input("Rotational Speed (RPM)", 600.0, 3500.0, 1420.0, 10.0)
                torque = st.number_input("Torque (Nm)", 5.0, 120.0, 52.0, 0.5)
            with c4:
                tool_wear = st.number_input("Tool Wear (min)", 0.0, 350.0, 185.0, 2.0)
                vibration = st.number_input("Vibration (mm/s)", 0.0, 30.0, 4.2, 0.1)
            with c5:
                pressure = st.number_input("Pressure (bar)", 0.5, 200.0, 6.5, 0.2)
                op_hours = st.number_input("Operating Hours", 0.0, 100000.0, 2400.0, 50.0)

            submitted = st.form_submit_button("Predict Failure Risk & Explain", type="primary")

        if submitted:
            try:
                res = api_post(
                    "/predict",
                    {
                        "machine_id": machine_id,
                        "machine_type": machine_type,
                        "air_temp_k": air_temp,
                        "process_temp_k": proc_temp,
                        "rpm": rpm,
                        "torque_nm": torque,
                        "tool_wear_min": tool_wear,
                        "vibration_mm_s": vibration,
                        "pressure_bar": pressure,
                        "operating_hours": op_hours,
                        "data_source": "MANUAL_INSPECTION",
                        "include_shap": True,
                    },
                )
                pred = res["prediction"]
                rec = res["recommendations"]
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(
                        f"""
                        <div class="glass-card">
                          <div style="font-size:0.85rem; color:#94a3b8;">PREDICTION OUTCOME ({pred['model_used']})</div>
                          <div style="margin:0.5rem 0;">{status_badge(pred['risk_status'])}</div>
                          <div><b>Predicted Failure Class:</b> {'FAILURE (1)' if pred['predicted_failure'] == 1 else 'NO FAILURE (0)'}</div>
                          <div><b>Failure Probability:</b> {pred['failure_probability']:.2%}</div>
                          <div><b>Prediction Confidence:</b> {pred['prediction_confidence']:.2%}</div>
                          <div><b>Health Index:</b> {pred['health_index']}%</div>
                          <div><b>Isolation Forest Anomaly:</b> {pred['anomaly_score']:.3f} ({pred['anomaly_severity']})</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_b:
                    expl = (pred.get("shap_explanation") or {}).get("engineer_explanation", "")
                    actions_html = "".join(f"<li>{a}</li>" for a in rec["recommended_actions"])
                    st.markdown(
                        f"""
                        <div class="glass-card">
                          <div style="font-size:0.85rem; color:#00f0ff;">EXPLAINABLE AI & ADVISORY</div>
                          <p style="margin-top:0.4rem;">{expl}</p>
                          <div style="font-weight:600; margin-top:0.4rem;">Priority: {rec['priority']}</div>
                          <ul style="font-size:0.86rem; padding-left:1.2rem;">{actions_html}</ul>
                          <div style="font-size:0.75rem; color:#94a3b8;">{rec['disclaimer']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                top_contribs = (pred.get("shap_explanation") or {}).get("top_contributions", [])
                if top_contribs:
                    df_sh = pd.DataFrame(top_contribs).sort_values("shap_value", ascending=True)
                    fig_sh = go.Figure(
                        go.Bar(
                            x=df_sh["shap_value"],
                            y=df_sh["label"],
                            orientation="h",
                            marker_color=["#ef4444" if v > 0 else "#10b981" for v in df_sh["shap_value"]],
                        )
                    )
                    plotly_dark_layout(fig_sh, "Top SHAP Risk Drivers for This Prediction", height=260)
                    st.plotly_chart(fig_sh, use_container_width=True)
            except BackendAPIError as exc:
                st.error(str(exc))

    with tab2:
        st.markdown("### Machine-Wise Risk Comparison")
        df_m = pd.DataFrame(overview["machines"])
        if not df_m.empty:
            fig = px.scatter(
                df_m,
                x="last_anomaly_score",
                y="last_failure_prob",
                color="health_status",
                size="operating_hours",
                hover_name="machine_id",
                color_discrete_map={"Healthy": "#10b981", "Warning": "#f59e0b", "Critical": "#ef4444"},
                labels={"last_anomaly_score": "Anomaly Score", "last_failure_prob": "Failure Probability"},
            )
            plotly_dark_layout(fig, "Machine-Wise Failure Probability vs Anomaly Score", height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                df_m[["machine_id", "name", "industry_sector", "health_status", "last_failure_prob", "last_health_index", "last_data_source"]],
                use_container_width=True,
                hide_index=True,
            )

    with tab3:
        st.markdown("### Classifier Comparison on Held-Out AI4I 2020 Test Set")
        df_models = pd.DataFrame(
            [
                {
                    "Model": m["model_name"],
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall (Priority)": m["recall"],
                    "F1-Score": m["f1_score"],
                    "ROC-AUC": m["roc_auc"],
                }
                for m in models
            ]
        )
        st.dataframe(df_models, use_container_width=True, hide_index=True)

        melted = df_models.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_cmp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_sequence=["#3b82f6", "#10b981", "#00f0ff"],
        )
        plotly_dark_layout(fig_cmp, "Model Performance Metrics Comparison", height=360)
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown("### Confusion Matrices & Feature Importance")
        cm_cols = st.columns(len(models))
        for idx, m in enumerate(models):
            with cm_cols[idx]:
                cm = m["confusion_matrix"]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Pred: Healthy (0)", "Pred: Failure (1)"],
                        y=["Actual: Healthy (0)", "Actual: Failure (1)"],
                        text=cm,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=False,
                    )
                )
                plotly_dark_layout(fig_cm, f"{m['model_name']}", height=260)
                st.plotly_chart(fig_cm, use_container_width=True)

        best_m = next(m for m in models if m["model_name"] == best_name)
        fi_df = pd.DataFrame(
            list(best_m["feature_importance"].items()),
            columns=["Feature", "Normalized Importance"],
        )
        fig_fi = px.bar(fi_df.head(10), x="Normalized Importance", y="Feature", orientation="h", color="Normalized Importance", color_continuous_scale="Tealgrn")
        plotly_dark_layout(fig_fi, f"Top Feature Importance — {best_name}", height=340)
        st.plotly_chart(fig_fi, use_container_width=True)
