"""Page 5: Explainable AI (SHAP Global & Individual Prediction Explanations)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import BackendAPIError, api_get, api_post
from frontend.styles import plotly_dark_layout


def render_explainable_ai() -> None:
    st.markdown("## Explainable Artificial Intelligence (SHAP)")
    st.caption(
        "Model transparency for maintenance and AI engineers: global SHAP feature impact "
        "plus individual per-machine sensor attribution."
    )

    try:
        shap_data = api_get("/explainability/global")
        overview = api_get("/dashboard/overview")
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    summary = shap_data["summary"]
    st.info(
        f"Explaining Production Model: **{summary['explained_model']}** "
        f"(computed over {summary['sample_size']} held-out test instances)."
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        imp_df = pd.DataFrame(
            list(summary["global_mean_abs_shap"].items()),
            columns=["Feature", "Mean |SHAP Value|"],
        ).sort_values("Mean |SHAP Value|", ascending=True)
        fig_bar = px.bar(
            imp_df,
            x="Mean |SHAP Value|",
            y="Feature",
            orientation="h",
            color="Mean |SHAP Value|",
            color_continuous_scale=["#1e3a8a", "#0284c7", "#00f0ff"],
        )
        plotly_dark_layout(fig_bar, "Global SHAP Feature Importance (Mean |SHAP|)", height=390)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_g2:
        # Interactive SHAP Beeswarm-style summary plot across top features
        features = shap_data["features"]
        shap_mat = np.asarray(shap_data["shap_values"])
        feat_df = pd.DataFrame(shap_data["feature_values"])
        top_feats = list(summary["global_mean_abs_shap"].keys())[:7]

        fig_bee = go.Figure()
        for f in reversed(top_feats):
            idx = features.index(f)
            vals = shap_mat[:, idx]
            fvals = feat_df[f].values
            norm_f = (fvals - np.min(fvals)) / max(np.ptp(fvals), 1e-6)
            jitter = np.random.default_rng(idx).uniform(-0.22, 0.22, size=len(vals))
            y_pos = np.full(len(vals), top_feats[::-1].index(f)) + jitter
            fig_bee.add_trace(
                go.Scatter(
                    x=vals,
                    y=y_pos,
                    mode="markers",
                    name=f,
                    showlegend=False,
                    marker=dict(
                        size=5,
                        color=norm_f,
                        colorscale="Turbo",
                        opacity=0.82,
                    ),
                    hovertemplate=f"{f}<br>SHAP: %{{x:.4f}}<extra></extra>",
                )
            )
        fig_bee.update_yaxes(
            tickvals=list(range(len(top_feats))),
            ticktext=top_feats[::-1],
        )
        plotly_dark_layout(fig_bee, "SHAP Summary Distribution (Red = High Feature Value, Blue = Low)", height=390)
        st.plotly_chart(fig_bee, use_container_width=True)

    st.markdown("---")
    st.markdown("### Individual Machine Prediction Explanation")
    machines = overview["machines"]
    m_ids = [m["machine_id"] for m in machines]
    selected_id = st.selectbox("Select Machine to Explain Latest Telemetry", m_ids)

    try:
        hist = api_get(f"/machines/{selected_id}/history", params={"limit": 5})
        readings = hist["readings"]
        if not readings:
            st.warning("No readings stored for this machine yet.")
            return
        latest = readings[-1]
        m_type = next((m["machine_type"] for m in machines if m["machine_id"] == selected_id), "M")

        res = api_post(
            "/predict",
            {
                "machine_id": selected_id,
                "machine_type": m_type,
                "air_temp_k": latest["air_temp_k"],
                "process_temp_k": latest["process_temp_k"],
                "rpm": latest["rpm"],
                "torque_nm": latest["torque_nm"],
                "tool_wear_min": latest["tool_wear_min"],
                "vibration_mm_s": latest["vibration_mm_s"],
                "pressure_bar": latest["pressure_bar"],
                "operating_hours": latest["operating_hours"],
                "data_source": latest["data_source"],
                "include_shap": True,
            },
        )
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    pred = res["prediction"]
    shap_expl = pred.get("shap_explanation") or {}
    st.markdown(
        f"""
        <div class="glass-card">
          <div style="color:#00f0ff; font-weight:700;">Engineer Plain-Language Explanation — {selected_id}</div>
          <p style="margin-top:0.4rem;">{shap_expl.get('engineer_explanation', '')}</p>
          <div style="font-size:0.85rem; color:#94a3b8;">
            Failure Probability: <b>{pred['failure_probability']:.2%}</b> |
            Status: <b>{pred['risk_status']}</b> |
            Source: <code>{latest['data_source']}</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    contribs = pd.DataFrame(shap_expl.get("all_contributions", []))
    if not contribs.empty:
        contribs = contribs.sort_values("shap_value", ascending=True)
        colors = ["#ef4444" if v > 0 else "#10b981" for v in contribs["shap_value"]]
        fig_local = go.Figure(
            go.Bar(
                x=contribs["shap_value"],
                y=contribs["label"],
                orientation="h",
                marker_color=colors,
                text=[f"val={v}" for v in contribs["feature_value"]],
                textposition="outside",
            )
        )
        plotly_dark_layout(
            fig_local,
            f"Local SHAP Feature Contributions for {selected_id} (Red = Increases Risk, Green = Reduces Risk)",
            height=410,
        )
        st.plotly_chart(fig_local, use_container_width=True)
