"""AI Decision & Uncertainty panel."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.decision_card import render_decision_explanation


def render_predictions(decisions_df: pd.DataFrame, model_cfg: dict) -> None:
    """Render ensemble probabilities, uncertainty gates, and decision explanation."""
    if decisions_df.empty:
        st.info("No decision log available.")
        return

    latest = decisions_df.iloc[-1]
    dt_str = decisions_df.index[-1].strftime("%Y-%m-%d")

    st.subheader(f"AI Decision & Uncertainty Panel ({dt_str})")
    render_decision_explanation(dt_str, latest, None, model_cfg, show_factors=False)

    probs = [float(latest["prob_sell"]), float(latest["prob_hold"]), float(latest["prob_buy"])]
    labels = ["SELL", "HOLD", "BUY"]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=probs,
            marker_color=["#FF5C77", "#8B949E", "#00D4AA"],
            text=[f"{p:.1%}" for p in probs],
            textposition="auto",
        )
    )
    fig.add_hline(
        y=float(latest["adaptive_threshold"]),
        line_dash="dash",
        line_color="#F7B801",
        annotation_text="Adaptive Threshold",
    )
    fig.update_layout(
        title="Calibrated Ensemble Class Probabilities",
        yaxis=dict(range=[0, 1]),
        template="plotly_dark",
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
