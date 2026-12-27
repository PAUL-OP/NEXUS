"""AI Decision & Uncertainty panel."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_predictions(decisions_df: pd.DataFrame, model_cfg: dict) -> None:
    """Render ensemble probabilities, uncertainty gates, and decision explanation."""
    if decisions_df.empty:
        st.info("No decision log available.")
        return

    latest = decisions_df.iloc[-1]
    dt_str = decisions_df.index[-1].strftime("%Y-%m-%d")

    st.subheader(f"AI Decision & Uncertainty Panel ({dt_str})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Decision", str(latest["action"]))
    c2.metric("Adaptive Threshold", f"{float(latest['adaptive_threshold']):.3f}")
    c3.metric(
        "Ensemble Disagreement",
        f"{float(latest['disagreement']):.4f}",
        f"Limit: {model_cfg['uncertainty']['max_disagreement']}",
    )
    c4.metric(
        "Normalized Entropy",
        f"{float(latest['entropy']):.4f}",
        f"Limit: {model_cfg['uncertainty']['max_normalized_entropy']}",
    )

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
    st.info(f"**Decision Reasoning:** {latest['reasoning']}")
