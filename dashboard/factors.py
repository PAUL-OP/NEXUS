"""Five-Factor Analysis page."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features.feature_pipeline import explain_factors


def render_factors(features_df: pd.DataFrame) -> None:
    """Render the five normalized factor cards and contribution chart."""
    latest = features_df[features_df["warmup_complete"]].iloc[-1]
    explanations = explain_factors(latest)

    st.subheader(f"Five-Factor Market Analysis ({features_df.index[-1].strftime('%Y-%m-%d')})")
    cols = st.columns(5)
    names = list(explanations.keys())
    scores = [explanations[n]["score"] for n in names]

    for col, name in zip(cols, names):
        info = explanations[name]
        with col:
            st.metric(name, f"{info['score']:+.3f}")
            st.caption(info["interpretation"])
            for k, v in info["indicators"].items():
                st.text(f"{k}: {v}")

    colors = ["#00D4AA" if s >= 0 else "#FF5C77" for s in scores]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{s:+.3f}" for s in scores],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Normalized Five-Factor Scores [-1, +1]",
        xaxis=dict(range=[-1.05, 1.05], zeroline=True, zerolinecolor="#8B949E"),
        template="plotly_dark",
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
