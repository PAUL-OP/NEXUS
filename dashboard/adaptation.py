"""Dual Adaptive Intelligence (Regime + Performance) panel."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_adaptation(decisions_df: pd.DataFrame, trades_df: pd.DataFrame, model_versions: list) -> None:
    """Render regime adaptation, recent trade performance, and adaptive threshold history."""
    if decisions_df.empty:
        st.info("No adaptation history available.")
        return

    latest = decisions_df.iloc[-1]
    recent_trades = trades_df.tail(30) if not trades_df.empty else pd.DataFrame()
    win_rate = (recent_trades["net_pnl"] > 0).mean() * 100.0 if not recent_trades.empty else 0.0
    expectancy = recent_trades["net_return_pct"].mean() if not recent_trades.empty else 0.0

    st.subheader("Dual Adaptive Intelligence")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Regime", str(latest["regime"]).upper())
    c2.metric("Adaptive Threshold", f"{float(latest['adaptive_threshold']):.3f}")
    c3.metric("30-Trade Win Rate", f"{win_rate:.1f}%", f"Trades: {len(recent_trades)}")
    c4.metric("30-Trade Expectancy", f"{expectancy:+.3f}%")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=decisions_df.index,
            y=decisions_df["adaptive_threshold"],
            name="Adaptive Confidence Threshold",
            line=dict(color="#F7B801", width=2.0),
        )
    )
    fig.update_layout(
        title="Adaptive Confidence Threshold History (Regime + Performance)",
        template="plotly_dark",
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    if model_versions:
        st.caption(f"Tracked Model Checkpoints: {', '.join(m['version'] for m in model_versions)}")
