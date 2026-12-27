"""Overview and Data/Model Status page."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


from src.utils.data_status import assess_data_freshness, check_checkpoint_exists


def render_overview(
    features_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    quality_report: dict[str, Any],
    model_versions: list[dict[str, Any]],
) -> None:
    """Render the main terminal overview and data/model status."""
    freshness = assess_data_freshness(features_df, "PROCESSED HISTORICAL (Offline)")
    ckpt_ok, ckpt_msg = check_checkpoint_exists(model_versions)
    if not freshness.available:
        st.error(freshness.warning)
        return

    latest_feat = features_df.iloc[-1]
    latest_date = freshness.latest_date
    latest_close = float(latest_feat["Close"])

    latest_dec = decisions_df.iloc[-1] if not decisions_df.empty else None
    latest_eq = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else 100000.0

    signal = str(latest_dec["action"]) if latest_dec is not None else "HOLD"
    regime = str(latest_feat.get("market_regime", "unknown")).upper()
    conf = (
        max(
            float(latest_dec["prob_buy"]),
            float(latest_dec["prob_hold"]),
            float(latest_dec["prob_sell"]),
        )
        if latest_dec is not None
        else 0.0
    )
    risk_status = str(latest_dec["risk_status"]) if latest_dec is not None else "ACTIVE"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Instrument", "RELIANCE.NS", f"Latest: {latest_date}")
    c2.metric("Latest Close", f"₹{latest_close:,.2f}", f"Regime: {regime}")
    c3.metric("Simulated Equity", f"₹{latest_eq:,.2f}", f"Signal: {signal}")
    c4.metric("Confidence / Risk", f"{conf:.1%}", risk_status)

    if latest_dec is not None:
        st.caption(
            f"**Production Decision Engine (`v1_base`, Frozen)** | "
            f"BUY: `{float(latest_dec['prob_buy']):.1%}` · HOLD: `{float(latest_dec['prob_hold']):.1%}` · "
            f"SELL: `{float(latest_dec['prob_sell']):.1%}` · "
            f"Disagreement: `{float(latest_dec['disagreement']):.4f}` · Entropy: `{float(latest_dec['entropy']):.4f}` · "
            f"Risk Limits: `0.5%`/trade · `1.5%` daily lock · `8.0%` max DD lock · `1.0%` monthly eval target."
        )
        st.info(f"**Latest Decision Reasoning:** {latest_dec['reasoning']}")
        st.caption(
            "Tabs 1–9 cover the **Production Decision Engine**, **Stock Terminal**, and **Trade Simulator** (offline historical simulation). "
            "Tabs 10–11 (`v2 Risk Intelligence`, `v2 Prospective Paper Trading`) are **Experimental Research Views** and never influence production decisions."
        )
    if not ckpt_ok:
        st.warning(f"**Checkpoint Status:** {ckpt_msg}")
    if freshness.is_stale and freshness.warning:
        st.caption(f"**Data Freshness Notice:** {freshness.warning}")

    # Price + EMA chart
    tail_df = features_df.tail(252)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tail_df.index, y=tail_df["Close"], name="Close", line=dict(color="#E6EDF3", width=1.8)))
    for ema_col, color in [("EMA_20", "#00D4AA"), ("EMA_50", "#4EA8DE"), ("EMA_200", "#F7B801")]:
        if ema_col in tail_df.columns:
            fig.add_trace(go.Scatter(x=tail_df.index, y=tail_df[ema_col], name=ema_col, line=dict(color=color, width=1.2)))
    fig.update_layout(
        title="RELIANCE.NS — Daily Close & Trend EMAs (Last 252 Sessions)",
        template="plotly_dark",
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Data & Model Status
    st.subheader("Data & Model Status")
    col_a, col_b = st.columns(2)
    with col_a:
        dr = quality_report.get("date_range", {})
        st.markdown(
            f"""
            - **Dataset Range:** `{dr.get('start')}` to `{dr.get('end')}` ({dr.get('years_covered')} years)
            - **Total Trading Sessions:** `{quality_report.get('total_sessions')}`
            - **Dropped RELIANCE Rows:** `{quality_report.get('dropped_reliance_rows', 0)}` (no forward-fill)
            - **India VIX Fallback Usage:** `{quality_report.get('vix_fallback_pct', 0)}%` (NIFTY 20d RV fallback)
            """
        )
    with col_b:
        if model_versions:
            mv = model_versions[-1]
            val_cal = mv.get("calibration_metrics", {}).get("val_calibrated", {})
            st.markdown(
                f"""
                - **Active Model Version:** `{mv.get('version')}`
                - **Training Window:** `{mv.get('training_start')}` to `{mv.get('training_end')}`
                - **Validation Log Loss (Calibrated):** `{val_cal.get('log_loss', 'N/A')}`
                - **Validation Brier Score:** `{val_cal.get('brier_score', 'N/A')}`
                """
            )
        else:
            st.warning("No saved model version metadata found.")
