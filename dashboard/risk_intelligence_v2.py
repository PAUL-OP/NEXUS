"""Experimental NEXUS v2 Adaptive Risk Intelligence Dashboard View."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_risk_intelligence_v2() -> None:
    """Display experimental volatility-regime, quantile interval, and dynamic risk controller outputs."""
    st.warning("Experimental Research View (NEXUS v2) — Predictions are strictly for risk sizing research and do not modify production trading.")

    rep_path = Path("data/reports/v2_research/phase24_results.json")
    if not rep_path.exists():
        st.info("No Phase 24 experimental results found yet.")
        return

    data = json.loads(rep_path.read_text(encoding="utf-8"))
    snap = data.get("latest_reliance_snapshot", {})

    if snap:
        st.subheader(f"Latest Pre-2026 Snapshot — RELIANCE.NS ({snap.get('date', 'N/A')})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Regime (5d)", str(snap.get("predicted_regime", "N/A")).upper(), f"Prob: {snap.get('regime_max_prob', 0):.1%}")
        c2.metric("5d 80% Return Interval", f"[{snap.get('q10_pct', 0):+.2f}%, {snap.get('q90_pct', 0):+.2f}%]", f"Width: {snap.get('width_pct', 0):.2f}%")
        c3.metric("Suggested Exposure Mult", f"{snap.get('exposure_multiplier', 0):.2f}x", f"Warning: {snap.get('warning', 'N/A')}")
        c4.metric("Suggested Qty / Eligible", f"{snap.get('suggested_qty', 0)} sh", f"Eligible: {snap.get('eligible', False)}")
        st.info(f"**Risk Controller Explanation:** {snap.get('reason', '')}")

        probs = snap.get("regime_probs", {})
        if probs:
            fig = go.Figure(go.Bar(x=list(probs.keys()), y=list(probs.values()), marker_color="#4EA8DE"))
            fig.update_layout(
                title="Predicted 5-Session Volatility-Regime Probabilities (Experimental)",
                yaxis=dict(range=[0, 1]),
                template="plotly_dark",
                paper_bgcolor="#0B0F17",
                plot_bgcolor="#131A26",
                height=280,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Controlled A/B/C/D Risk Adjustment Comparison (5-Stock Basket, 2024–2025)")
    agg = data.get("experiment_aggregate", [])
    if agg:
        st.dataframe(pd.DataFrame(agg), use_container_width=True)

    st.subheader("Multi-Horizon Quantile Interval Diagnostics (Pre-2026 Pooled)")
    q_diag = data.get("quantile_diagnostics", [])
    if q_diag:
        st.dataframe(pd.DataFrame(q_diag), use_container_width=True)
