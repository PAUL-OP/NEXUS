"""Risk Management & NSE Cost Schedule panel."""

import pandas as pd
import streamlit as st


def render_risk(equity_df: pd.DataFrame, risk_cfg: dict, metrics: dict) -> None:
    """Render cash, exposure, drawdown limits, and risk compliance status."""
    st.subheader("Dynamic Risk Management & Limits")
    if equity_df.empty:
        st.info("No equity history available.")
        return

    latest = equity_df.iloc[-1]
    cash = float(latest["cash"])
    eq = float(latest["equity"])
    qty = int(latest["position_qty"])
    pos_val = qty * float(latest["close"])
    exposure_pct = (pos_val / eq * 100.0) if eq > 0 else 0.0
    risk_budget = eq * float(risk_cfg["position_sizing"]["risk_per_trade_pct"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Available Cash", f"₹{cash:,.2f}")
    c2.metric("Open Position", f"{qty} shares", f"Exposure: {exposure_pct:.1f}%")
    c3.metric("Risk Budget / Trade", f"₹{risk_budget:,.2f}", "0.5% of Equity")
    c4.metric(
        "Max Drawdown Observed",
        f"{metrics.get('max_drawdown_pct', 0):.2f}%",
        f"Limit: {risk_cfg['limits']['max_drawdown_limit_pct']*100:.1f}%",
    )

    st.markdown(
        f"""
        - **Daily Loss Limit:** `{risk_cfg['limits']['daily_loss_limit_pct']*100:.1f}%` (Breaches: `{metrics.get('daily_loss_breaches', 0)}`)
        - **Overall Drawdown Lock:** `{risk_cfg['limits']['max_drawdown_limit_pct']*100:.1f}%` (Breaches: `{metrics.get('drawdown_breaches', 0)}`)
        - **Stop-Loss Policy:** `{risk_cfg['position_sizing']['atr_stop_multiplier']} × ATR(14)` initial & monotonic trailing stop
        - **Max Holding Period:** `{risk_cfg['position_sizing']['max_holding_sessions']}` sessions
        """
    )
