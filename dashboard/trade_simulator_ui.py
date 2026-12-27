"""Interactive Hypothetical Trade Simulator Tab (Simulation Only)."""

import streamlit as st

from src.utils.trade_simulator import simulate_hypothetical_trade


def render_trade_simulator() -> None:
    """Render an interactive calculator enforcing production risk caps and NSE delivery costs."""
    st.subheader("Interactive Hypothetical Trade Simulator (No Orders Placed)")
    st.caption(
        "**Simulation Only — Not a Prediction or Guaranteed Return.** "
        "Reuses production sizing, ATR stop-loss, and NSE equity delivery cost calculations (unslipped inputs; slippage counted once). "
        "Hard limit: risk per trade cannot exceed `0.50%`."
    )

    c1, c2, c3 = st.columns(3)
    capital = c1.number_input("Hypothetical Capital (₹)", min_value=1000.0, value=100000.0, step=5000.0)
    entry = c2.number_input("Entry Price (₹)", min_value=1.0, value=1300.0, step=10.0)
    atr = c3.number_input("ATR(14) (₹)", min_value=0.1, value=25.0, step=1.0)

    c4, c5, c6 = st.columns(3)
    stop_mult = c4.slider("Stop Multiplier (× ATR)", min_value=1.0, max_value=4.0, value=2.0, step=0.5)
    risk_pct = c5.slider("Risk Budget (% of Capital)", min_value=0.10, max_value=0.50, value=0.50, step=0.05) / 100.0
    target = c6.number_input("Scenario Exit Price (₹)", min_value=1.0, value=1350.0, step=10.0)

    plan = simulate_hypothetical_trade(
        capital_inr=capital,
        entry_price=entry,
        atr=atr,
        stop_multiplier=stop_mult,
        risk_pct=risk_pct,
        target_price=target,
    )

    if not plan.valid:
        st.error(plan.error)
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Position Quantity", f"{plan.quantity} shares")
    m2.metric("Stop-Loss Price", f"₹{plan.stop_loss:,.2f}")
    m3.metric("Max Planned Risk", f"₹{plan.max_planned_risk_inr:,.2f}")
    m4.metric("Capital Required", f"₹{plan.capital_required_inr:,.2f}")

    m5, m6, m7 = st.columns(3)
    m5.metric("Est. Round-Trip Costs (incl. Slippage)", f"₹{plan.total_round_trip_cost_inr:,.2f}")
    m6.metric("Hypothetical Gross PnL", f"₹{plan.estimated_gross_pnl_inr:+,.2f}")
    m7.metric("Hypothetical Net PnL", f"₹{plan.estimated_net_pnl_inr:+,.2f}")
    st.caption(
        f"Entry Cost: `₹{plan.entry_cost_inr:,.2f}` · Exit Cost: `₹{plan.exit_cost_at_target_inr:,.2f}` · "
        f"Stop-Loss Floor: `₹{plan.stop_loss:,.2f}` (max planned risk excludes overnight gap risk)."
    )
