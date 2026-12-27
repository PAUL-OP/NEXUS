"""Minimal Demo-First Overview Page matching the NEXUS deep-navy mockup (real outputs only)."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.decision_card import evaluate_decision_gates, render_decision_explanation
from dashboard.stock_terminal import UNIVERSE, _load_stock_data
from src.utils.data_status import assess_data_freshness

TIMEFRAMES = {"1M": 22, "3M": 63, "6M": 126, "1Y": 252}


def _go_to(page_name: str) -> None:
    """Navigate sidebar to another dedicated page."""
    st.session_state["nav_page"] = page_name
    st.rerun()


def render_minimal_overview(
    features_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    exp_results: dict[str, Any],
    model_cfg: dict[str, Any],
) -> None:
    """Render the clean header + Stock Analysis / AI Decision row + 3 compact bottom cards."""
    freshness = assess_data_freshness(features_df, "NSE (Offline Processed)")

    # --- Header ---
    h_left, h_right = st.columns([3, 2])
    with h_left:
        st.markdown(
            """
            <div style="margin-bottom:0.25rem;">
              <div style="font-size:1.75rem;font-weight:800;letter-spacing:-0.02em;color:#F8FAFC;line-height:1.15;">
                Smarter Trading. Lower Risk.
              </div>
              <div class="nexus-muted" style="margin-top:0.2rem;">
                AI-driven insights with transparent decision making — historical simulation only.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        dot_color = "#10B981" if freshness.available else "#EF4444"
        st.markdown(
            f"""
            <div style="display:flex;justify-content:flex-end;gap:0.5rem;align-items:center;padding-top:0.45rem;flex-wrap:wrap;">
              <span class="nexus-pill">
                <span style="color:{dot_color};">●</span> Data: {freshness.source_label}
              </span>
              <span class="nexus-pill">As of {freshness.latest_date}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # --- Main Row ---
    left_col, right_col = st.columns([1.85, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            t_col1, t_col2 = st.columns([1.2, 1.0])
            t_col1.markdown("#### Stock Analysis")
            symbol = t_col2.selectbox(
                "Stock",
                UNIVERSE,
                index=0,
                key="overview_stock_select",
                label_visibility="collapsed",
            )

            df_stock, badge = _load_stock_data(symbol, features_df)
            s_fresh = assess_data_freshness(df_stock, badge)

            if df_stock.empty:
                st.markdown('<span class="nexus-pill nexus-pill-red">UNAVAILABLE</span>', unsafe_allow_html=True)
                st.warning(
                    f"No local historical dataset cached for `{symbol}`. No fabricated prices are shown."
                )
            else:
                latest_close = float(df_stock["Close"].iloc[-1])
                prev_close = float(df_stock["Close"].iloc[-2]) if len(df_stock) >= 2 else latest_close
                chg = latest_close - prev_close
                chg_pct = (chg / prev_close * 100.0) if prev_close > 0 else 0.0
                arrow = "▲" if chg >= 0 else "▼"
                chg_color = "#10B981" if chg >= 0 else "#EF4444"
                pill_cls = "nexus-pill-green" if "PROCESSED" in badge else "nexus-pill-amber"

                p_col, tf_col = st.columns([1.3, 1.0])
                p_col.markdown(
                    f"""
                    <div style="font-size:1.75rem;font-weight:800;color:#F8FAFC;line-height:1.1;">
                      ₹ {latest_close:,.2f}
                    </div>
                    <div style="color:{chg_color};font-weight:600;font-size:0.9rem;margin:0.15rem 0 0.45rem 0;">
                      {arrow} {chg:+,.2f} ({chg_pct:+.2f}%) &nbsp;
                      <span class="nexus-pill {pill_cls}">● {badge.split(' (')[0]}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                tf_label = tf_col.radio(
                    "Timeframe",
                    list(TIMEFRAMES.keys()),
                    index=1,
                    horizontal=True,
                    key="overview_tf",
                    label_visibility="collapsed",
                )
                tail = df_stock.tail(TIMEFRAMES[tf_label])

                # Combined Candlestick + Volume subplot
                fig = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.04,
                    row_heights=[0.74, 0.26],
                )
                fig.add_trace(
                    go.Candlestick(
                        x=tail.index,
                        open=tail["Open"],
                        high=tail["High"],
                        low=tail["Low"],
                        close=tail["Close"],
                        increasing_line_color="#10B981",
                        increasing_fillcolor="#10B981",
                        decreasing_line_color="#EF4444",
                        decreasing_fillcolor="#EF4444",
                        name=symbol,
                    ),
                    row=1,
                    col=1,
                )
                if "Volume" in tail.columns:
                    vol_colors = [
                        "rgba(16,185,129,0.55)" if c >= o else "rgba(239,68,68,0.55)"
                        for o, c in zip(tail["Open"], tail["Close"])
                    ]
                    fig.add_trace(
                        go.Bar(x=tail.index, y=tail["Volume"], marker_color=vol_colors, name="Volume"),
                        row=2,
                        col=1,
                    )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(7,13,27,0.45)",
                    showlegend=False,
                    xaxis_rangeslider_visible=False,
                    height=290,
                    margin=dict(l=8, r=8, t=8, b=8),
                )
                fig.update_xaxes(showgrid=False)
                fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", side="right")
                st.plotly_chart(fig, width="stretch")
                st.caption(f"Historical session close through `{s_fresh.latest_date}` ({len(tail)} sessions shown).")

    with right_col:
        with st.container(border=True):
            st.markdown("#### AI Decision")
            if symbol == "RELIANCE.NS" and not decisions_df.empty:
                latest_dec = decisions_df.iloc[-1]
                dec_dt = decisions_df.index[-1].strftime("%Y-%m-%d")
                gates = evaluate_decision_gates(latest_dec, model_cfg)
                action = gates["action"]

                if action == "BUY":
                    bg, fg, icon = "rgba(16,185,129,0.20)", "#34D399", "▲"
                elif action == "SELL":
                    bg, fg, icon = "rgba(239,68,68,0.20)", "#F87171", "▼"
                else:
                    bg, fg, icon = "rgba(245,158,11,0.18)", "#FBBF24", "◆"

                st.markdown(
                    f'<div class="nexus-decision-banner" style="background:{bg};color:{fg};border:1px solid {fg}55;">'
                    f"{icon} {action}</div>",
                    unsafe_allow_html=True,
                )

                pc1, pc2, pc3 = st.columns(3)
                pc1.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Buy</div>"
                    f"<div style='color:#10B981;font-weight:700;font-size:1.1rem;'>{gates['prob_buy']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )
                pc2.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Sell</div>"
                    f"<div style='color:#EF4444;font-weight:700;font-size:1.1rem;'>{gates['prob_sell']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )
                pc3.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Hold</div>"
                    f"<div style='color:#F59E0B;font-weight:700;font-size:1.1rem;'>{gates['prob_hold']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )

                rg_pill = "nexus-pill-green" if gates["risk_ok"] else "nexus-pill-red"
                rg_label = "Passed" if gates["risk_ok"] else gates["risk_status"]
                st.markdown(
                    f"""
                    <div style="margin-top:0.75rem;">
                      <div class="nexus-kv"><span class="nexus-muted">Confidence (Top Class)</span><strong>{gates['max_prob']:.1%}</strong></div>
                      <div class="nexus-kv"><span class="nexus-muted">Uncertainty (Entropy)</span><strong>{gates['entropy']:.3f}</strong></div>
                      <div class="nexus-kv"><span class="nexus-muted">Risk Gate</span><span class="nexus-pill {rg_pill}">{rg_label}</span></div>
                      <div class="nexus-kv"><span class="nexus-muted">Decision Date</span><span>{dec_dt}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                feat_row = features_df.loc[decisions_df.index[-1]] if decisions_df.index[-1] in features_df.index else None
                with st.expander("Why this decision?"):
                    render_decision_explanation(dec_dt, latest_dec, feat_row, model_cfg, show_factors=True)
            else:
                st.markdown(
                    '<div class="nexus-decision-banner" style="background:rgba(148,163,184,0.12);color:#CBD5E1;border:1px solid rgba(148,163,184,0.28);">'
                    "UNAVAILABLE</div>",
                    unsafe_allow_html=True,
                )
                st.info(
                    f"Production `v1_base` decisions are precomputed for `RELIANCE.NS` only. "
                    f"No fabricated signal is shown for `{symbol}`."
                )

    st.write("")

    # --- Bottom Row: 3 Compact Action Cards ---
    b1, b2, b3 = st.columns(3, gap="medium")

    with b1:
        with st.container(border=True):
            st.markdown("##### Trade Simulator")
            st.caption("Plan hypothetical trades with real NSE delivery costs and 0.50% max risk.")
            if st.button("Open Simulator →", key="btn_open_sim", type="primary", width="stretch"):
                _go_to("Trade Simulator")

    with b2:
        with st.container(border=True):
            st.markdown("##### Backtest Summary")
            test_split = exp_results.get("splits", {}).get("unseen_test", {})
            period_label = (
                f"{test_split.get('start', 'N/A')} to {test_split.get('end', 'N/A')}"
                if test_split
                else "RELIANCE.NS"
            )
            nexus_m = {}
            for item in exp_results.get("architecture_ablation", []):
                if "Full NEXUS" in item.get("strategy", ""):
                    nexus_m = item.get("metrics", {})
                    break
            net_ret = nexus_m.get("total_net_return_pct", None)
            win_rate = nexus_m.get("win_rate_pct", None)
            ret_color = "#10B981" if (net_ret is not None and net_ret >= 0) else "#EF4444"
            ret_str = f"{net_ret:+.2f}%" if net_ret is not None else "N/A"
            wr_str = f"{win_rate:.1f}%" if win_rate is not None else "N/A"

            st.markdown(
                f"""
                <div class="nexus-muted" style="margin-bottom:0.35rem;">{period_label} · RELIANCE.NS</div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.5rem;">
                  <div><div style="font-size:1.2rem;font-weight:800;color:{ret_color};">{ret_str}</div><div class="nexus-muted">Net Return</div></div>
                  <div><div style="font-size:1.2rem;font-weight:800;color:#C4B5FD;">{wr_str}</div><div class="nexus-muted">Win Rate</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("View Details →", key="btn_open_bt", width="stretch"):
                _go_to("Backtesting")

    with b3:
        with st.container(border=True):
            st.markdown("##### Historical Replay")
            st.caption(f"Inspect {len(decisions_df)} recorded past signals with zero look-ahead.")
            if st.button("Open Replay →", key="btn_open_replay", width="stretch"):
                _go_to("Historical Replay")
