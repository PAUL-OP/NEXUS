"""Minimal Demo-First Overview Page scaled for 1440x900 desktop density (real outputs only)."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.decision_card import evaluate_decision_gates, render_decision_explanation
from dashboard.stock_terminal import UNIVERSE, _load_stock_data, _load_stock_decisions
from src.utils.data_status import assess_data_freshness

TIMEFRAMES = {"1M": 22, "3M": 63, "6M": 126, "1Y": 252}


def _go_to(page_name: str) -> None:
    """on_click callback to navigate sidebar before radio widget instantiation."""
    st.session_state["nav_page"] = page_name


def render_minimal_overview(
    features_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    exp_results: dict[str, Any],
    model_cfg: dict[str, Any],
) -> None:
    """Render full-width 1440x900 header + Stock Analysis / AI Decision row + 3 bottom cards."""
    freshness = assess_data_freshness(features_df, "NSE (Offline Processed)")

    # --- Header ---
    h_left, h_right = st.columns([3.0, 2.0])
    with h_left:
        st.markdown(
            """
            <div style="margin-bottom:0.15rem;">
              <div style="font-size:2.05rem;font-weight:800;letter-spacing:-0.02em;color:#F8FAFC;line-height:1.12;">
                Smarter Trading. Lower Risk.
              </div>
              <div class="nexus-muted" style="font-size:0.95rem;margin-top:0.18rem;">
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
            <div style="display:flex;justify-content:flex-end;gap:0.6rem;align-items:center;padding-top:0.55rem;flex-wrap:wrap;">
              <span class="nexus-pill">
                <span style="color:{dot_color};">●</span> Data: {freshness.source_label}
              </span>
              <span class="nexus-pill">As of {freshness.latest_date}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Main Two-Column Row ---
    left_col, right_col = st.columns([1.95, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            t_col1, t_col2 = st.columns([1.25, 1.0])
            t_col1.markdown("<h3 style='margin:0;font-size:1.25rem;color:#F8FAFC;'>Stock Analysis</h3>", unsafe_allow_html=True)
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

                p_col, tf_col = st.columns([1.35, 1.0])
                p_col.markdown(
                    f"""
                    <div style="font-size:2.15rem;font-weight:800;color:#F8FAFC;line-height:1.08;">
                      ₹ {latest_close:,.2f}
                    </div>
                    <div style="color:{chg_color};font-weight:700;font-size:1.02rem;margin:0.18rem 0 0.25rem 0;">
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

                # Combined Candlestick + Volume subplot scaled for 1440x900
                fig = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.035,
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
                        "rgba(16,185,129,0.58)" if c >= o else "rgba(239,68,68,0.58)"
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
                    plot_bgcolor="rgba(7,13,27,0.48)",
                    showlegend=False,
                    xaxis_rangeslider_visible=False,
                    height=330,
                    margin=dict(l=8, r=8, t=8, b=8),
                )
                fig.update_xaxes(showgrid=False, tickfont=dict(size=12))
                fig.update_yaxes(gridcolor="rgba(148,163,184,0.09)", side="right", tickfont=dict(size=12))
                st.plotly_chart(fig, width="stretch")
                st.caption(f"Historical session close through `{s_fresh.latest_date}` ({len(tail)} sessions shown).")

    with right_col:
        with st.container(border=True):
            st.markdown("<h3 style='margin:0;font-size:1.25rem;color:#F8FAFC;'>AI Decision</h3>", unsafe_allow_html=True)
            stock_dec_df, dec_badge = _load_stock_decisions(symbol, decisions_df)
            if not stock_dec_df.empty:
                latest_dec = stock_dec_df.iloc[-1]
                dec_dt = stock_dec_df.index[-1].strftime("%Y-%m-%d")
                gates = evaluate_decision_gates(latest_dec, model_cfg)
                action = gates["action"]

                if action == "BUY":
                    bg, fg, icon = "rgba(16,185,129,0.22)", "#34D399", "▲"
                elif action == "SELL":
                    bg, fg, icon = "rgba(239,68,68,0.22)", "#F87171", "▼"
                else:
                    bg, fg, icon = "rgba(245,158,11,0.20)", "#FBBF24", "◆"

                st.markdown(
                    f'<div class="nexus-decision-banner" style="background:{bg};color:{fg};border:1.5px solid {fg}66;">'
                    f"{icon} {action}</div>",
                    unsafe_allow_html=True,
                )

                pc1, pc2, pc3 = st.columns(3)
                pc1.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Buy</div>"
                    f"<div style='color:#10B981;font-weight:800;font-size:1.45rem;'>{gates['prob_buy']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )
                pc2.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Sell</div>"
                    f"<div style='color:#EF4444;font-weight:800;font-size:1.45rem;'>{gates['prob_sell']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )
                pc3.markdown(
                    f"<div style='text-align:center;'><div class='nexus-muted'>Hold</div>"
                    f"<div style='color:#F59E0B;font-weight:800;font-size:1.45rem;'>{gates['prob_hold']:.1%}</div></div>",
                    unsafe_allow_html=True,
                )

                rg_pill = "nexus-pill-green" if gates["risk_ok"] else "nexus-pill-red"
                rg_label = "Passed" if gates["risk_ok"] else gates["risk_status"]
                mode_pill = "nexus-pill-purple" if "RESEARCH" in dec_badge else "nexus-pill-green"
                mode_short = "Research (Non-Prod)" if "RESEARCH" in dec_badge else "Production"
                st.markdown(
                    f"""
                    <div style="margin-top:0.85rem;margin-bottom:0.45rem;">
                      <div class="nexus-kv"><span class="nexus-muted">Confidence (Top Class)</span><strong style="font-size:1.08rem;">{gates['max_prob']:.1%}</strong></div>
                      <div class="nexus-kv"><span class="nexus-muted">Uncertainty (Entropy)</span><strong style="font-size:1.08rem;">{gates['entropy']:.3f}</strong></div>
                      <div class="nexus-kv"><span class="nexus-muted">Risk Gate</span><span class="nexus-pill {rg_pill}">{rg_label}</span></div>
                      <div class="nexus-kv"><span class="nexus-muted">Engine · Date</span><span><span class="nexus-pill {mode_pill}">{mode_short}</span> &nbsp;{dec_dt}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                feat_src = df_stock if not df_stock.empty else features_df
                dec_idx = stock_dec_df.index[-1]
                feat_row = feat_src.loc[dec_idx] if dec_idx in feat_src.index else None
                with st.expander("Why this decision?"):
                    render_decision_explanation(dec_dt, latest_dec, feat_row, model_cfg, show_factors=True)
            else:
                st.markdown(
                    '<div class="nexus-decision-banner" style="background:rgba(148,163,184,0.14);color:#CBD5E1;border:1.5px solid rgba(148,163,184,0.32);">'
                    "UNAVAILABLE</div>",
                    unsafe_allow_html=True,
                )
                st.info(
                    f"No decision log available for `{symbol}`. No fabricated signal is shown."
                )

    # --- Bottom Three-Column Row (equal heights, zero overlap) ---
    b1, b2, b3 = st.columns(3, gap="medium")

    with b1:
        with st.container(border=True):
            st.markdown(
                "<div style='min-height:128px;margin-bottom:0.5rem;display:flex;flex-direction:column;justify-content:flex-start;'>"
                "<div style='font-size:1.12rem;font-weight:700;color:#F8FAFC;margin-bottom:0.45rem;'>Trade Simulator</div>"
                "<div class='nexus-muted' style='font-size:0.9rem;line-height:1.45;'>Plan hypothetical trades with real NSE delivery costs, stop-loss scenarios, and 0.50% max risk.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.button(
                "Open Simulator →",
                key="btn_open_sim",
                type="primary",
                width="stretch",
                on_click=_go_to,
                args=("Trade Simulator",),
            )

    with b2:
        with st.container(border=True):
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
                <div style="min-height:128px;margin-bottom:0.5rem;display:flex;flex-direction:column;justify-content:flex-start;">
                  <div style="font-size:1.12rem;font-weight:700;color:#F8FAFC;margin-bottom:0.2rem;">Backtest Summary</div>
                  <div class="nexus-muted" style="font-size:0.82rem;margin-bottom:0.65rem;">{period_label} · RELIANCE.NS</div>
                  <div style="display:flex;justify-content:space-between;padding-right:0.5rem;padding-bottom:0.35rem;">
                    <div><div style="font-size:1.45rem;font-weight:800;color:{ret_color};line-height:1.15;">{ret_str}</div><div class="nexus-muted" style="font-size:0.8rem;margin-top:0.15rem;">Net Return</div></div>
                    <div><div style="font-size:1.45rem;font-weight:800;color:#C4B5FD;line-height:1.15;">{wr_str}</div><div class="nexus-muted" style="font-size:0.8rem;margin-top:0.15rem;">Win Rate</div></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "View Details →",
                key="btn_open_bt",
                width="stretch",
                on_click=_go_to,
                args=("Backtesting",),
            )

    with b3:
        with st.container(border=True):
            st.markdown(
                f"<div style='min-height:128px;margin-bottom:0.5rem;display:flex;flex-direction:column;justify-content:flex-start;'>"
                f"<div style='font-size:1.12rem;font-weight:700;color:#F8FAFC;margin-bottom:0.45rem;'>Historical Replay</div>"
                f"<div class='nexus-muted' style='font-size:0.9rem;line-height:1.45;'>Inspect {len(decisions_df)} recorded past signals with day-T factors and isolated post-decision outcomes.</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.button(
                "Open Replay →",
                key="btn_open_replay",
                width="stretch",
                on_click=_go_to,
                args=("Historical Replay",),
            )
