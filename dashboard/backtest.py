"""Backtest, Benchmark Comparison, and Ablation Study page."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_backtest(
    bench_eq_df: pd.DataFrame,
    nexus_eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    exp_results: dict[str, Any],
) -> None:
    """Render equity curves, drawdown, monthly heatmap, trades, and ablation tables."""
    st.subheader("Unseen Test Backtest & Benchmark Comparison")

    if not bench_eq_df.empty:
        fig = go.Figure()
        for col in bench_eq_df.columns:
            width = 2.6 if "Full NEXUS" in col else 1.4
            fig.add_trace(go.Scatter(x=bench_eq_df.index, y=bench_eq_df[col], name=col, line=dict(width=width)))
        fig.update_layout(
            title="Equity Curves on Unseen Final Test Split (₹1,00,000 Initial Capital)",
            template="plotly_dark",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#131A26",
            height=400,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    if not nexus_eq_df.empty:
        dd_fig = go.Figure(
            go.Scatter(
                x=nexus_eq_df.index,
                y=-nexus_eq_df["drawdown"],
                fill="tozeroy",
                name="Drawdown %",
                line=dict(color="#FF5C77"),
            )
        )
        dd_fig.update_layout(
            title="Full NEXUS Drawdown (%)",
            template="plotly_dark",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#131A26",
            height=240,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(dd_fig, use_container_width=True)

    # Architecture & Factor-Removal Ablation tables
    arch_rows = [
        {"Strategy": item["strategy"], **item["metrics"]}
        for item in exp_results.get("architecture_ablation", [])
    ]
    if arch_rows:
        st.markdown("#### Architecture Ablation & Benchmarks")
        st.dataframe(
            pd.DataFrame(arch_rows)[
                ["Strategy", "total_net_return_pct", "max_drawdown_pct", "sharpe_ratio", "total_trades", "win_rate_pct", "profit_factor"]
            ],
            use_container_width=True,
        )

    fac_rows = [
        {"Configuration": item["strategy"], **item["metrics"]}
        for item in exp_results.get("factor_removal_ablation", [])
    ]
    if fac_rows:
        st.markdown("#### Factor-Removal Ablation Study")
        st.dataframe(
            pd.DataFrame(fac_rows)[
                ["Configuration", "total_net_return_pct", "max_drawdown_pct", "sharpe_ratio", "total_trades", "win_rate_pct", "profit_factor"]
            ],
            use_container_width=True,
        )

    if not trades_df.empty:
        st.markdown("#### Simulated Trade History (Full NEXUS)")
        st.dataframe(trades_df, use_container_width=True)
