"""Backtest, Model Performance, Benchmark Comparison, and Ablation Study page."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_backtest(
    bench_eq_df: pd.DataFrame,
    nexus_eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    exp_results: dict[str, Any],
    decisions_df: pd.DataFrame | None = None,
    model_versions: list[dict[str, Any]] | None = None,
) -> None:
    """Render prediction metrics separately from trading profitability, plus benchmarks & ablations."""
    st.subheader("Model Performance, Backtest & Benchmark Comparison")

    splits = exp_results.get("splits", {})
    test_split = splits.get("unseen_test", {})
    if test_split:
        st.caption(
            f"**Evaluation Period:** `{test_split.get('start')}` to `{test_split.get('end')}` "
            f"(`{test_split.get('sessions')}` sessions, `RELIANCE.NS`). "
            "**Disclosure:** Previously examined during Phases 12–20 diagnostics — not an untouched out-of-sample test."
        )

    # 1. Prediction Metrics (explicitly separated from trading profitability)
    st.markdown("#### Prediction Metrics (Statistical Quality — Separate from Trading P&L)")
    p1, p2, p3, p4 = st.columns(4)
    mv = model_versions[-1] if model_versions else {}
    val_cal = mv.get("calibration_metrics", {}).get("val_calibrated", {})
    val_meta = mv.get("validation_metrics", {})

    p1.metric("Calibration Method", str(mv.get("calibration_method", "isotonic")).upper())
    p2.metric("Val Log Loss (Calibrated)", f"{val_cal.get('log_loss', 'N/A')}")
    p3.metric("Val Brier Score (Calibrated)", f"{val_cal.get('brier_score', 'N/A')}")
    bal_acc = val_meta.get("balanced_accuracy", "N/A")
    p4.metric("Val Balanced Accuracy", f"{bal_acc}" if bal_acc != "N/A" else "See Phase 14/22 Docs")

    if decisions_df is not None and not decisions_df.empty:
        counts = decisions_df["action"].value_counts().to_dict()
        d_mean = float(decisions_df["disagreement"].mean())
        d_max = float(decisions_df["disagreement"].max())
        st.caption(
            f"**Decision Distribution (`N={len(decisions_df)}` recorded sessions):** "
            f"BUY: `{counts.get('BUY', 0)}` · HOLD: `{counts.get('HOLD', 0)}` · SELL: `{counts.get('SELL', 0)}` | "
            f"**Ensemble Disagreement:** mean `{d_mean:.4f}`, max `{d_max:.4f}`."
        )

    # 2. Trading Profitability & Benchmarks
    st.markdown("#### Trading Profitability & Risk Metrics (Net of NSE Delivery Costs)")
    if not bench_eq_df.empty:
        fig = go.Figure()
        for col in bench_eq_df.columns:
            width = 2.6 if "Full NEXUS" in col else 1.4
            fig.add_trace(go.Scatter(x=bench_eq_df.index, y=bench_eq_df[col], name=col, line=dict(width=width)))
        fig.update_layout(
            title="Equity Curves on Evaluation Split (₹1,00,000 Initial Capital)",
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

    st.caption(
        "Multi-stock 2024–2025 validation (`RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`) "
        "showed negative net returns across all 5 stocks after NSE delivery costs; see `docs/final_backtest_report.md`."
    )

    if not trades_df.empty:
        st.markdown(f"#### Simulated Trade History (Full NEXUS, `N={len(trades_df)}` trades)")
        st.dataframe(trades_df, use_container_width=True)
