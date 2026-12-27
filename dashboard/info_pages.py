"""Dedicated read-only Settings and About pages."""

from typing import Any

import pandas as pd
import streamlit as st

from src.utils.data_status import assess_data_freshness, check_checkpoint_exists


def render_settings_page(
    configs: dict[str, Any],
    features_df: pd.DataFrame,
    model_versions: list[dict[str, Any]],
) -> None:
    """Display frozen production parameters, data freshness, and checkpoint integrity (read-only)."""
    st.subheader("Settings & System Integrity (Read-Only)")
    st.caption(
        "Production configurations and checkpoints are frozen during demonstrations. "
        "No live broker credentials or execution keys are configured."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("##### Data Freshness")
            fresh = assess_data_freshness(features_df, "PROCESSED HISTORICAL (Offline)")
            st.markdown(
                f"""
                - **Status:** `{fresh.source_label}`
                - **Latest Session:** `{fresh.latest_date}`
                - **Total Sessions:** `{fresh.row_count}`
                - **Missing OHLCV Cells:** `{fresh.missing_cells}`
                - **Age:** `{fresh.days_since_latest}` calendar days
                """
            )
            if fresh.warning:
                st.caption(fresh.warning)
    with c2:
        with st.container(border=True):
            st.markdown("##### Model Checkpoint Verification")
            ok, msg = check_checkpoint_exists(model_versions)
            if ok:
                st.success(msg)
            else:
                st.warning(msg)
            if model_versions:
                mv = model_versions[-1]
                st.markdown(
                    f"""
                    - **Version:** `{mv.get('version')}`
                    - **Calibration:** `{mv.get('calibration_method')}`
                    - **Training Window:** `{mv.get('training_start')}` → `{mv.get('training_end')}`
                    """
                )

    with st.expander("Frozen Risk Configuration (`config/risk_config.yaml`)"):
        st.json(configs.get("risk", {}))
    with st.expander("Frozen Model Configuration (`config/model_config.yaml`)"):
        st.json(configs.get("model", {}))


def render_about_page() -> None:
    """Display concise project overview, five factors, architecture notes, and research disclosures."""
    st.subheader("About NEXUS Trade")
    st.markdown(
        "**Smarter Trading. Lower Risk.** — An adaptive five-factor machine learning trading decision system "
        "for Indian NSE daily equities (`RELIANCE.NS` primary, plus a pre-registered 5-stock research basket)."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("##### Five Market Factors (Day-T Close, Causal)")
            st.markdown(
                """
                1. **Trend Strength** — EMA 20 / 50 / 200 alignment
                2. **Momentum** — RSI(14), ROC(5), ROC(10)
                3. **Volatility** — ATR% & 20-session realized volatility
                4. **Volume-Pressure Imbalance** — Custom CLV × relative volume
                5. **Market Regime** — NIFTY 50 & India VIX (RV fallback)
                """
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### Hard Risk Guardrails")
            st.markdown(
                """
                - **Max Risk / Trade:** `0.50%` of equity
                - **Stop-Loss:** `2.0× ATR(14)` trailing stop
                - **Daily Loss Lock:** `1.50%`
                - **Max Drawdown Lock:** `8.00%`
                - **Execution:** Next-session open, NSE delivery costs + slippage
                """
            )

    with st.container(border=True):
        st.markdown("##### Research Honesty & Disclaimer")
        st.markdown(
            """
            - **Simulation Only:** No live broker integration, no real-money orders.
            - **Data Disclosure:** `2024–2025` is previously examined validation data and `2026` was previously used for diagnostics/tuning — neither is untouched out-of-sample evidence.
            - **No Profitability Claim:** Across the 2024–2025 5-stock basket, net returns were negative on all 5 stocks after NSE delivery costs.
            - **Experimental Isolation:** `v2 Risk Intelligence` and `v2 Prospective Paper Trading` (under `Risk Analytics`) never influence production decisions.
            """
        )
