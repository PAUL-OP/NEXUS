"""Dedicated Stock Analysis Terminal supporting all 5 NSE stocks (offline-safe, zero fabrication)."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features.feature_pipeline import explain_factors
from src.utils.data_status import assess_data_freshness

UNIVERSE = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS", "ICICIBANK.NS"]
RESEARCH_DIR = Path("data/reports/multi_stock_research")


def _load_stock_data(symbol: str, reliance_features_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Load processed or research/cached historical OHLCV + features; never fabricate data."""
    if symbol == "RELIANCE.NS":
        return reliance_features_df, "PROCESSED HISTORICAL (Offline)"
    slug = symbol.replace(".NS", "").lower()
    res_path = RESEARCH_DIR / f"{slug}_features.csv"
    if res_path.exists():
        df = pd.read_csv(res_path, index_col="Date", parse_dates=True)
        return df, "RESEARCH HISTORICAL (Non-Prod Walk-Forward)"
    cache_path = Path(f"data/cache/phase21/{slug}_raw.csv")
    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        return df, "CACHED HISTORICAL (Local Research Cache)"
    return pd.DataFrame(), "UNAVAILABLE (No local dataset)"


def _load_stock_decisions(symbol: str, reliance_decisions_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Load frozen v1_base decisions for RELIANCE.NS or isolated research logs for the 4 basket stocks."""
    if symbol == "RELIANCE.NS":
        return reliance_decisions_df, "PRODUCTION (v1_base Frozen)"
    slug = symbol.replace(".NS", "").lower()
    dec_path = RESEARCH_DIR / f"{slug}_decisions.csv"
    if dec_path.exists():
        df = pd.read_csv(dec_path, index_col="Date", parse_dates=True)
        return df, "RESEARCH (Non-Prod Walk-Forward)"
    return pd.DataFrame(), "UNAVAILABLE"


def render_stock_terminal(reliance_features_df: pd.DataFrame, reliance_decisions_df: pd.DataFrame) -> None:
    """Render candlestick, volume, factor indicators, and real production/research decisions."""
    st.subheader("Stock Analysis Terminal (Historical Data Only)")
    symbol = st.selectbox("Select NSE Stock", UNIVERSE, index=0, key="term_stock_select")

    df, data_badge = _load_stock_data(symbol, reliance_features_df)
    dec_df, dec_badge = _load_stock_decisions(symbol, reliance_decisions_df)
    freshness = assess_data_freshness(df, data_badge)
    st.caption(
        f"**Data Source Status:** `{freshness.source_label}` | "
        f"Latest: `{freshness.latest_date}` · Rows: `{freshness.row_count}` · Missing OHLCV: `{freshness.missing_cells}` — Not live market data."
    )
    if freshness.available and freshness.warning:
        st.caption(f"**Freshness Notice:** {freshness.warning}")

    if df.empty:
        st.warning(
            f"Historical dataset for `{symbol}` is not available in this local environment. "
            "No fabricated values are displayed."
        )
        return

    latest = df.iloc[-1]
    latest_dt = df.index[-1].strftime("%Y-%m-%d")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Symbol", symbol, f"As of {latest_dt}")
    c2.metric("Latest Close", f"₹{float(latest['Close']):,.2f}")
    c3.metric("Day Range", f"₹{float(latest['Low']):,.2f} – ₹{float(latest['High']):,.2f}")
    c4.metric("Volume", f"{int(latest['Volume']):,}" if "Volume" in latest and pd.notna(latest["Volume"]) else "N/A")

    # Candlestick chart
    tail = df.tail(120)
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=tail.index,
                open=tail["Open"],
                high=tail["High"],
                low=tail["Low"],
                close=tail["Close"],
                increasing_line_color="#10B981",
                decreasing_line_color="#EF4444",
                name=symbol,
            )
        ]
    )
    fig.update_layout(
        title=f"{symbol} — Daily Candlestick Chart (Last 120 Historical Sessions)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,13,27,0.48)",
        xaxis_rangeslider_visible=False,
        height=360,
        margin=dict(l=16, r=16, t=42, b=16),
    )
    st.plotly_chart(fig, width="stretch")

    # Volume chart
    if "Volume" in tail.columns:
        vfig = go.Figure(go.Bar(x=tail.index, y=tail["Volume"], name="Volume", marker_color="#3B82F6"))
        vfig.update_layout(
            title=f"{symbol} — Daily Traded Volume",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(7,13,27,0.48)",
            height=190,
            margin=dict(l=16, r=16, t=34, b=16),
        )
        st.plotly_chart(vfig, width="stretch")

    # Five-factor indicators & decision (production for RELIANCE.NS, non-prod walk-forward for other 4)
    st.markdown(f"#### Five-Factor Indicators & Decision (`{dec_badge}`)")
    if not dec_df.empty and "warmup_complete" in df.columns:
        ready_df = df[df["warmup_complete"].astype(bool)]
        ready_row = ready_df.iloc[-1] if not ready_df.empty else df.iloc[-1]
        factors = explain_factors(ready_row)
        cols = st.columns(5)
        for col, (fname, finfo) in zip(cols, factors.items()):
            col.metric(fname, f"{finfo['score']:+.3f}")
            col.caption(finfo["interpretation"])
        st.caption(
            "Note: Individual factor scores are market **indicators**, not causal SHAP/XGBoost feature attributions."
        )
        ld = dec_df.iloc[-1]
        st.info(
            f"**{dec_badge} Decision (`{dec_df.index[-1].strftime('%Y-%m-%d')}`):** `{ld['action']}` | "
            f"BUY `{float(ld['prob_buy']):.1%}` · HOLD `{float(ld['prob_hold']):.1%}` · SELL `{float(ld['prob_sell']):.1%}` | "
            f"Disagreement `{float(ld['disagreement']):.4f}` · Entropy `{float(ld['entropy']):.4f}` · "
            f"Threshold `{float(ld['adaptive_threshold']):.3f}`\n\n{ld['reasoning']}"
        )
    else:
        st.info(
            f"Decision log unavailable for `{symbol}` — no unavailable historical predictions are fabricated."
        )
