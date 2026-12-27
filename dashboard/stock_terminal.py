"""Dedicated Stock Analysis Terminal supporting the 5-stock NSE universe (offline-safe)."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features.feature_pipeline import explain_factors
from src.utils.data_status import assess_data_freshness

UNIVERSE = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS", "ICICIBANK.NS"]


def _load_stock_data(symbol: str, reliance_features_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Load processed or cached historical OHLCV for symbol; never fabricate data."""
    if symbol == "RELIANCE.NS":
        return reliance_features_df, "PROCESSED HISTORICAL (Offline)"
    slug = symbol.replace(".NS", "").lower()
    cache_path = Path(f"data/cache/phase21/{slug}_raw.csv")
    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        return df, "CACHED HISTORICAL (Local Research Cache)"
    return pd.DataFrame(), "UNAVAILABLE (No local dataset)"


def render_stock_terminal(reliance_features_df: pd.DataFrame, reliance_decisions_df: pd.DataFrame) -> None:
    """Render candlestick, volume, factor indicators, and honest decision availability."""
    st.subheader("Stock Analysis Terminal (Historical Data Only)")
    symbol = st.selectbox("Select NSE Stock", UNIVERSE, index=0, key="term_stock_select")

    df, data_badge = _load_stock_data(symbol, reliance_features_df)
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
            "Run ingestion locally to cache it; no fabricated values are displayed."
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
                name=symbol,
            )
        ]
    )
    fig.update_layout(
        title=f"{symbol} — Daily Candlestick Chart (Last 120 Historical Sessions)",
        template="plotly_dark",
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        xaxis_rangeslider_visible=False,
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Volume chart
    if "Volume" in tail.columns:
        vfig = go.Figure(go.Bar(x=tail.index, y=tail["Volume"], name="Volume", marker_color="#4EA8DE"))
        vfig.update_layout(
            title=f"{symbol} — Daily Traded Volume",
            template="plotly_dark",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#131A26",
            height=200,
            margin=dict(l=20, r=20, t=35, b=20),
        )
        st.plotly_chart(vfig, use_container_width=True)

    # Production decision & factor indicators (only RELIANCE.NS has frozen v1_base production log)
    st.markdown("#### Five-Factor Indicators & Production Decision")
    if symbol == "RELIANCE.NS" and not reliance_decisions_df.empty and "warmup_complete" in df.columns:
        ready_row = df[df["warmup_complete"]].iloc[-1]
        factors = explain_factors(ready_row)
        cols = st.columns(5)
        for col, (fname, finfo) in zip(cols, factors.items()):
            col.metric(fname, f"{finfo['score']:+.3f}")
            col.caption(finfo["interpretation"])
        st.caption(
            "Note: Individual factor scores are market **indicators**, not causal SHAP/XGBoost feature attributions."
        )
        ld = reliance_decisions_df.iloc[-1]
        st.info(
            f"**Production Decision (`{reliance_decisions_df.index[-1].strftime('%Y-%m-%d')}`):** `{ld['action']}` | "
            f"BUY `{float(ld['prob_buy']):.1%}` · HOLD `{float(ld['prob_hold']):.1%}` · SELL `{float(ld['prob_sell']):.1%}` | "
            f"Disagreement `{float(ld['disagreement']):.4f}` · Entropy `{float(ld['entropy']):.4f}` · "
            f"Threshold `{float(ld['adaptive_threshold']):.3f}`\n\n{ld['reasoning']}"
        )
    else:
        st.info(
            f"Production `v1_base` decision log and five-factor snapshot are currently precomputed for `RELIANCE.NS` only. "
            f"Unavailable for `{symbol}` — no unavailable historical predictions are fabricated."
        )
