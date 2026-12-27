"""Factor 3: Volatility using ATR(14), ATR%, and 20-day realized volatility."""

import numpy as np
import pandas as pd


def compute_volatility_factor(
    df: pd.DataFrame,
    atr_period: int = 14,
    rv_window: int = 20,
    pct_window: int = 252,
) -> pd.DataFrame:
    """Compute ATR(14), ATR%, realized volatility, and signed Volatility factor in [-1, 1]."""
    out = pd.DataFrame(index=df.index)
    high = df["Adj High"] if "Adj High" in df.columns else df["High"]
    low = df["Adj Low"] if "Adj Low" in df.columns else df["Low"]
    close = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["ATR_14"] = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()
    out["ATR_pct"] = (out["ATR_14"] / close.replace(0.0, np.nan)) * 100.0
    out["daily_return"] = close.pct_change()
    out["RV_20"] = out["daily_return"].rolling(window=rv_window, min_periods=10).std() * np.sqrt(252) * 100.0

    # Also retain unadjusted ATR for risk-management stop-loss sizing on raw prices
    raw_prev_close = df["Close"].shift(1)
    raw_tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - raw_prev_close).abs(),
            (df["Low"] - raw_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14_raw"] = raw_tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()

    atr_pct_rank = out["ATR_pct"].rolling(window=pct_window, min_periods=20).rank(pct=True)
    rv_pct_rank = out["RV_20"].rolling(window=pct_window, min_periods=20).rank(pct=True)
    vol_pct = 0.5 * atr_pct_rank + 0.5 * rv_pct_rank
    out["volatility_percentile"] = vol_pct.clip(0.0, 1.0)

    # Signed representation: low volatility -> positive, high volatility -> negative
    out["factor_volatility"] = np.clip(1.0 - 2.0 * out["volatility_percentile"], -1.0, 1.0)
    return out
