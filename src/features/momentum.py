"""Factor 2: Momentum using RSI(14), ROC(5), and ROC(10)."""

import numpy as np
import pandas as pd

from src.features.normalization import rolling_tanh_normalize


def compute_momentum_factor(
    df: pd.DataFrame,
    rsi_period: int = 14,
    roc_periods: tuple[int, int] = (5, 10),
    norm_window: int = 252,
) -> pd.DataFrame:
    """Compute RSI(14), ROC(5/10), and normalized Momentum factor in [-1, 1]."""
    out = pd.DataFrame(index=df.index)
    price = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]

    delta = price.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss edge case cleanly
    rsi = rsi.where(avg_loss > 0, 100.0)
    rsi = rsi.where((avg_gain > 0) | (avg_loss > 0), 50.0)

    out["RSI_14"] = rsi
    r1, r2 = roc_periods
    out["ROC_5"] = price.pct_change(periods=r1)
    out["ROC_10"] = price.pct_change(periods=r2)

    rsi_norm = np.clip((out["RSI_14"] - 50.0) / 50.0, -1.0, 1.0)
    roc5_norm = rolling_tanh_normalize(out["ROC_5"], window=norm_window)
    roc10_norm = rolling_tanh_normalize(out["ROC_10"], window=norm_window)

    raw_score = 0.40 * rsi_norm + 0.35 * roc5_norm + 0.25 * roc10_norm
    out["factor_momentum"] = np.clip(raw_score, -1.0, 1.0)
    return out
