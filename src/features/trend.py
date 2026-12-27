"""Factor 1: Trend Strength using EMA 20, EMA 50, EMA 200."""

import numpy as np
import pandas as pd

from src.features.normalization import rolling_tanh_normalize


def compute_trend_factor(
    df: pd.DataFrame,
    ema_periods: tuple[int, int, int] = (20, 50, 200),
    norm_window: int = 252,
) -> pd.DataFrame:
    """Compute EMA indicators and normalized Trend Strength factor in [-1, 1]."""
    out = pd.DataFrame(index=df.index)
    price = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]

    p_fast, p_mid, p_slow = ema_periods
    out["EMA_20"] = price.ewm(span=p_fast, adjust=False).mean()
    out["EMA_50"] = price.ewm(span=p_mid, adjust=False).mean()
    out["EMA_200"] = price.ewm(span=p_slow, adjust=False).mean()

    out["close_vs_ema20"] = (price / out["EMA_20"]) - 1.0
    out["ema20_vs_ema50"] = (out["EMA_20"] / out["EMA_50"]) - 1.0
    out["ema50_vs_ema200"] = (out["EMA_50"] / out["EMA_200"]) - 1.0

    n1 = rolling_tanh_normalize(out["ema20_vs_ema50"], window=norm_window)
    n2 = rolling_tanh_normalize(out["ema50_vs_ema200"], window=norm_window)
    n3 = rolling_tanh_normalize(out["close_vs_ema20"], window=norm_window)

    raw_score = 0.35 * n1 + 0.35 * n2 + 0.30 * n3
    out["factor_trend"] = np.clip(raw_score, -1.0, 1.0)
    return out
