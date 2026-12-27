"""Rolling historical normalization helper (strictly causal, no future leakage)."""

import numpy as np
import pandas as pd


def rolling_tanh_normalize(
    series: pd.Series,
    window: int = 252,
    min_periods: int = 20,
    scale: float = 2.0,
) -> pd.Series:
    """Normalize a series using strictly past/current rolling mean and std, mapped to (-1, 1)."""
    roll_mean = series.rolling(window=window, min_periods=min_periods).mean()
    roll_std = series.rolling(window=window, min_periods=min_periods).std().replace(0.0, np.nan)
    z = (series - roll_mean) / roll_std
    z = z.fillna(0.0)
    return pd.Series(np.tanh(z / scale), index=series.index, dtype=float)
