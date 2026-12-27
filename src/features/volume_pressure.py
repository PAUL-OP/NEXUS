"""Factor 4: Volume-Pressure Imbalance (custom NEXUS Trade factor)."""

import numpy as np
import pandas as pd

from src.features.normalization import rolling_tanh_normalize


def compute_volume_pressure_factor(
    df: pd.DataFrame,
    volume_window: int = 20,
    obv_window: int = 10,
    norm_window: int = 252,
) -> pd.DataFrame:
    """Compute Relative Volume, CLV, OBV momentum, and Volume-Pressure factor in [-1, 1]."""
    out = pd.DataFrame(index=df.index)
    high = df["Adj High"] if "Adj High" in df.columns else df["High"]
    low = df["Adj Low"] if "Adj Low" in df.columns else df["Low"]
    close = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    volume = df["Volume"].astype(float)

    mean_vol = volume.rolling(window=volume_window, min_periods=5).mean().replace(0.0, np.nan)
    out["Relative_Volume"] = (volume / mean_vol).fillna(1.0)

    hl_range = high - low
    clv = np.where(hl_range > 0.0, (2.0 * close - high - low) / hl_range, 0.0)
    out["CLV"] = np.clip(clv, -1.0, 1.0)

    price_diff = close.diff().fillna(0.0)
    obv_step = np.where(price_diff > 0.0, volume, np.where(price_diff < 0.0, -volume, 0.0))
    out["OBV"] = pd.Series(obv_step, index=df.index).cumsum()
    vol_sum = volume.rolling(window=obv_window, min_periods=5).sum().replace(0.0, np.nan)
    out["OBV_momentum"] = (out["OBV"].diff(obv_window) / vol_sum).fillna(0.0)

    rv_clv_norm = rolling_tanh_normalize(out["Relative_Volume"] * out["CLV"], window=norm_window)
    obv_norm = rolling_tanh_normalize(out["OBV_momentum"], window=norm_window)

    raw_score = 0.35 * rv_clv_norm + 0.30 * obv_norm + 0.35 * out["CLV"]
    out["factor_volume_pressure"] = np.clip(raw_score, -1.0, 1.0)

    # Diagnostic pattern label (market-pressure indicator, not participant identity)
    conds = [
        (out["Relative_Volume"] >= 1.3) & (out["CLV"] > 0.2),
        (out["Relative_Volume"] >= 1.3) & (out["CLV"] < -0.2),
        (out["Relative_Volume"] >= 1.3) & (out["CLV"].abs() <= 0.2),
        (out["Relative_Volume"] < 0.8) & (out["CLV"].abs() > 0.5),
    ]
    choices = [
        "High volume + positive pressure",
        "High volume + negative pressure",
        "High volume + little price progress",
        "Price movement without volume confirmation",
    ]
    out["volume_pattern"] = np.select(conds, choices, default="Balanced volume pressure")
    return out
