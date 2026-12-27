"""Factor 5: Market Regime detection using NIFTY 50 trend and India VIX / RV fallback."""

import numpy as np
import pandas as pd

from src.features.normalization import rolling_tanh_normalize


REGIME_TO_CODE = {
    "bullish": 0,
    "sideways": 1,
    "bearish": 2,
    "high_volatility": 3,
}
CODE_TO_REGIME = {v: k for k, v in REGIME_TO_CODE.items()}


def compute_market_regime_factor(
    df: pd.DataFrame,
    high_vix_percentile: float = 80.0,
    trend_threshold: float = 0.15,
    norm_window: int = 252,
) -> pd.DataFrame:
    """Classify daily market regime and compute scalar Market Regime factor in [-1, 1]."""
    out = pd.DataFrame(index=df.index)

    nifty_ema20 = df["NIFTY_EMA20"]
    nifty_ema50 = df["NIFTY_EMA50"]
    nifty_spread = (nifty_ema20 / nifty_ema50.replace(0.0, np.nan)) - 1.0
    nifty_trend_score = rolling_tanh_normalize(nifty_spread, window=norm_window)
    out["nifty_trend_score"] = nifty_trend_score

    vix_pct = df["VIX_Percentile_252"].fillna(50.0)
    out["vix_percentile"] = vix_pct

    is_high_vol = vix_pct >= high_vix_percentile
    is_bullish = (~is_high_vol) & (nifty_ema20 > nifty_ema50) & (nifty_trend_score > trend_threshold)
    is_bearish = (~is_high_vol) & (nifty_ema20 < nifty_ema50) & (nifty_trend_score < -trend_threshold)

    regime = np.where(
        is_high_vol,
        "high_volatility",
        np.where(is_bullish, "bullish", np.where(is_bearish, "bearish", "sideways")),
    )
    out["market_regime"] = regime
    out["regime_code"] = pd.Series(regime, index=df.index).map(REGIME_TO_CODE).astype(int)

    # Scalar factor in [-1, 1] for the 5-factor vector
    # High volatility penalizes directional confidence; bullish positive, bearish negative, sideways near 0
    vol_penalty = np.clip((vix_pct - 50.0) / 50.0, 0.0, 1.0)
    scalar = np.where(
        regime == "high_volatility",
        -0.6 - 0.4 * vol_penalty,
        np.where(
            regime == "sideways",
            0.2 * nifty_trend_score,
            nifty_trend_score,
        ),
    )
    out["factor_market_regime"] = np.clip(scalar, -1.0, 1.0)
    return out
