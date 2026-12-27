"""Unified five-factor feature pipeline and factor explanation utilities."""

from typing import Any

import pandas as pd

from src.features.market_regime import compute_market_regime_factor
from src.features.momentum import compute_momentum_factor
from src.features.trend import compute_trend_factor
from src.features.volatility import compute_volatility_factor
from src.features.volume_pressure import compute_volume_pressure_factor
from src.utils.helpers import ensure_directories, get_project_root, load_yaml_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

FACTOR_COLUMNS = [
    "factor_trend",
    "factor_momentum",
    "factor_volatility",
    "factor_volume_pressure",
    "factor_market_regime",
]


def build_features(df: pd.DataFrame, save_output: bool = True) -> pd.DataFrame:
    """Compute all five normalized factors and retain underlying indicators."""
    settings = load_yaml_config("config/settings.yaml")
    f_cfg = settings["features"]
    data_cfg = settings["data"]

    norm_window = int(f_cfg.get("normalization_window", 252))
    trend_df = compute_trend_factor(
        df,
        ema_periods=tuple(f_cfg.get("ema_periods", [20, 50, 200])),
        norm_window=norm_window,
    )
    mom_df = compute_momentum_factor(
        df,
        rsi_period=int(f_cfg.get("rsi_period", 14)),
        roc_periods=tuple(f_cfg.get("roc_periods", [5, 10])),
        norm_window=norm_window,
    )
    vol_df = compute_volatility_factor(
        df,
        atr_period=int(f_cfg.get("atr_period", 14)),
        rv_window=int(f_cfg.get("realized_vol_window", 20)),
        pct_window=norm_window,
    )
    vp_df = compute_volume_pressure_factor(
        df,
        volume_window=int(f_cfg.get("volume_window", 20)),
        obv_window=int(f_cfg.get("obv_momentum_window", 10)),
        norm_window=norm_window,
    )
    reg_df = compute_market_regime_factor(
        df,
        high_vix_percentile=float(f_cfg.get("high_vix_percentile_threshold", 80.0)),
        trend_threshold=float(f_cfg.get("regime_trend_threshold", 0.15)),
        norm_window=norm_window,
    )

    combined = pd.concat([df, trend_df, mom_df, vol_df, vp_df, reg_df], axis=1)
    # Mark rows where all 5 factor scores and core indicators are populated (post warm-up)
    required_for_ready = FACTOR_COLUMNS + ["EMA_200", "RSI_14", "ATR_14_raw", "volatility_percentile"]
    combined["warmup_complete"] = combined[required_for_ready].notna().all(axis=1)

    if save_output:
        proc_dir = get_project_root() / data_cfg["processed_dir"]
        ensure_directories([proc_dir])
        out_path = proc_dir / "features.csv"
        combined.to_csv(out_path, index=True)
        logger.info(
            "Saved feature dataset (%d total rows, %d post-warmup) to %s",
            len(combined),
            int(combined["warmup_complete"].sum()),
            out_path,
        )

    return combined


def _interpret_score(score: float, pos_label: str, neg_label: str, neu_label: str = "Neutral") -> str:
    if score >= 0.15:
        return pos_label
    if score <= -0.15:
        return neg_label
    return neu_label


def explain_factors(row: pd.Series) -> dict[str, dict[str, Any]]:
    """Return human-readable explanations for all five factors on a single trading session."""
    return {
        "Trend Strength": {
            "score": round(float(row["factor_trend"]), 4),
            "interpretation": _interpret_score(row["factor_trend"], "Bullish trend", "Bearish trend", "Weak/mixed trend"),
            "indicators": {
                "EMA_20": round(float(row["EMA_20"]), 2),
                "EMA_50": round(float(row["EMA_50"]), 2),
                "EMA_200": round(float(row["EMA_200"]), 2),
            },
        },
        "Momentum": {
            "score": round(float(row["factor_momentum"]), 4),
            "interpretation": _interpret_score(row["factor_momentum"], "Strengthening upward momentum", "Downward momentum", "Neutral momentum"),
            "indicators": {
                "RSI_14": round(float(row["RSI_14"]), 2),
                "ROC_5": round(float(row["ROC_5"]) * 100, 2),
                "ROC_10": round(float(row["ROC_10"]) * 100, 2),
            },
        },
        "Volatility": {
            "score": round(float(row["factor_volatility"]), 4),
            "interpretation": _interpret_score(row["factor_volatility"], "Low volatility (favorable risk)", "High volatility (elevated risk)", "Moderate volatility"),
            "indicators": {
                "ATR_14": round(float(row["ATR_14"]), 2),
                "ATR_pct": round(float(row["ATR_pct"]), 2),
                "Volatility_Pct": round(float(row["volatility_percentile"]) * 100, 1),
            },
        },
        "Volume-Pressure Imbalance": {
            "score": round(float(row["factor_volume_pressure"]), 4),
            "interpretation": _interpret_score(row["factor_volume_pressure"], "Buying pressure supported by volume", "Selling pressure supported by volume", "Balanced/weak pressure"),
            "indicators": {
                "Relative_Volume": round(float(row["Relative_Volume"]), 2),
                "CLV": round(float(row["CLV"]), 3),
                "Pattern": str(row.get("volume_pattern", "")),
            },
        },
        "Market Regime": {
            "score": round(float(row["factor_market_regime"]), 4),
            "interpretation": f"Regime: {row['market_regime']}",
            "indicators": {
                "Regime": str(row["market_regime"]),
                "VIX_Percentile": round(float(row["vix_percentile"]), 1),
                "VIX_Fallback": bool(row.get("vix_is_fallback", False)),
            },
        },
    }
