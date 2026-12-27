"""Data preprocessing, corporate-action adjustment, contextual alignment, and VIX fallback."""

import json
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.validation import validate_ohlcv
from src.utils.helpers import ensure_directories, get_project_root, load_yaml_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _deduplicate_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Sort chronologically and drop exact duplicate index entries, keeping first."""
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "Date"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def compute_adjusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve raw OHLC for execution and compute adjusted OHLC for indicators.

    Uses Adj Close / Close ratio when Adj Close is available; otherwise uses raw OHLC.
    """
    out = df.copy()
    if "Adj Close" in out.columns and out["Adj Close"].notna().any():
        ratio = np.where(out["Close"] > 0, out["Adj Close"] / out["Close"], 1.0)
        out["Adj Open"] = out["Open"] * ratio
        out["Adj High"] = out["High"] * ratio
        out["Adj Low"] = out["Low"] * ratio
        out["Adj Close"] = out["Adj Close"]
    else:
        out["Adj Open"] = out["Open"]
        out["Adj High"] = out["High"]
        out["Adj Low"] = out["Low"]
        out["Adj Close"] = out["Close"]
    return out


def preprocess_market_data(
    reliance_df: pd.DataFrame,
    nifty_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame] = None,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, validate, align, and save RELIANCE.NS with NIFTY 50 and India VIX context."""
    settings = load_yaml_config("config/settings.yaml")
    data_cfg = settings["data"]

    rel_raw = _deduplicate_and_sort(reliance_df)
    nifty_raw = _deduplicate_and_sort(nifty_df)
    vix_raw = _deduplicate_and_sort(vix_df) if vix_df is not None and not vix_df.empty else pd.DataFrame()

    # Validate before cleaning
    rel_val = validate_ohlcv(rel_raw, name="RELIANCE.NS", require_volume=True)
    nifty_val = validate_ohlcv(nifty_raw, name="NIFTY50", require_volume=False)
    vix_val = (
        validate_ohlcv(vix_raw, name="INDIAVIX", require_volume=False)
        if not vix_raw.empty
        else {"name": "INDIAVIX", "row_count": 0, "is_valid": False, "warnings": ["INDIAVIX unavailable; using fallback."]}
    )

    # Never forward-fill missing OHLCV for the tradable stock; drop only rows missing core OHLCV
    core_cols = ["Open", "High", "Low", "Close", "Volume"]
    before_drop = len(rel_raw)
    rel_clean = rel_raw.dropna(subset=core_cols).copy()
    dropped_rows = before_drop - len(rel_clean)
    if dropped_rows > 0:
        logger.warning("Dropped %d RELIANCE rows with missing OHLCV (no forward-fill).", dropped_rows)

    rel_clean = compute_adjusted_ohlc(rel_clean)

    # Build unified trading-date frame anchored to RELIANCE.NS sessions
    merged = pd.DataFrame(index=rel_clean.index)
    for col in ["Open", "High", "Low", "Close", "Adj Open", "Adj High", "Adj Low", "Adj Close", "Volume"]:
        merged[col] = rel_clean[col]

    # Align NIFTY 50 by trading date
    nifty_close_col = "Adj Close" if "Adj Close" in nifty_raw.columns and nifty_raw["Adj Close"].notna().any() else "Close"
    nifty_aligned = nifty_raw[[c for c in ["Open", "High", "Low", "Close"] if c in nifty_raw.columns]].copy()
    nifty_aligned["NIFTY_Close"] = nifty_raw[nifty_close_col]
    nifty_aligned = nifty_aligned.reindex(merged.index)

    merged["NIFTY_Open"] = nifty_aligned["Open"] if "Open" in nifty_aligned else np.nan
    merged["NIFTY_High"] = nifty_aligned["High"] if "High" in nifty_aligned else np.nan
    merged["NIFTY_Low"] = nifty_aligned["Low"] if "Low" in nifty_aligned else np.nan
    merged["NIFTY_Close"] = nifty_aligned["NIFTY_Close"]
    merged["NIFTY_Return"] = merged["NIFTY_Close"].pct_change()
    merged["NIFTY_EMA20"] = merged["NIFTY_Close"].ewm(span=20, adjust=False).mean()
    merged["NIFTY_EMA50"] = merged["NIFTY_Close"].ewm(span=50, adjust=False).mean()
    merged["NIFTY_Direction"] = np.where(merged["NIFTY_EMA20"] > merged["NIFTY_EMA50"], 1, -1)

    # Realized volatility fallback (annualized %) from NIFTY returns
    nifty_rv_20 = merged["NIFTY_Return"].rolling(window=20, min_periods=10).std() * np.sqrt(252) * 100.0
    merged["NIFTY_RV20"] = nifty_rv_20

    # Align India VIX and apply documented realized-volatility fallback where missing
    if not vix_raw.empty and "Close" in vix_raw.columns:
        vix_series = vix_raw["Close"].reindex(merged.index)
    else:
        vix_series = pd.Series(index=merged.index, dtype=float)

    merged["India_VIX_Raw"] = vix_series
    merged["vix_is_fallback"] = vix_series.isna()
    merged["India_VIX"] = vix_series.fillna(nifty_rv_20)
    merged["VIX_Change"] = merged["India_VIX"].pct_change()
    merged["VIX_Percentile_252"] = (
        merged["India_VIX"]
        .rolling(window=252, min_periods=20)
        .rank(pct=True)
        * 100.0
    )

    fallback_pct = float(merged["vix_is_fallback"].mean() * 100.0)
    date_min = merged.index.min().strftime("%Y-%m-%d") if not merged.empty else None
    date_max = merged.index.max().strftime("%Y-%m-%d") if not merged.empty else None
    years_covered = (
        round((merged.index.max() - merged.index.min()).days / 365.25, 2)
        if len(merged) > 1
        else 0.0
    )

    quality_report: dict[str, Any] = {
        "date_range": {"start": date_min, "end": date_max, "years_covered": years_covered},
        "total_sessions": int(len(merged)),
        "dropped_reliance_rows": int(dropped_rows),
        "vix_fallback_pct": round(fallback_pct, 2),
        "validation": {
            "reliance": rel_val,
            "nifty": nifty_val,
            "indiavix": vix_val,
        },
        "corporate_action_note": (
            "Indicators/returns use Adj Open/High/Low/Close (scaled by Adj Close / Close); "
            "simulated execution preserves unadjusted raw Open/High/Low/Close."
        ),
    }

    if save_outputs:
        proc_dir = get_project_root() / data_cfg["processed_dir"]
        rep_dir = get_project_root() / data_cfg["reports_dir"]
        ensure_directories([proc_dir, rep_dir])

        proc_path = proc_dir / "market_data.csv"
        rep_path = rep_dir / "data_quality_report.json"
        merged.to_csv(proc_path, index=True)
        with rep_path.open("w", encoding="utf-8") as handle:
            json.dump(quality_report, handle, indent=2)
        logger.info("Saved processed dataset (%d rows) to %s", len(merged), proc_path)

    return merged, quality_report
