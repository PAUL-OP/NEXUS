"""Data quality validation for OHLCV market datasets."""

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_OHLC_COLS = ["Open", "High", "Low", "Close"]


def validate_ohlcv(
    df: pd.DataFrame,
    name: str = "dataset",
    require_volume: bool = True,
    extreme_return_threshold: float = 0.15,
    max_gap_calendar_days: int = 7,
) -> dict[str, Any]:
    """Validate OHLCV structure, duplicates, missing values, OHLC consistency, and gaps."""
    report: dict[str, Any] = {
        "name": name,
        "row_count": int(len(df)),
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "missing_pct": {},
        "duplicate_dates": 0,
        "ohlc_violations": 0,
        "negative_volume_rows": 0,
        "large_date_gaps": [],
        "extreme_return_dates": [],
    }

    if df is None or df.empty:
        report["is_valid"] = False
        report["errors"].append(f"{name}: dataset is empty.")
        return report

    required = list(REQUIRED_OHLC_COLS) + (["Volume"] if require_volume else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        report["is_valid"] = False
        report["errors"].append(f"{name}: missing required columns {missing_cols}.")
        return report

    if not isinstance(df.index, pd.DatetimeIndex):
        report["is_valid"] = False
        report["errors"].append(f"{name}: index must be a DatetimeIndex.")
        return report

    # Duplicates
    dup_count = int(df.index.duplicated().sum())
    report["duplicate_dates"] = dup_count
    if dup_count > 0:
        report["is_valid"] = False
        report["errors"].append(f"{name}: found {dup_count} duplicate trading dates.")

    # Missing percentages
    for col in required + (["Adj Close"] if "Adj Close" in df.columns else []):
        pct = float(df[col].isna().mean() * 100.0)
        report["missing_pct"][col] = round(pct, 4)
        if pct > 0:
            report["warnings"].append(f"{name}: column '{col}' has {pct:.2f}% missing values.")

    # OHLC consistency on non-null rows
    valid_ohlc = df[REQUIRED_OHLC_COLS].dropna()
    if not valid_ohlc.empty:
        bad_high = (valid_ohlc["High"] < valid_ohlc["Open"]) | (
            valid_ohlc["High"] < valid_ohlc["Close"]
        )
        bad_low = (valid_ohlc["Low"] > valid_ohlc["Open"]) | (
            valid_ohlc["Low"] > valid_ohlc["Close"]
        )
        bad_hl = valid_ohlc["High"] < valid_ohlc["Low"]
        violations = int((bad_high | bad_low | bad_hl).sum())
        report["ohlc_violations"] = violations
        if violations > 0:
            report["is_valid"] = False
            report["errors"].append(
                f"{name}: found {violations} OHLC consistency violations."
            )

    if require_volume and "Volume" in df.columns:
        neg_vol = int((df["Volume"].dropna() < 0).sum())
        report["negative_volume_rows"] = neg_vol
        if neg_vol > 0:
            report["is_valid"] = False
            report["errors"].append(
                f"{name}: found {neg_vol} rows with negative Volume."
            )

    # Date gaps
    diffs = df.index.to_series().diff().dt.days
    gap_dates = diffs[diffs > max_gap_calendar_days]
    if not gap_dates.empty:
        report["large_date_gaps"] = [
            {"date": idx.strftime("%Y-%m-%d"), "calendar_days": int(val)}
            for idx, val in gap_dates.items()
        ]
        report["warnings"].append(
            f"{name}: {len(gap_dates)} date gaps > {max_gap_calendar_days} calendar days."
        )

    # Extreme returns (informational only; do not auto-remove crashes)
    close_series = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    rets = close_series.pct_change()
    extremes = rets[rets.abs() > extreme_return_threshold]
    if not extremes.empty:
        report["extreme_return_dates"] = [
            {"date": idx.strftime("%Y-%m-%d"), "return": round(float(val), 4)}
            for idx, val in extremes.items()
        ]
        report["warnings"].append(
            f"{name}: {len(extremes)} sessions with |return| > {extreme_return_threshold:.0%}."
        )

    return report
