"""Data freshness, missing-value, and checkpoint reliability checks (never fabricates data)."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DataFreshnessStatus:
    """Honest status report for a local market dataset."""

    available: bool
    source_label: str
    latest_date: str
    row_count: int
    missing_cells: int
    days_since_latest: int | None
    is_stale: bool
    warning: str


def assess_data_freshness(
    df: pd.DataFrame,
    source_label: str,
    reference_date: pd.Timestamp | None = None,
    stale_after_days: int = 10,
) -> DataFreshnessStatus:
    """Inspect a historical OHLCV/feature DataFrame for availability, gaps, and staleness."""
    if df is None or df.empty:
        return DataFreshnessStatus(
            available=False,
            source_label="UNAVAILABLE (No local dataset)",
            latest_date="N/A",
            row_count=0,
            missing_cells=0,
            days_since_latest=None,
            is_stale=True,
            warning="No local dataset available; no fabricated values are displayed.",
        )

    latest_ts = pd.Timestamp(df.index[-1])
    if latest_ts.tzinfo is not None:
        latest_ts = latest_ts.tz_localize(None)
    ref_ts = pd.Timestamp.now().normalize() if reference_date is None else pd.Timestamp(reference_date).normalize()
    if ref_ts.tzinfo is not None:
        ref_ts = ref_ts.tz_localize(None)

    days_old = max(0, int((ref_ts - latest_ts.normalize()).days))
    ohlcv_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    missing_cells = int(df[ohlcv_cols].isna().sum().sum()) if ohlcv_cols else int(df.isna().sum().sum())
    is_stale = days_old > stale_after_days

    warnings: list[str] = []
    if is_stale:
        warnings.append(f"Dataset is {days_old} calendar days old (offline historical snapshot, not live market data).")
    if missing_cells > 0:
        warnings.append(f"Detected {missing_cells} missing OHLCV cell(s); missing values are not forward-filled.")

    return DataFreshnessStatus(
        available=True,
        source_label=source_label,
        latest_date=latest_ts.strftime("%Y-%m-%d"),
        row_count=int(len(df)),
        missing_cells=missing_cells,
        days_since_latest=days_old,
        is_stale=is_stale,
        warning=" ".join(warnings),
    )


def check_checkpoint_exists(model_versions: list[dict]) -> tuple[bool, str]:
    """Verify whether the latest registered model metadata points to an existing checkpoint file."""
    if not model_versions:
        return False, "No registered model metadata found in models/metadata/."
    latest = model_versions[-1]
    ckpt_str = latest.get("checkpoint_path", "")
    if not ckpt_str:
        return False, f"Model version `{latest.get('version', 'unknown')}` has no checkpoint_path recorded."
    ckpt_path = Path(ckpt_str)
    if not ckpt_path.exists():
        return False, f"Checkpoint file missing at `{ckpt_path}` (version `{latest.get('version', 'unknown')}`)."
    return True, f"Verified checkpoint for `{latest.get('version', 'unknown')}`."
