"""Five-session forward return label generation and purged chronological splitting."""

import numpy as np
import pandas as pd

from src.backtesting.costs import estimate_round_trip_cost_pct
from src.utils.helpers import load_yaml_config


LABEL_TO_INT = {"SELL": 0, "HOLD": 1, "BUY": 2}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}


def generate_forward_labels(
    df: pd.DataFrame,
    horizon_sessions: int | None = None,
    buy_threshold_net: float | None = None,
    sell_threshold_net: float | None = None,
    round_trip_cost_pct: float | None = None,
) -> pd.DataFrame:
    """Generate 3-class labels (SELL=0, HOLD=1, BUY=2) from 5-session net forward open-to-open returns."""
    settings = load_yaml_config("config/settings.yaml")
    l_cfg = settings["labels"]

    horizon = int(horizon_sessions if horizon_sessions is not None else l_cfg["forward_horizon_sessions"])
    buy_thr = float(buy_threshold_net if buy_threshold_net is not None else l_cfg["buy_threshold_net"])
    sell_thr = float(sell_threshold_net if sell_threshold_net is not None else l_cfg["sell_threshold_net"])
    rt_cost = float(
        round_trip_cost_pct if round_trip_cost_pct is not None else estimate_round_trip_cost_pct()
    )

    out = df.copy()
    open_price = out["Adj Open"] if "Adj Open" in out.columns else out["Open"]
    entry_open = open_price.shift(-1)
    exit_open = open_price.shift(-(1 + horizon))

    out["forward_gross_return"] = (exit_open / entry_open) - 1.0
    out["estimated_rt_cost_pct"] = rt_cost
    out["forward_net_return"] = out["forward_gross_return"] - rt_cost
    # Explicit trading-date timestamp when Open(T+1+horizon) becomes observable
    out["label_maturity_date"] = pd.Series(out.index, index=out.index).shift(-(1 + horizon))

    valid_mask = out["forward_net_return"].notna()
    if "warmup_complete" in out.columns:
        valid_mask = valid_mask & out["warmup_complete"].astype(bool)

    label_str = np.where(
        out["forward_net_return"] > buy_thr,
        "BUY",
        np.where(out["forward_net_return"] < sell_thr, "SELL", "HOLD"),
    )
    out["target_label"] = pd.Series(label_str, index=out.index).where(valid_mask, other=np.nan)
    out["target"] = out["target_label"].map(LABEL_TO_INT)
    return out


def chronological_split_with_purge(
    df: pd.DataFrame,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    purge_sessions: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled data chronologically into train, validation, and unseen test with purge gaps."""
    settings = load_yaml_config("config/settings.yaml")
    s_cfg = settings["splits"]

    tr_ratio = float(train_ratio if train_ratio is not None else s_cfg["train_ratio"])
    va_ratio = float(val_ratio if val_ratio is not None else s_cfg["val_ratio"])
    purge = int(purge_sessions if purge_sessions is not None else s_cfg["purge_sessions"])

    eligible = df[df["target"].notna()].sort_index()
    n = len(eligible)
    if n < 30:
        raise ValueError(f"Insufficient eligible labeled rows ({n}) for chronological split.")

    train_end = int(n * tr_ratio)
    val_start = train_end + purge
    val_end = val_start + int(n * va_ratio)
    test_start = val_end + purge

    if test_start >= n:
        raise ValueError("Purge gaps leave no rows for final test split.")

    train_df = eligible.iloc[:train_end].copy()
    val_df = eligible.iloc[val_start:val_end].copy()
    test_df = eligible.iloc[test_start:].copy()
    return train_df, val_df, test_df
