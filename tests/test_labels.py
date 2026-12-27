"""Automated tests for Phase 4 label generation, purge splitting, and baseline model."""

import numpy as np
import pandas as pd

from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import build_features
from src.labels.target_generator import chronological_split_with_purge, generate_forward_labels
from src.models.baseline import WeightedFiveFactorBaseline
from tests.test_features import _make_synthetic_market


def test_forward_label_alignment_and_tail_exclusion() -> None:
    dates = pd.bdate_range("2024-01-01", periods=15)
    opens = np.arange(100.0, 115.0)
    df = pd.DataFrame(
        {
            "Open": opens,
            "Adj Open": opens,
            "High": opens + 2.0,
            "Low": opens - 2.0,
            "Close": opens + 0.5,
            "Adj Close": opens + 0.5,
            "Volume": 100_000,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    rt_cost = 0.002
    labeled = generate_forward_labels(
        df,
        horizon_sessions=5,
        buy_threshold_net=0.01,
        sell_threshold_net=-0.01,
        round_trip_cost_pct=rt_cost,
    )
    # Row 0: entry = Open[1] = 101.0, exit = Open[6] = 106.0
    expected_net = (106.0 / 101.0 - 1.0) - rt_cost
    assert np.isclose(labeled["forward_net_return"].iloc[0], expected_net)
    assert labeled["target_label"].iloc[0] == "BUY"
    # Last 6 rows cannot see Open(T+6)
    assert labeled["target"].iloc[-6:].isna().all()


def test_chronological_split_and_purge_gap() -> None:
    merged = _make_synthetic_market(350, seed=12)
    feats = build_features(merged, save_output=False)
    labeled = generate_forward_labels(feats)
    train_df, val_df, test_df = chronological_split_with_purge(labeled, purge_sessions=5)

    assert train_df.index.max() < val_df.index.min()
    assert val_df.index.max() < test_df.index.min()

    eligible = labeled[labeled["target"].notna()].sort_index()
    train_last_pos = eligible.index.get_loc(train_df.index.max())
    val_first_pos = eligible.index.get_loc(val_df.index.min())
    val_last_pos = eligible.index.get_loc(val_df.index.max())
    test_first_pos = eligible.index.get_loc(test_df.index.min())

    assert val_first_pos - train_last_pos >= 6
    assert test_first_pos - val_last_pos >= 6


def test_baseline_produces_valid_decisions() -> None:
    merged = _make_synthetic_market(260, seed=21)
    feats = build_features(merged, save_output=False)
    ready = feats[feats["warmup_complete"]]
    baseline = WeightedFiveFactorBaseline()
    preds = baseline.predict(ready)
    assert set(preds["baseline_decision"].unique()).issubset({"BUY", "SELL", "HOLD"})
    assert estimate_round_trip_cost_pct() > 0.002
