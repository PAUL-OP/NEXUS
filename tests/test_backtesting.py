"""Automated tests for Phase 9 event-driven backtesting engine."""

import numpy as np

from src.backtesting.engine import run_backtest
from src.features.feature_pipeline import build_features
from src.labels.target_generator import chronological_split_with_purge, generate_forward_labels
from src.models.ensemble import NexusEnsemble
from tests.test_features import _make_synthetic_market


def test_backtest_next_open_execution_costs_and_accounting() -> None:
    merged = _make_synthetic_market(320, seed=55)
    feats = build_features(merged, save_output=False)
    labeled = generate_forward_labels(feats)
    train_df, val_df, test_df = chronological_split_with_purge(labeled, purge_sessions=5)

    ens = NexusEnsemble().fit(train_df, val_df=val_df, calibrate=True)

    # Buy-and-hold benchmark
    bh = run_backtest(test_df, strategy_mode="buy_and_hold")
    assert len(bh.equity_curve) == len(test_df)
    assert bh.cost_breakdown["total"] > 0.0
    # Equity accounting check: cash + qty * close == equity (within rounding)
    expected_eq = bh.equity_curve["cash"] + bh.equity_curve["position_qty"] * bh.equity_curve["close"]
    np.testing.assert_allclose(bh.equity_curve["equity"], expected_eq, atol=0.50)

    # Full NEXUS backtest
    res = run_backtest(test_df, strategy_mode="full_nexus", ensemble=ens)
    assert len(res.equity_curve) == len(test_df)
    assert "sharpe_ratio" in res.metrics
    assert "max_drawdown_pct" in res.metrics
    expected_eq_nx = res.equity_curve["cash"] + res.equity_curve["position_qty"] * res.equity_curve["close"]
    np.testing.assert_allclose(res.equity_curve["equity"], expected_eq_nx, atol=0.50)


def test_label_maturity_date_prevents_overlap() -> None:
    merged = _make_synthetic_market(260, seed=42)
    feats = build_features(merged, save_output=False)
    labeled = generate_forward_labels(feats, horizon_sessions=5)
    assert "label_maturity_date" in labeled.columns
    valid = labeled[labeled["target"].notna()]
    assert (valid["label_maturity_date"] > valid.index).all()
    # Every valid label matures exactly 6 trading sessions after T (Open(T+6))
    sample_pos = 50
    sample_dt = labeled.index[sample_pos]
    expected_maturity = labeled.index[sample_pos + 6]
    assert labeled.loc[sample_dt, "label_maturity_date"] == expected_maturity
