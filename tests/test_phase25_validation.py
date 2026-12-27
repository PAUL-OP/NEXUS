"""Unit tests for Phase 25 validation metrics & risk-controller invariants."""

import numpy as np

from experiments.phase25.run_phase25 import compute_transition_metrics
from src.v2_research.risk_controller import compute_dynamic_risk_adjustment


def test_transition_detection_metrics() -> None:
    y_prev = np.array([0, 0, 1, 1, 2])
    y_true = np.array([0, 1, 1, 2, 2])  # transitions at idx 1, 3
    y_pred = np.array([0, 1, 1, 1, 2])  # predicts transition at idx 1 only
    m = compute_transition_metrics(y_prev, y_true, y_pred)
    assert m["precision"] == 1.0
    assert m["recall"] == 0.5
    assert 0.6 < m["f1"] < 0.7


def test_sudden_vol_transition_and_cash_invariants() -> None:
    # Sudden jump to high volatility & wide PI must reduce exposure below 1.0
    adj = compute_dynamic_risk_adjustment(
        predicted_regime="high_volatility",
        interval_width_pct=12.0,
        baseline_width_pct=6.0,
        equity=100_000.0,
        available_cash=1_500.0,  # tight cash constraint
        entry_price=1300.0,
        atr=30.0,
    )
    assert adj.exposure_multiplier <= 1.0
    assert adj.exposure_multiplier < 0.5
    # Must never violate available cash (1 share @ 1300 fits, 2 shares do not)
    assert adj.suggested_quantity <= 1
