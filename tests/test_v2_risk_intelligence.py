"""Unit tests for experimental NEXUS v2 Adaptive Risk Intelligence."""

import numpy as np

from src.v2_research.quantile_estimator import pinball_loss
from src.v2_research.risk_controller import compute_dynamic_risk_adjustment


def test_risk_controller_never_exceeds_budget_or_overrides_locks() -> None:
    # Daily loss lock blocks entry regardless of favorable regime/low width
    r_daily = compute_dynamic_risk_adjustment(
        predicted_regime="low_volatility",
        interval_width_pct=1.0,
        baseline_width_pct=5.0,
        equity=100_000.0,
        available_cash=100_000.0,
        entry_price=1300.0,
        atr=25.0,
        daily_loss_breached=True,
    )
    assert not r_daily.eligible
    assert r_daily.suggested_quantity == 0
    assert r_daily.exposure_multiplier == 0.0

    # Overall drawdown lock blocks entry
    r_dd = compute_dynamic_risk_adjustment(
        predicted_regime="low_volatility",
        interval_width_pct=1.0,
        baseline_width_pct=5.0,
        equity=91_000.0,
        available_cash=91_000.0,
        entry_price=1300.0,
        atr=25.0,
        risk_disabled=True,
    )
    assert not r_dd.eligible
    assert r_dd.suggested_quantity == 0

    # Never scales above 1.0 even when uncertainty is far below baseline
    r_low_unc = compute_dynamic_risk_adjustment(
        predicted_regime="low_volatility",
        interval_width_pct=1.0,
        baseline_width_pct=10.0,
        equity=100_000.0,
        available_cash=100_000.0,
        entry_price=1300.0,
        atr=25.0,
    )
    assert r_low_unc.exposure_multiplier <= 1.0

    # High uncertainty and defensive regime strictly reduce exposure multiplier & quantity
    r_def = compute_dynamic_risk_adjustment(
        predicted_regime="sideways",
        interval_width_pct=10.0,
        baseline_width_pct=5.0,
        equity=100_000.0,
        available_cash=100_000.0,
        entry_price=1300.0,
        atr=25.0,
    )
    assert r_def.exposure_multiplier < r_low_unc.exposure_multiplier
    assert r_def.suggested_quantity <= r_low_unc.suggested_quantity


def test_pinball_loss_zero_when_exact() -> None:
    y = np.array([-2.0, 0.0, 3.0])
    assert pinball_loss(y, y, 0.10) == 0.0
    assert pinball_loss(y, y, 0.50) == 0.0
    assert pinball_loss(y, y, 0.90) == 0.0
    assert pinball_loss(y, y + 1.0, 0.50) > 0.0
