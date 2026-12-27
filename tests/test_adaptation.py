"""Automated tests for Phase 7 dual adaptive intelligence."""

from src.intelligence.performance_adapter import PerformanceAdapter
from src.intelligence.regime_adapter import adapt_for_regime


def test_regime_adaptation_increases_threshold_and_reduces_risk() -> None:
    bull = adapt_for_regime("bullish")
    side = adapt_for_regime("sideways")
    bear = adapt_for_regime("bearish")
    hvol = adapt_for_regime("high_volatility")

    assert bull.threshold_penalty == 0.0
    assert side.threshold_penalty > bull.threshold_penalty
    assert bear.threshold_penalty > bull.threshold_penalty
    assert hvol.threshold_penalty >= bear.threshold_penalty
    assert hvol.risk_multiplier < bull.risk_multiplier


def test_performance_adaptation_requires_min_trades_and_never_increases_risk() -> None:
    adapter = PerformanceAdapter()

    # Fewer than min_completed_trades -> inactive
    too_few = adapter.evaluate([-0.03] * (adapter.min_trades - 1), current_drawdown=0.05)
    assert not too_few.active
    assert too_few.threshold_penalty == 0.0
    assert too_few.risk_multiplier == 1.0

    # Poor recent performance -> penalty > 0 and risk_multiplier < 1.0
    poor = adapter.evaluate([-0.02] * 15, current_drawdown=0.06)
    assert poor.active
    assert poor.threshold_penalty > 0.0
    assert poor.risk_multiplier < 1.0

    # Strong recent performance -> never increases risk above 1.0
    strong = adapter.evaluate([0.03] * 20, current_drawdown=0.0)
    assert strong.active
    assert strong.threshold_penalty == 0.0
    assert strong.risk_multiplier == 1.0

    t_final = adapter.combine_thresholds(
        regime_penalty=adapt_for_regime("high_volatility").threshold_penalty,
        perf_penalty=poor.threshold_penalty,
    )
    assert adapter.min_threshold <= t_final <= adapter.max_threshold
