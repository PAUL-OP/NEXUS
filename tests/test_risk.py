"""Automated tests for Phase 8 risk management and trading decision engine."""

from src.intelligence.decision_engine import make_trading_decision
from src.intelligence.performance_adapter import PerformanceAdapter
from src.intelligence.regime_adapter import adapt_for_regime
from src.risk.position_sizing import calculate_position_size
from src.risk.risk_monitor import RiskMonitor
from src.risk.stop_loss import check_stop_trigger, compute_initial_stop, update_trailing_stop


def test_position_sizing_respects_risk_and_capital_limits() -> None:
    res = calculate_position_size(
        equity=100_000.0,
        available_cash=100_000.0,
        entry_price=2500.0,
        atr=25.0,
        risk_multiplier=1.0,
    )
    # Risk budget = 500, stop distance = 50 -> risk_qty = 10; affordable = 37
    assert res["quantity"] == 10

    # Tight cash constrains quantity below risk_qty
    tight = calculate_position_size(
        equity=100_000.0,
        available_cash=10_000.0,
        entry_price=2500.0,
        atr=25.0,
        risk_multiplier=1.0,
    )
    assert tight["quantity"] <= 3


def test_stop_loss_trailing_and_gap_down() -> None:
    init_stop = compute_initial_stop(entry_price=1000.0, atr=20.0, atr_multiplier=2.0)
    assert init_stop == 960.0

    raised = update_trailing_stop(init_stop, highest_since_entry=1050.0, atr=20.0)
    assert raised == 1010.0

    # Never moves downward
    not_lowered = update_trailing_stop(raised, highest_since_entry=1020.0, atr=20.0)
    assert not_lowered == 1010.0

    # Gap-down open executes at Open
    gap = check_stop_trigger(open_price=990.0, low_price=980.0, stop_price=1010.0)
    assert gap == (990.0, "stop_gap_down")

    # Intraday low executes at stop_price
    intra = check_stop_trigger(open_price=1020.0, low_price=1005.0, stop_price=1010.0)
    assert intra == (1010.0, "stop_intraday")


def test_risk_monitor_daily_and_drawdown_locks() -> None:
    rm = RiskMonitor(initial_capital=100_000.0, daily_loss_limit_pct=0.015, max_drawdown_limit_pct=0.08)
    s1 = rm.update(98_000.0, "2025-01-10")  # 2% daily loss
    assert s1["daily_loss_breached"]
    assert not s1["can_open_new_position"]

    # Next session resets daily lock
    rm.start_new_session(98_000.0)
    s2 = rm.update(98_000.0, "2025-01-11")
    assert not s2["daily_loss_breached"]
    assert s2["can_open_new_position"]

    # 8% overall drawdown locks permanently
    s3 = rm.update(91_500.0, "2025-01-12")
    assert s3["risk_disabled"]
    assert not s3["can_open_new_position"]
    rm.start_new_session(91_500.0)
    assert rm.risk_disabled


def test_sell_while_flat_does_not_short() -> None:
    reg = adapt_for_regime("bullish")
    perf = PerformanceAdapter().evaluate([], 0.0)
    dec = make_trading_decision(
        factor_scores={"trend": -0.5, "momentum": -0.4, "volatility": 0.2, "volume_pressure": -0.3, "market_regime": 0.1},
        prob_sell=0.80,
        prob_hold=0.10,
        prob_buy=0.10,
        disagreement=0.02,
        regime_adaptation=reg,
        perf_adaptation=perf,
        adaptive_threshold=0.55,
        has_open_position=False,
        holding_sessions=0,
        max_holding_sessions=15,
        equity=100_000.0,
        available_cash=100_000.0,
        reference_price=2500.0,
        atr=25.0,
        can_open_new_position=True,
        risk_disabled=False,
        daily_loss_breached=False,
    )
    assert dec.action == "HOLD"
    assert dec.quantity == 0
