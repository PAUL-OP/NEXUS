"""Unit tests for Phase 29 Trade Simulator and Terminal validation."""

from src.utils.trade_simulator import simulate_hypothetical_trade


def test_trade_simulator_sizing_stop_and_costs() -> None:
    plan = simulate_hypothetical_trade(
        capital_inr=100_000.0,
        entry_price=1300.0,
        atr=25.0,
        stop_multiplier=2.0,
        risk_pct=0.005,
        target_price=1350.0,
    )
    assert plan.valid
    assert plan.stop_loss == 1250.0
    assert plan.quantity == 10  # floor(500 / 50)
    assert plan.max_planned_risk_inr <= 500.0
    assert plan.total_round_trip_cost_inr > 0.0
    assert plan.estimated_net_pnl_inr == round(plan.estimated_gross_pnl_inr - plan.total_round_trip_cost_inr, 2)


def test_trade_simulator_rejects_invalid_and_excess_risk() -> None:
    bad_input = simulate_hypothetical_trade(capital_inr=-100.0, entry_price=1300.0, atr=25.0)
    assert not bad_input.valid

    bad_risk = simulate_hypothetical_trade(
        capital_inr=100_000.0, entry_price=1300.0, atr=25.0, risk_pct=0.02
    )
    assert not bad_risk.valid
    assert "exceeds allowed production ceiling" in bad_risk.error
