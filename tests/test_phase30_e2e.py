"""Phase 30 end-to-end validation & edge-case tests for Trade Simulator & Stock Terminal."""

import pandas as pd
import pytest

from dashboard.stock_terminal import UNIVERSE, _load_stock_data
from src.backtesting.costs import compute_nse_delivery_cost
from src.utils.helpers import load_yaml_config
from src.utils.trade_simulator import simulate_hypothetical_trade


def test_simulator_profit_loss_breakeven_no_double_count() -> None:
    cost_cfg = load_yaml_config("config/risk_config.yaml")["costs"]

    # 1. Breakeven price -> gross PnL == 0, net PnL == -total_rt_cost
    be = simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 2.0, 0.005, target_price=1300.0)
    assert be.valid
    assert be.estimated_gross_pnl_inr == 0.0
    cb_in = compute_nse_delivery_cost(be.quantity * 1300.0, "BUY", cost_cfg)
    cb_out = compute_nse_delivery_cost(be.quantity * 1300.0, "SELL", cost_cfg)
    expected_cost = round(cb_in.total_cost_with_slippage + cb_out.total_cost_with_slippage, 2)
    assert be.total_round_trip_cost_inr == expected_cost
    assert be.estimated_net_pnl_inr == round(-expected_cost, 2)

    # 2. Profitable scenario
    win = simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 2.0, 0.005, target_price=1400.0)
    assert win.valid
    assert win.estimated_gross_pnl_inr == 1000.0  # 10 shares * 100
    assert win.estimated_net_pnl_inr < win.estimated_gross_pnl_inr

    # 3. Losing scenario (stop-loss hit)
    loss = simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 2.0, 0.005, target_price=1250.0)
    assert loss.valid
    assert loss.estimated_gross_pnl_inr == -500.0
    assert loss.estimated_net_pnl_inr < -500.0


def test_simulator_zero_quantity_and_invalid_inputs() -> None:
    # Entry price higher than capital -> 0 shares, still valid & non-negative costs
    tiny = simulate_hypothetical_trade(1000.0, 5000.0, 50.0, 2.0, 0.005, target_price=5200.0)
    assert tiny.valid
    assert tiny.quantity == 0
    assert tiny.total_round_trip_cost_inr == 0.0
    assert tiny.estimated_net_pnl_inr == 0.0

    # Zero/negative stop multiplier or ATR rejected
    assert not simulate_hypothetical_trade(100_000.0, 1300.0, 0.0, 2.0, 0.005).valid
    assert not simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 0.0, 0.005).valid
    assert not simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 2.0, 0.0).valid
    assert not simulate_hypothetical_trade(100_000.0, 1300.0, 25.0, 2.0, 0.006).valid


def test_stock_terminal_universe_and_honest_statuses() -> None:
    assert UNIVERSE == ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS", "ICICIBANK.NS"]
    rel_df = pd.read_csv("data/processed/features.csv", index_col="Date", parse_dates=True)

    df_rel, badge_rel = _load_stock_data("RELIANCE.NS", rel_df)
    assert not df_rel.empty
    assert "PROCESSED" in badge_rel

    # Other stocks load from local research/cache if present, or cleanly report UNAVAILABLE
    for sym in UNIVERSE[1:]:
        df_s, badge_s = _load_stock_data(sym, rel_df)
        if df_s.empty:
            assert "UNAVAILABLE" in badge_s
        else:
            assert ("CACHED" in badge_s) or ("RESEARCH" in badge_s)
            assert {"Open", "High", "Low", "Close"}.issubset(df_s.columns)

    # Unknown symbol never fabricates data
    df_bad, badge_bad = _load_stock_data("NONEXISTENT.NS", rel_df)
    assert df_bad.empty
    assert "UNAVAILABLE" in badge_bad
