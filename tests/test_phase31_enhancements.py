"""Phase 31 tests: decision gates, trade simulator breakeven/R:R/scenarios, and data reliability."""

import pandas as pd

from dashboard.decision_card import evaluate_decision_gates
from src.utils.data_status import assess_data_freshness, check_checkpoint_exists
from src.utils.helpers import load_yaml_config
from src.utils.trade_simulator import simulate_hypothetical_trade


def test_evaluate_decision_gates_rejects_and_accepts() -> None:
    model_cfg = load_yaml_config("config/model_config.yaml")

    # Rejected row (low prob, high entropy)
    row_reject = pd.Series(
        {
            "action": "HOLD",
            "prob_buy": 0.35,
            "prob_hold": 0.27,
            "prob_sell": 0.38,
            "disagreement": 0.02,
            "entropy": 0.990,
            "adaptive_threshold": 0.43,
            "risk_status": "ACTIVE",
        }
    )
    res_r = evaluate_decision_gates(row_reject, model_cfg)
    assert not res_r["confidence_ok"]
    assert not res_r["entropy_ok"]
    assert res_r["disagreement_ok"]
    assert res_r["risk_ok"]
    assert len(res_r["rejection_reasons"]) == 2

    # Accepted BUY row
    row_buy = pd.Series(
        {
            "action": "BUY",
            "prob_buy": 0.55,
            "prob_hold": 0.25,
            "prob_sell": 0.20,
            "disagreement": 0.03,
            "entropy": 0.85,
            "adaptive_threshold": 0.43,
            "risk_status": "ACTIVE",
        }
    )
    res_b = evaluate_decision_gates(row_buy, model_cfg)
    assert res_b["confidence_ok"] and res_b["entropy_ok"] and res_b["disagreement_ok"] and res_b["risk_ok"]
    assert res_b["rejection_reasons"] == []

    # Locked risk gate
    row_lock = row_reject.copy()
    row_lock["risk_status"] = "DAILY_LOCK"
    res_l = evaluate_decision_gates(row_lock, model_cfg)
    assert not res_l["risk_ok"]
    assert any("Risk gate locked" in r for r in res_l["rejection_reasons"])


def test_simulator_breakeven_rr_and_scenarios() -> None:
    plan = simulate_hypothetical_trade(
        capital_inr=100_000.0,
        entry_price=1300.0,
        atr=25.0,
        stop_multiplier=2.0,
        risk_pct=0.005,
        target_price=1400.0,
    )
    assert plan.valid
    assert plan.risk_reward_ratio == 2.0  # (1400 - 1300) / (1300 - 1250)
    assert plan.breakeven_exit_price > plan.entry_price
    assert len(plan.scenarios) == 3

    stop_s, be_s, tgt_s = plan.scenarios
    assert stop_s.label == "Stop-Loss" and stop_s.net_pnl_inr < -500.0
    assert be_s.label == "Breakeven (after costs)" and abs(be_s.net_pnl_inr) < 0.20
    assert tgt_s.label == "Target Exit" and tgt_s.net_pnl_inr == plan.estimated_net_pnl_inr
    # No double-counting check
    assert tgt_s.net_pnl_inr == round(tgt_s.gross_pnl_inr - tgt_s.total_round_trip_cost_inr, 2)


def test_data_freshness_and_checkpoint_checks(tmp_path) -> None:
    empty_status = assess_data_freshness(pd.DataFrame(), "OFFLINE")
    assert not empty_status.available
    assert "UNAVAILABLE" in empty_status.source_label
    assert empty_status.is_stale

    idx = pd.to_datetime(["2026-01-01", "2026-01-02"])
    df = pd.DataFrame(
        {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, None]},
        index=idx,
    )
    stale_status = assess_data_freshness(df, "CACHED", reference_date=pd.Timestamp("2026-02-01"), stale_after_days=10)
    assert stale_status.available
    assert stale_status.is_stale
    assert stale_status.missing_cells == 1
    assert "missing OHLCV" in stale_status.warning

    ok_empty, _ = check_checkpoint_exists([])
    assert not ok_empty

    ok_missing, msg_missing = check_checkpoint_exists([{"version": "v_test", "checkpoint_path": str(tmp_path / "nope.joblib")}])
    assert not ok_missing
    assert "missing" in msg_missing.lower()

    fake_ckpt = tmp_path / "model.joblib"
    fake_ckpt.write_bytes(b"ok")
    ok_found, _ = check_checkpoint_exists([{"version": "v_test", "checkpoint_path": str(fake_ckpt)}])
    assert ok_found
