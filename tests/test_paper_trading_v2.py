"""Unit tests for Phase 26 prospective paper-trading engine and safety audits."""

from pathlib import Path
import numpy as np

from src.v2_research.paper_trading import append_decision_log, audit_paper_order, evaluate_paper_decision


def test_paper_order_audit_enforces_hard_limits() -> None:
    # Exceeding 0.5% risk budget must fail audit
    bad_risk = audit_paper_order(
        quantity=20,
        entry_price=1300.0,
        atr=25.0,
        atr_multiplier=2.5,
        equity=100_000.0,
        available_cash=100_000.0,
        exposure_multiplier=1.0,
        daily_loss_breached=False,
        risk_disabled=False,
    )
    assert not bad_risk.passed
    assert any("RISK_BUDGET_EXCEEDED" in v for v in bad_risk.violations)

    # Exceeding 1.0x multiplier must fail audit
    bad_mult = audit_paper_order(
        quantity=1,
        entry_price=1300.0,
        atr=25.0,
        atr_multiplier=2.5,
        equity=100_000.0,
        available_cash=100_000.0,
        exposure_multiplier=1.25,
        daily_loss_breached=False,
        risk_disabled=False,
    )
    assert not bad_mult.passed
    assert any("MULTIPLIER_EXCEEDED" in v for v in bad_mult.violations)


def test_stale_and_nan_data_rejected_and_logged(tmp_path: Path) -> None:
    rec_stale = evaluate_paper_decision(
        symbol="RELIANCE.NS",
        market_date="2026-12-01",
        reference_date="2026-12-27",
        features_snapshot={"factor_trend": 0.2},
        entry_signal="BUY",
        entry_price=1300.0,
        atr=25.0,
        equity=100_000.0,
        available_cash=100_000.0,
        current_drawdown=0.0,
        daily_loss_breached=False,
        risk_disabled=False,
        q10_pct=-2.0,
        q50_pct=0.2,
        q90_pct=2.5,
        baseline_width_pct=6.5,
        predicted_regime_research_only="low_volatility",
    )
    assert rec_stale.final_action == "HOLD"
    assert rec_stale.data_status == "INVALID"
    assert "STALE_DATA" in rec_stale.rejection_reason

    rec_nan = evaluate_paper_decision(
        symbol="INFY.NS",
        market_date="2026-12-26",
        reference_date="2026-12-27",
        features_snapshot={"factor_trend": float("nan")},
        entry_signal="BUY",
        entry_price=1800.0,
        atr=30.0,
        equity=100_000.0,
        available_cash=100_000.0,
        current_drawdown=0.0,
        daily_loss_breached=False,
        risk_disabled=False,
        q10_pct=-2.0,
        q50_pct=0.2,
        q90_pct=2.5,
        baseline_width_pct=6.5,
        predicted_regime_research_only="high_volatility",
    )
    assert rec_nan.final_action == "HOLD"
    assert "NAN_OR_INVALID_FEATURES" in rec_nan.rejection_reason

    out = append_decision_log(rec_stale, tmp_path / "decisions.jsonl")
    assert out.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
