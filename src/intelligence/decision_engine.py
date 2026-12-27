"""Central trading decision engine combining factors, ensemble, uncertainty, adaptation, and risk."""

from dataclasses import dataclass
from typing import Any

from src.intelligence.performance_adapter import PerformanceAdaptation
from src.intelligence.regime_adapter import RegimeAdaptation
from src.intelligence.uncertainty import UncertaintyReport, evaluate_uncertainty
from src.risk.position_sizing import calculate_position_size
from src.risk.stop_loss import compute_initial_stop


@dataclass(frozen=True)
class TradingDecision:
    """Complete, explainable trading decision for a single session."""

    action: str  # BUY, SELL, HOLD
    confidence: float
    quantity: int
    stop_loss: float
    adaptive_threshold: float
    risk_status: str
    reasoning: str
    uncertainty: UncertaintyReport
    regime_adaptation: RegimeAdaptation
    performance_adaptation: PerformanceAdaptation


def make_trading_decision(
    factor_scores: dict[str, float],
    prob_sell: float,
    prob_hold: float,
    prob_buy: float,
    disagreement: float,
    regime_adaptation: RegimeAdaptation,
    perf_adaptation: PerformanceAdaptation,
    adaptive_threshold: float,
    has_open_position: bool,
    holding_sessions: int,
    max_holding_sessions: int,
    equity: float,
    available_cash: float,
    reference_price: float,
    atr: float,
    can_open_new_position: bool,
    risk_disabled: bool,
    daily_loss_breached: bool,
    uncertainty_cfg: dict[str, Any] | None = None,
    risk_cfg: dict[str, Any] | None = None,
) -> TradingDecision:
    """Determine BUY / SELL / HOLD with full explanation and risk enforcement."""
    unc = evaluate_uncertainty(
        prob_sell=prob_sell,
        prob_hold=prob_hold,
        prob_buy=prob_buy,
        disagreement=disagreement,
        adaptive_threshold=adaptive_threshold,
        uncertainty_cfg=uncertainty_cfg,
    )

    combined_risk_mult = regime_adaptation.risk_multiplier * perf_adaptation.risk_multiplier

    if risk_disabled:
        risk_status = "RISK_DISABLED (Max Drawdown Breached)"
    elif daily_loss_breached:
        risk_status = "DAILY_LOSS_LOCKED"
    else:
        risk_status = "ACTIVE"

    factor_summary = ", ".join(f"{k}={v:+.2f}" for k, v in factor_scores.items())

    # 1. Manage open position exits first
    if has_open_position:
        if risk_disabled or daily_loss_breached:
            return TradingDecision(
                action="SELL",
                confidence=unc.max_prob,
                quantity=0,
                stop_loss=0.0,
                adaptive_threshold=adaptive_threshold,
                risk_status=risk_status,
                reasoning=f"Risk control exit ({risk_status}). Factors: {factor_summary}.",
                uncertainty=unc,
                regime_adaptation=regime_adaptation,
                performance_adaptation=perf_adaptation,
            )

        if holding_sessions >= max_holding_sessions:
            return TradingDecision(
                action="SELL",
                confidence=unc.max_prob,
                quantity=0,
                stop_loss=0.0,
                adaptive_threshold=adaptive_threshold,
                risk_status=risk_status,
                reasoning=(
                    f"Maximum holding period ({max_holding_sessions} sessions) reached. "
                    f"Factors: {factor_summary}."
                ),
                uncertainty=unc,
                regime_adaptation=regime_adaptation,
                performance_adaptation=perf_adaptation,
            )

        if unc.passes_gates and unc.predicted_action == "SELL":
            return TradingDecision(
                action="SELL",
                confidence=unc.prob_sell,
                quantity=0,
                stop_loss=0.0,
                adaptive_threshold=adaptive_threshold,
                risk_status=risk_status,
                reasoning=(
                    f"SELL signal passed uncertainty gates (P_sell={unc.prob_sell:.3f} >= "
                    f"{adaptive_threshold:.3f}). {regime_adaptation.reason}. Factors: {factor_summary}."
                ),
                uncertainty=unc,
                regime_adaptation=regime_adaptation,
                performance_adaptation=perf_adaptation,
            )

        return TradingDecision(
            action="HOLD",
            confidence=unc.max_prob,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning=(
                f"Maintain open position; no exit trigger or gate failed "
                f"({'; '.join(unc.rejection_reasons) if unc.rejection_reasons else unc.predicted_action})."
            ),
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    # 2. Flat (in cash): evaluate new BUY entry
    if not can_open_new_position:
        return TradingDecision(
            action="HOLD",
            confidence=unc.max_prob,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning=f"New entries blocked by risk monitor ({risk_status}).",
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    if not unc.passes_gates:
        return TradingDecision(
            action="HOLD",
            confidence=unc.max_prob,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning=f"HOLD due to uncertainty/confidence gate: {'; '.join(unc.rejection_reasons)}.",
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    if unc.predicted_action == "SELL":
        return TradingDecision(
            action="HOLD",
            confidence=unc.prob_sell,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning="SELL prediction while flat -> remain in cash (long-only strategy).",
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    if unc.predicted_action == "HOLD":
        return TradingDecision(
            action="HOLD",
            confidence=unc.prob_hold,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning=f"Model predicts HOLD (P_hold={unc.prob_hold:.3f}). Factors: {factor_summary}.",
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    # Predicted BUY and all gates passed -> size position
    sizing = calculate_position_size(
        equity=equity,
        available_cash=available_cash,
        entry_price=reference_price,
        atr=atr,
        risk_multiplier=combined_risk_mult,
        risk_cfg=risk_cfg,
    )
    qty = int(sizing["quantity"])
    if qty <= 0:
        return TradingDecision(
            action="HOLD",
            confidence=unc.prob_buy,
            quantity=0,
            stop_loss=0.0,
            adaptive_threshold=adaptive_threshold,
            risk_status=risk_status,
            reasoning="BUY signal rejected: computed position size is 0 shares under capital/risk limits.",
            uncertainty=unc,
            regime_adaptation=regime_adaptation,
            performance_adaptation=perf_adaptation,
        )

    stop_px = compute_initial_stop(reference_price, atr)
    return TradingDecision(
        action="BUY",
        confidence=unc.prob_buy,
        quantity=qty,
        stop_loss=round(stop_px, 2),
        adaptive_threshold=adaptive_threshold,
        risk_status=risk_status,
        reasoning=(
            f"BUY {qty} shares (P_buy={unc.prob_buy:.3f} >= {adaptive_threshold:.3f}, "
            f"disagreement={unc.disagreement:.3f}, entropy={unc.normalized_entropy:.3f}). "
            f"{regime_adaptation.reason}. {perf_adaptation.reason} Factors: {factor_summary}."
        ),
        uncertainty=unc,
        regime_adaptation=regime_adaptation,
        performance_adaptation=perf_adaptation,
    )
