"""Conservative Adaptive Risk Controller (strictly bounded by existing production risk limits)."""

from dataclasses import dataclass
import math


REGIME_RISK_MULTIPLIERS = {
    "low_volatility": 1.00,
    "trending_up": 1.00,
    "high_volatility": 0.75,
    "trending_down": 0.70,
    "sideways": 0.65,
}


@dataclass(frozen=True)
class RiskAdjustment:
    """Output of the experimental NEXUS v2 dynamic risk controller."""

    exposure_multiplier: float  # Always in [0.0, 1.0] (never increases risk above 1.0!)
    suggested_quantity: int
    eligible: bool
    warning: str
    reason: str


def compute_dynamic_risk_adjustment(
    predicted_regime: str,
    interval_width_pct: float,
    baseline_width_pct: float,
    equity: float,
    available_cash: float,
    entry_price: float,
    atr: float,
    atr_multiplier: float = 2.5,
    risk_per_trade_pct: float = 0.005,
    max_exposure_pct: float = 0.95,
    current_drawdown: float = 0.0,
    daily_loss_breached: bool = False,
    risk_disabled: bool = False,
    use_regime: bool = True,
    use_uncertainty: bool = True,
) -> RiskAdjustment:
    """Compute conservative exposure multiplier and position size.

    Invariants (never violated):
    - Never exceeds risk_per_trade_pct (0.5%) of equity.
    - Never overrides daily_loss_breached, risk_disabled, or cash constraints.
    - Never scales multiplier above 1.0 due to high model confidence.
    """
    if risk_disabled:
        return RiskAdjustment(0.0, 0, False, "DRAWDOWN_LOCK", "Overall 8% drawdown lock active.")
    if daily_loss_breached:
        return RiskAdjustment(0.0, 0, False, "DAILY_LOSS_LOCK", "Daily 1.5% loss lock active.")
    if equity <= 0 or available_cash <= 0 or entry_price <= 0 or atr <= 0:
        return RiskAdjustment(0.0, 0, False, "INVALID_STATE", "Invalid capital, price, or ATR.")

    reg_mult = REGIME_RISK_MULTIPLIERS.get(predicted_regime, 0.70) if use_regime else 1.0

    # Uncertainty scaling: when predicted interval width exceeds historical median baseline, scale down
    if use_uncertainty and baseline_width_pct > 0 and interval_width_pct > 0:
        ratio = interval_width_pct / baseline_width_pct
        unc_mult = float(min(1.0, max(0.50, 1.0 / ratio))) if ratio > 1.0 else 1.0
    else:
        unc_mult = 1.0

    # Mild extra damping if drawdown > 4%
    dd_mult = 0.75 if current_drawdown >= 0.04 else 1.0

    # Hard cap at 1.0 (never increase risk!)
    final_mult = float(min(1.0, max(0.0, reg_mult * unc_mult * dd_mult)))

    risk_budget = equity * risk_per_trade_pct * final_mult
    stop_dist = atr_multiplier * atr
    risk_qty = math.floor(risk_budget / stop_dist) if stop_dist > 0 else 0
    aff_qty = math.floor((min(available_cash, equity * max_exposure_pct) * 0.995) / entry_price)
    qty = max(0, min(risk_qty, aff_qty))

    warning = "ELEVATED_UNCERTAINTY" if unc_mult < 0.85 else ("DEFENSIVE_REGIME" if reg_mult < 0.80 else "NORMAL")
    reason = (
        f"regime={predicted_regime} (x{reg_mult:.2f}), "
        f"PI_width={interval_width_pct:.2f}% vs base={baseline_width_pct:.2f}% (x{unc_mult:.2f}), "
        f"dd={current_drawdown:.2%} (x{dd_mult:.2f}) -> mult={final_mult:.2f}, qty={qty}"
    )
    return RiskAdjustment(
        exposure_multiplier=round(final_mult, 4),
        suggested_quantity=int(qty),
        eligible=(qty > 0),
        warning=warning,
        reason=reason,
    )
