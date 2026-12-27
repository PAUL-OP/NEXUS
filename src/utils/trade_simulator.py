"""Hypothetical trade calculator reusing production sizing, stop-loss, and NSE cost logic."""

from dataclasses import dataclass
from typing import Any

from src.backtesting.costs import compute_nse_delivery_cost
from src.risk.position_sizing import calculate_position_size
from src.risk.stop_loss import compute_initial_stop
from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class SimulatedTradePlan:
    """Result of a hypothetical trade simulation (never places orders)."""

    valid: bool
    error: str
    quantity: int
    entry_price: float
    stop_loss: float
    max_planned_risk_inr: float
    capital_required_inr: float
    entry_cost_inr: float
    exit_cost_at_target_inr: float
    total_round_trip_cost_inr: float
    target_price: float
    estimated_gross_pnl_inr: float
    estimated_net_pnl_inr: float


def simulate_hypothetical_trade(
    capital_inr: float,
    entry_price: float,
    atr: float,
    stop_multiplier: float = 2.0,
    risk_pct: float = 0.005,
    target_price: float | None = None,
    risk_cfg: dict[str, Any] | None = None,
) -> SimulatedTradePlan:
    """Calculate stop-loss, whole-share size, NSE delivery costs, and scenario net PnL.

    Hard restriction: risk_pct cannot exceed production max (0.5%) in the simulator.
    """
    cfg = risk_cfg if risk_cfg is not None else load_yaml_config("config/risk_config.yaml")
    max_allowed_risk = float(cfg["position_sizing"]["risk_per_trade_pct"])

    if capital_inr <= 0 or entry_price <= 0 or atr <= 0 or stop_multiplier <= 0:
        return SimulatedTradePlan(
            False, "Capital, entry price, ATR, and stop multiplier must all be positive.",
            0, entry_price, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, target_price or 0.0, 0.0, 0.0,
        )
    if risk_pct <= 0 or risk_pct > max_allowed_risk + 1e-9:
        return SimulatedTradePlan(
            False,
            f"Risk budget {risk_pct:.2%} exceeds allowed production ceiling ({max_allowed_risk:.2%}).",
            0, entry_price, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, target_price or 0.0, 0.0, 0.0,
        )

    custom_cfg = {
        "capital": {"initial_capital_inr": capital_inr, "max_exposure_pct": cfg["capital"]["max_exposure_pct"]},
        "position_sizing": {
            "risk_per_trade_pct": risk_pct,
            "atr_stop_multiplier": stop_multiplier,
        },
        "costs": cfg["costs"],
    }
    sizing = calculate_position_size(
        equity=capital_inr,
        available_cash=capital_inr,
        entry_price=entry_price,
        atr=atr,
        risk_multiplier=1.0,
        risk_cfg=custom_cfg,
    )
    qty = int(sizing["quantity"])
    stop_px = compute_initial_stop(entry_price, atr, stop_multiplier)
    exit_px = float(target_price) if target_price is not None and target_price > 0 else float(entry_price)

    notional_entry = qty * entry_price
    notional_exit = qty * exit_px
    cb_entry = compute_nse_delivery_cost(notional_entry, "BUY", cfg["costs"]) if qty > 0 else None
    cb_exit = compute_nse_delivery_cost(notional_exit, "SELL", cfg["costs"]) if qty > 0 else None

    entry_cost = cb_entry.total_cost_with_slippage if cb_entry else 0.0
    exit_cost = cb_exit.total_cost_with_slippage if cb_exit else 0.0
    total_cost = entry_cost + exit_cost
    gross_pnl = (exit_px - entry_price) * qty
    net_pnl = gross_pnl - total_cost

    return SimulatedTradePlan(
        valid=True,
        error="",
        quantity=qty,
        entry_price=round(entry_price, 2),
        stop_loss=round(stop_px, 2),
        max_planned_risk_inr=round(qty * (entry_price - stop_px), 2),
        capital_required_inr=round(notional_entry + entry_cost, 2),
        entry_cost_inr=round(entry_cost, 2),
        exit_cost_at_target_inr=round(exit_cost, 2),
        total_round_trip_cost_inr=round(total_cost, 2),
        target_price=round(exit_px, 2),
        estimated_gross_pnl_inr=round(gross_pnl, 2),
        estimated_net_pnl_inr=round(net_pnl, 2),
    )
