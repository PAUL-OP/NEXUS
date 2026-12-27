"""Hypothetical trade calculator reusing production sizing, stop-loss, and NSE cost logic."""

from dataclasses import dataclass
from typing import Any

from src.backtesting.costs import compute_nse_delivery_cost
from src.risk.position_sizing import calculate_position_size
from src.risk.stop_loss import compute_initial_stop
from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class TradeScenarioOutcome:
    """Hypothetical outcome at a single exit price (costs deducted once)."""

    label: str
    exit_price: float
    gross_pnl_inr: float
    exit_cost_inr: float
    total_round_trip_cost_inr: float
    net_pnl_inr: float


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
    breakeven_exit_price: float = 0.0
    risk_reward_ratio: float = 0.0
    scenarios: tuple[TradeScenarioOutcome, ...] = ()


def _find_breakeven_exit_price(
    entry_price: float,
    quantity: int,
    entry_cost: float,
    cost_cfg: dict[str, Any],
) -> float:
    """Find the exit price where net PnL is zero after NSE delivery costs and slippage."""
    if quantity <= 0:
        return round(entry_price, 2)

    def net_at(px: float) -> float:
        exit_cost = compute_nse_delivery_cost(quantity * px, "SELL", cost_cfg).total_cost_with_slippage
        return (px - entry_price) * quantity - entry_cost - exit_cost

    lo = entry_price
    hi = entry_price * 1.05
    while net_at(hi) < 0 and hi < entry_price * 2.0:
        hi *= 1.05

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if net_at(mid) < 0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 2)


def simulate_hypothetical_trade(
    capital_inr: float,
    entry_price: float,
    atr: float,
    stop_multiplier: float = 2.0,
    risk_pct: float = 0.005,
    target_price: float | None = None,
    risk_cfg: dict[str, Any] | None = None,
) -> SimulatedTradePlan:
    """Calculate stop-loss, whole-share size, NSE delivery costs, breakeven, R/R, and scenarios.

    Hard restriction: risk_pct cannot exceed production max (0.5%) in the simulator.
    Unslipped entry/exit prices are used so slippage inside total_cost_with_slippage is counted once.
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
    cb_entry = compute_nse_delivery_cost(notional_entry, "BUY", cfg["costs"]) if qty > 0 else None
    entry_cost = cb_entry.total_cost_with_slippage if cb_entry else 0.0

    def _build_scenario(label: str, px: float) -> TradeScenarioOutcome:
        exit_cost = (
            compute_nse_delivery_cost(qty * px, "SELL", cfg["costs"]).total_cost_with_slippage
            if qty > 0
            else 0.0
        )
        rt_cost = entry_cost + exit_cost
        gross = (px - entry_price) * qty
        net = gross - rt_cost
        return TradeScenarioOutcome(
            label=label,
            exit_price=round(px, 2),
            gross_pnl_inr=round(gross, 2),
            exit_cost_inr=round(exit_cost, 2),
            total_round_trip_cost_inr=round(rt_cost, 2),
            net_pnl_inr=round(net, 2),
        )

    breakeven_px = _find_breakeven_exit_price(entry_price, qty, entry_cost, cfg["costs"])
    target_scen = _build_scenario("Target Exit", exit_px)
    stop_scen = _build_scenario("Stop-Loss", stop_px)
    be_scen = _build_scenario("Breakeven (after costs)", breakeven_px)

    risk_per_share = entry_price - stop_px
    reward_per_share = exit_px - entry_price
    rr_ratio = (reward_per_share / risk_per_share) if risk_per_share > 0 and reward_per_share > 0 else 0.0

    return SimulatedTradePlan(
        valid=True,
        error="",
        quantity=qty,
        entry_price=round(entry_price, 2),
        stop_loss=round(stop_px, 2),
        max_planned_risk_inr=round(qty * risk_per_share, 2),
        capital_required_inr=round(notional_entry + entry_cost, 2),
        entry_cost_inr=round(entry_cost, 2),
        exit_cost_at_target_inr=target_scen.exit_cost_inr,
        total_round_trip_cost_inr=target_scen.total_round_trip_cost_inr,
        target_price=round(exit_px, 2),
        estimated_gross_pnl_inr=target_scen.gross_pnl_inr,
        estimated_net_pnl_inr=target_scen.net_pnl_inr,
        breakeven_exit_price=breakeven_px,
        risk_reward_ratio=round(rr_ratio, 2),
        scenarios=(stop_scen, be_scen, target_scen),
    )
