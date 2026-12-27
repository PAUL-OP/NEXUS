"""Volatility-aware position sizing respecting risk budget and exposure limits."""

import math
from typing import Any

from src.backtesting.costs import compute_nse_delivery_cost
from src.utils.helpers import load_yaml_config


def calculate_position_size(
    equity: float,
    available_cash: float,
    entry_price: float,
    atr: float,
    risk_multiplier: float = 1.0,
    risk_cfg: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Calculate whole-share quantity bounded by risk budget, ATR stop distance, and max exposure."""
    cfg = risk_cfg if risk_cfg is not None else load_yaml_config("config/risk_config.yaml")
    ps_cfg = cfg["position_sizing"]
    cap_cfg = cfg["capital"]
    cost_cfg = cfg["costs"]

    if equity <= 0 or available_cash <= 0 or entry_price <= 0 or atr <= 0 or risk_multiplier <= 0:
        return {"quantity": 0, "risk_budget": 0.0, "stop_distance": 0.0}

    risk_pct = float(ps_cfg.get("risk_per_trade_pct", 0.005))
    atr_mult = float(ps_cfg.get("atr_stop_multiplier", 2.0))
    max_exp = float(cap_cfg.get("max_exposure_pct", 0.95))

    risk_budget = equity * risk_pct * float(risk_multiplier)
    stop_distance = atr_mult * atr
    if stop_distance <= 0:
        return {"quantity": 0, "risk_budget": risk_budget, "stop_distance": 0.0}

    risk_qty = math.floor(risk_budget / stop_distance)
    max_notional = min(available_cash, equity * max_exp)
    # Reserve ~0.5% buffer for entry transaction costs + slippage so cash stays non-negative
    affordable_qty = math.floor((max_notional * 0.995) / entry_price)

    qty = max(0, min(risk_qty, affordable_qty))
    while qty > 0:
        notional = qty * entry_price
        entry_cost = compute_nse_delivery_cost(notional, "BUY", cost_cfg).total_cost_with_slippage
        if notional + entry_cost <= available_cash:
            break
        qty -= 1

    return {
        "quantity": int(qty),
        "risk_budget": round(float(risk_budget), 2),
        "stop_distance": round(float(stop_distance), 4),
    }
