"""NSE equity delivery transaction cost and slippage model."""

from dataclasses import dataclass
from typing import Any

from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed breakdown of simulated NSE delivery execution costs."""

    gross_value: float
    brokerage: float
    stt: float
    exchange_txn: float
    sebi_charges: float
    gst: float
    stamp_duty: float
    slippage: float

    @property
    def total_charges(self) -> float:
        """Total statutory + brokerage charges excluding slippage."""
        return (
            self.brokerage
            + self.stt
            + self.exchange_txn
            + self.sebi_charges
            + self.gst
            + self.stamp_duty
        )

    @property
    def total_cost_with_slippage(self) -> float:
        """Total friction including slippage."""
        return self.total_charges + self.slippage


def compute_nse_delivery_cost(
    trade_value: float,
    side: str,
    cost_cfg: dict[str, Any] | None = None,
) -> CostBreakdown:
    """Compute NSE equity delivery charges + slippage for a BUY or SELL order."""
    if cost_cfg is None:
        cost_cfg = load_yaml_config("config/risk_config.yaml")["costs"]

    val = max(0.0, float(trade_value))
    side_upper = side.upper()

    brokerage = min(val * float(cost_cfg["brokerage_pct"]), float(cost_cfg["brokerage_max_per_order"]))
    stt = val * float(cost_cfg["stt_pct"])
    exchange_txn = val * float(cost_cfg["exchange_txn_pct"])
    sebi_charges = val * float(cost_cfg["sebi_charges_pct"])
    gst = (brokerage + exchange_txn + sebi_charges) * float(cost_cfg["gst_pct"])
    stamp_duty = val * float(cost_cfg["stamp_duty_buy_pct"]) if side_upper == "BUY" else 0.0
    slippage = val * (float(cost_cfg["slippage_bps"]) / 10000.0)

    return CostBreakdown(
        gross_value=val,
        brokerage=brokerage,
        stt=stt,
        exchange_txn=exchange_txn,
        sebi_charges=sebi_charges,
        gst=gst,
        stamp_duty=stamp_duty,
        slippage=slippage,
    )


def estimate_round_trip_cost_pct(
    reference_notional: float = 100000.0,
    cost_cfg: dict[str, Any] | None = None,
) -> float:
    """Estimate round-trip (BUY + SELL) percentage cost including slippage."""
    if cost_cfg is None:
        cost_cfg = load_yaml_config("config/risk_config.yaml")["costs"]
    buy_cost = compute_nse_delivery_cost(reference_notional, "BUY", cost_cfg)
    sell_cost = compute_nse_delivery_cost(reference_notional, "SELL", cost_cfg)
    return (buy_cost.total_cost_with_slippage + sell_cost.total_cost_with_slippage) / reference_notional
