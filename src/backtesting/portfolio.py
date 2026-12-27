"""Portfolio accounting, open position state, and closed trade records."""

from dataclasses import dataclass, field
from typing import Optional

from src.backtesting.costs import CostBreakdown


@dataclass
class OpenPosition:
    """Currently open long equity position."""

    entry_date: str
    entry_price: float
    quantity: int
    stop_price: float
    highest_since_entry: float
    entry_cost: float
    holding_sessions: int = 0


@dataclass(frozen=True)
class TradeRecord:
    """Completed round-trip simulated trade."""

    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    quantity: int
    gross_pnl: float
    total_costs: float
    net_pnl: float
    net_return_pct: float
    holding_sessions: int
    exit_reason: str


@dataclass
class Portfolio:
    """Tracks cash, open position, closed trades, daily equity, and cost breakdown."""

    initial_capital: float
    cash: float = field(init=False)
    position: Optional[OpenPosition] = None
    trades: list[TradeRecord] = field(default_factory=list)
    equity_history: list[dict] = field(default_factory=list)
    cost_totals: dict[str, float] = field(
        default_factory=lambda: {
            "brokerage": 0.0,
            "stt": 0.0,
            "exchange_txn": 0.0,
            "sebi_charges": 0.0,
            "gst": 0.0,
            "stamp_duty": 0.0,
            "slippage": 0.0,
            "total": 0.0,
        }
    )

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)

    def record_costs(self, cb: CostBreakdown) -> None:
        """Accumulate detailed cost breakdown."""
        self.cost_totals["brokerage"] += cb.brokerage
        self.cost_totals["stt"] += cb.stt
        self.cost_totals["exchange_txn"] += cb.exchange_txn
        self.cost_totals["sebi_charges"] += cb.sebi_charges
        self.cost_totals["gst"] += cb.gst
        self.cost_totals["stamp_duty"] += cb.stamp_duty
        self.cost_totals["slippage"] += cb.slippage
        self.cost_totals["total"] += cb.total_cost_with_slippage

    def current_equity(self, mark_price: float) -> float:
        """Return total portfolio equity at mark_price."""
        pos_val = self.position.quantity * mark_price if self.position else 0.0
        return float(self.cash + pos_val)
