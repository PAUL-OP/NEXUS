"""Daily loss limit and overall maximum drawdown risk monitor."""

from dataclasses import dataclass, field
from typing import Any

from src.utils.helpers import load_yaml_config


@dataclass
class RiskMonitor:
    """Tracks equity peak, daily loss limit (1.5%), and overall drawdown lock (8%)."""

    initial_capital: float
    daily_loss_limit_pct: float = 0.015
    max_drawdown_limit_pct: float = 0.08
    peak_equity: float = field(init=False)
    start_of_day_equity: float = field(init=False)
    daily_loss_breached: bool = False
    risk_disabled: bool = False
    daily_loss_breaches: int = 0
    drawdown_breaches: int = 0
    breach_log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.peak_equity = float(self.initial_capital)
        self.start_of_day_equity = float(self.initial_capital)

    @classmethod
    def from_config(cls, risk_cfg: dict[str, Any] | None = None) -> "RiskMonitor":
        cfg = risk_cfg if risk_cfg is not None else load_yaml_config("config/risk_config.yaml")
        return cls(
            initial_capital=float(cfg["capital"]["initial_capital_inr"]),
            daily_loss_limit_pct=float(cfg["limits"]["daily_loss_limit_pct"]),
            max_drawdown_limit_pct=float(cfg["limits"]["max_drawdown_limit_pct"]),
        )

    def start_new_session(self, current_equity: float) -> None:
        """Reset daily loss flag at session start; overall drawdown lock persists."""
        self.start_of_day_equity = float(current_equity)
        self.daily_loss_breached = False
        if current_equity > self.peak_equity:
            self.peak_equity = float(current_equity)

    def update(self, current_equity: float, date_str: str = "") -> dict[str, Any]:
        """Update peak equity and check daily loss and overall drawdown limits."""
        eq = float(current_equity)
        if eq > self.peak_equity:
            self.peak_equity = eq

        daily_loss = (
            (self.start_of_day_equity - eq) / self.start_of_day_equity
            if self.start_of_day_equity > 0
            else 0.0
        )
        drawdown = (
            (self.peak_equity - eq) / self.peak_equity
            if self.peak_equity > 0
            else 0.0
        )

        if daily_loss >= self.daily_loss_limit_pct and not self.daily_loss_breached:
            self.daily_loss_breached = True
            self.daily_loss_breaches += 1
            self.breach_log.append(
                f"{date_str}: Daily loss limit breached ({daily_loss:.2%} >= {self.daily_loss_limit_pct:.2%})."
            )

        if drawdown >= self.max_drawdown_limit_pct and not self.risk_disabled:
            self.risk_disabled = True
            self.drawdown_breaches += 1
            self.breach_log.append(
                f"{date_str}: Max drawdown limit breached ({drawdown:.2%} >= {self.max_drawdown_limit_pct:.2%}). Strategy risk-disabled."
            )

        return {
            "daily_loss": daily_loss,
            "drawdown": drawdown,
            "daily_loss_breached": self.daily_loss_breached,
            "risk_disabled": self.risk_disabled,
            "can_open_new_position": (not self.daily_loss_breached) and (not self.risk_disabled),
        }
