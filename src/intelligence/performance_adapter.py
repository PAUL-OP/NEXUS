"""Adaptation B: Historical-performance threshold and risk adapter."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class PerformanceAdaptation:
    """Performance-based threshold penalty and risk multiplier."""

    active: bool
    completed_trades: int
    rolling_net_expectancy: float
    rolling_win_rate: float
    recent_drawdown: float
    threshold_penalty: float
    risk_multiplier: float
    reason: str


class PerformanceAdapter:
    """Monitors completed simulated trades and tightens thresholds/risk when performance degrades."""

    def __init__(self, adaptation_cfg: dict[str, Any] | None = None) -> None:
        cfg = (
            adaptation_cfg
            if adaptation_cfg is not None
            else load_yaml_config("config/model_config.yaml")["adaptation"]
        )
        p_cfg = cfg["performance"]
        self.base_threshold = float(cfg.get("base_confidence_threshold", 0.55))
        self.min_threshold = float(cfg.get("min_threshold", 0.55))
        self.max_threshold = float(cfg.get("max_threshold", 0.85))
        self.window = int(p_cfg.get("rolling_trades_window", 30))
        self.min_trades = int(p_cfg.get("min_completed_trades", 10))
        self.expectancy_coef = float(p_cfg.get("expectancy_coef", 2.0))
        self.drawdown_ref = float(p_cfg.get("drawdown_reference", 0.03))
        self.drawdown_coef = float(p_cfg.get("drawdown_coef", 1.5))
        self.max_penalty = float(p_cfg.get("max_penalty", 0.10))
        self.poor_perf_risk_mult = float(p_cfg.get("poor_perf_risk_multiplier", 0.60))

    def evaluate(
        self,
        closed_trade_returns: list[float],
        current_drawdown: float,
    ) -> PerformanceAdaptation:
        """Compute performance adaptation from matured closed-trade net returns and current drawdown."""
        n_trades = len(closed_trade_returns)
        recent = closed_trade_returns[-self.window :] if n_trades > 0 else []

        if n_trades < self.min_trades:
            win_rate = float(np.mean([r > 0 for r in recent])) if recent else 0.0
            expectancy = float(np.mean(recent)) if recent else 0.0
            return PerformanceAdaptation(
                active=False,
                completed_trades=n_trades,
                rolling_net_expectancy=expectancy,
                rolling_win_rate=win_rate,
                recent_drawdown=float(current_drawdown),
                threshold_penalty=0.0,
                risk_multiplier=1.0,
                reason=(
                    f"Performance adaptation inactive ({n_trades}/{self.min_trades} "
                    "completed trades)."
                ),
            )

        expectancy = float(np.mean(recent))
        win_rate = float(np.mean([r > 0 for r in recent]))
        neg_exp = max(0.0, -expectancy)
        excess_dd = max(0.0, float(current_drawdown) - self.drawdown_ref)

        raw_penalty = self.expectancy_coef * neg_exp + self.drawdown_coef * excess_dd
        penalty = float(np.clip(raw_penalty, 0.0, self.max_penalty))

        # Never increase risk above 1.0 after winning streaks
        risk_mult = self.poor_perf_risk_mult if penalty > 0.005 else 1.0

        if penalty > 0.0:
            reason = (
                f"Performance penalty +{penalty:.3f} "
                f"(expectancy={expectancy:.3%}, win_rate={win_rate:.1%}, dd={current_drawdown:.2%}); "
                f"risk multiplier={risk_mult:.2f}."
            )
        else:
            reason = (
                f"Performance healthy (expectancy={expectancy:.3%}, win_rate={win_rate:.1%}, "
                f"dd={current_drawdown:.2%}); normal risk limits maintained."
            )

        return PerformanceAdaptation(
            active=True,
            completed_trades=n_trades,
            rolling_net_expectancy=expectancy,
            rolling_win_rate=win_rate,
            recent_drawdown=float(current_drawdown),
            threshold_penalty=penalty,
            risk_multiplier=risk_mult,
            reason=reason,
        )

    def combine_thresholds(
        self,
        regime_penalty: float,
        perf_penalty: float,
    ) -> float:
        """Compute final clipped adaptive confidence threshold in [min_threshold, max_threshold]."""
        raw = self.base_threshold + float(regime_penalty) + float(perf_penalty)
        return float(np.clip(raw, self.min_threshold, self.max_threshold))
