"""Adaptation A: Market-regime threshold and risk allocation adapter."""

from dataclasses import dataclass
from typing import Any

from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class RegimeAdaptation:
    """Regime-specific threshold penalty and risk multiplier."""

    regime: str
    threshold_penalty: float
    risk_multiplier: float
    reason: str


def adapt_for_regime(
    regime: str,
    adaptation_cfg: dict[str, Any] | None = None,
) -> RegimeAdaptation:
    """Return threshold penalty and risk allocation multiplier for the detected regime."""
    cfg = (
        adaptation_cfg
        if adaptation_cfg is not None
        else load_yaml_config("config/model_config.yaml")["adaptation"]
    )
    penalties = cfg.get("regime_penalties", {})
    risk_mults = cfg.get("regime_risk_multipliers", {})

    reg_key = str(regime).lower().strip()
    penalty = float(penalties.get(reg_key, penalties.get("sideways", 0.08)))
    risk_mult = float(risk_mults.get(reg_key, 0.75))

    reason = (
        f"Regime '{reg_key}': threshold penalty +{penalty:.2f}, "
        f"risk allocation {risk_mult:.0%}"
    )
    return RegimeAdaptation(
        regime=reg_key,
        threshold_penalty=penalty,
        risk_multiplier=risk_mult,
        reason=reason,
    )
