"""Ensemble uncertainty estimation and reliability gating."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.utils.helpers import load_yaml_config


@dataclass(frozen=True)
class UncertaintyReport:
    """Structured uncertainty assessment for a single prediction."""

    prob_sell: float
    prob_hold: float
    prob_buy: float
    max_prob: float
    predicted_action: str
    disagreement: float
    normalized_entropy: float
    adaptive_threshold: float
    passes_gates: bool
    rejection_reasons: list[str]


def compute_normalized_entropy(probs: np.ndarray | list[float]) -> float:
    """Compute normalized Shannon entropy H = -sum(P_i * log(P_i)) / log(3) in [0, 1]."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum()
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.clip(entropy / np.log(3.0), 0.0, 1.0))


def evaluate_uncertainty(
    prob_sell: float,
    prob_hold: float,
    prob_buy: float,
    disagreement: float,
    adaptive_threshold: float,
    uncertainty_cfg: dict[str, Any] | None = None,
) -> UncertaintyReport:
    """Evaluate confidence, disagreement, and entropy gates."""
    cfg = (
        uncertainty_cfg
        if uncertainty_cfg is not None
        else load_yaml_config("config/model_config.yaml")["uncertainty"]
    )
    max_disagree = float(cfg.get("max_disagreement", 0.15))
    max_entropy = float(cfg.get("max_normalized_entropy", 0.70))

    probs = np.array([prob_sell, prob_hold, prob_buy], dtype=float)
    probs = probs / max(probs.sum(), 1e-12)
    norm_entropy = compute_normalized_entropy(probs)

    idx = int(np.argmax(probs))
    action_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
    predicted_action = action_map[idx]
    max_prob = float(probs[idx])

    reasons: list[str] = []
    if max_prob < adaptive_threshold:
        reasons.append(
            f"Max probability {max_prob:.3f} < adaptive threshold {adaptive_threshold:.3f}"
        )
    if disagreement > max_disagree:
        reasons.append(
            f"Ensemble disagreement {disagreement:.3f} > limit {max_disagree:.3f}"
        )
    if norm_entropy > max_entropy:
        reasons.append(
            f"Normalized entropy {norm_entropy:.3f} > limit {max_entropy:.3f}"
        )

    return UncertaintyReport(
        prob_sell=float(probs[0]),
        prob_hold=float(probs[1]),
        prob_buy=float(probs[2]),
        max_prob=max_prob,
        predicted_action=predicted_action,
        disagreement=float(disagreement),
        normalized_entropy=norm_entropy,
        adaptive_threshold=float(adaptive_threshold),
        passes_gates=(len(reasons) == 0),
        rejection_reasons=reasons,
    )
