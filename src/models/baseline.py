"""Weighted five-factor baseline scoring model."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.helpers import load_yaml_config


class WeightedFiveFactorBaseline:
    """Deterministic weighted-sum baseline over the five normalized factors."""

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        cfg = model_cfg if model_cfg is not None else load_yaml_config("config/model_config.yaml")
        b_cfg = cfg["baseline"]
        self.weights: dict[str, float] = dict(b_cfg["weights"])
        self.buy_threshold: float = float(b_cfg["buy_score_threshold"])
        self.sell_threshold: float = float(b_cfg["sell_score_threshold"])

    def score(self, df: pd.DataFrame) -> pd.Series:
        """Compute weighted composite score S = sum(w_i * factor_i)."""
        s = (
            self.weights["trend"] * df["factor_trend"]
            + self.weights["momentum"] * df["factor_momentum"]
            + self.weights["volatility"] * df["factor_volatility"]
            + self.weights["volume_pressure"] * df["factor_volume_pressure"]
            + self.weights["market_regime"] * df["factor_market_regime"]
        )
        return pd.Series(s, index=df.index, name="baseline_score")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return baseline score and BUY/SELL/HOLD decision."""
        scores = self.score(df)
        decisions = np.where(
            scores >= self.buy_threshold,
            "BUY",
            np.where(scores <= self.sell_threshold, "SELL", "HOLD"),
        )
        return pd.DataFrame(
            {
                "baseline_score": scores,
                "baseline_decision": decisions,
            },
            index=df.index,
        )
