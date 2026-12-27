"""Multi-horizon XGBoost quantile regression (10% / 50% / 90%) for return uncertainty."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from src.models.xgboost_model import MODEL_FEATURES


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute quantile (pinball) loss for level alpha in (0, 1)."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


class MultiHorizonQuantileEstimator:
    """Predicts 10th, 50th, and 90th percentile forward returns for horizons 1, 3, 5, 10."""

    def __init__(
        self,
        horizons: tuple[int, ...] = (1, 3, 5, 10),
        quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
        feature_cols: list[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.horizons = horizons
        self.quantiles = quantiles
        self.feature_cols = list(feature_cols or MODEL_FEATURES)
        self.seed = seed
        self.models: dict[int, dict[float, XGBRegressor]] = {}

    def fit(self, df: pd.DataFrame, eval_start: pd.Timestamp) -> "MultiHorizonQuantileEstimator":
        """Fit independent quantile models per horizon using strictly matured pre-eval_start rows."""
        self.models = {}
        adj_open = df["Adj Open"] if "Adj Open" in df.columns else df["Open"]
        for h in self.horizons:
            y_ser = ((adj_open.shift(-(1 + h)) / adj_open.shift(-1)) - 1.0) * 100.0
            mat_ser = pd.Series(df.index, index=df.index).shift(-(1 + h))
            mask = y_ser.notna() & (mat_ser < eval_start)
            sub = df.loc[mask]
            X = sub[self.feature_cols].astype(float).to_numpy()
            y = y_ser.loc[mask].to_numpy()

            self.models[h] = {}
            for q in self.quantiles:
                reg = XGBRegressor(
                    objective="reg:quantileerror",
                    quantile_alpha=q,
                    max_depth=3,
                    learning_rate=0.05,
                    n_estimators=80,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.seed,
                    n_jobs=1,
                    tree_method="hist",
                )
                reg.fit(X, y, verbose=False)
                self.models[h][q] = reg
        return self

    def predict_horizon(self, df: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Predict lower, median, upper quantiles and interval width (guaranteed non-crossing)."""
        if horizon not in self.models:
            raise KeyError(f"Horizon {horizon} not fitted.")
        X = df[self.feature_cols].astype(float).to_numpy()
        q_lo, q_med, q_hi = self.quantiles
        lo = self.models[horizon][q_lo].predict(X)
        med = self.models[horizon][q_med].predict(X)
        hi = self.models[horizon][q_hi].predict(X)
        # Enforce monotonicity to avoid quantile crossing
        stacked = np.sort(np.column_stack([lo, med, hi]), axis=1)
        return pd.DataFrame(
            {
                "q_low": stacked[:, 0],
                "q_median": stacked[:, 1],
                "q_high": stacked[:, 2],
                "interval_width": stacked[:, 2] - stacked[:, 0],
            },
            index=df.index,
        )

    def evaluate_horizon(self, df: pd.DataFrame, horizon: int) -> dict[str, Any]:
        """Compute coverage, width, pinball losses, and width-vs-error correlation."""
        adj_open = df["Adj Open"] if "Adj Open" in df.columns else df["Open"]
        y_true_ser = ((adj_open.shift(-(1 + horizon)) / adj_open.shift(-1)) - 1.0) * 100.0
        valid = y_true_ser.notna()
        sub = df.loc[valid]
        y_true = y_true_ser.loc[valid].to_numpy()
        pred_df = self.predict_horizon(sub, horizon)

        lo = pred_df["q_low"].to_numpy()
        med = pred_df["q_median"].to_numpy()
        hi = pred_df["q_high"].to_numpy()
        width = pred_df["interval_width"].to_numpy()
        abs_err = np.abs(y_true - med)
        rho, _ = spearmanr(width, abs_err)

        return {
            "horizon": horizon,
            "n": int(len(y_true)),
            "pi80_coverage_pct": round(float(np.mean((y_true >= lo) & (y_true <= hi)) * 100.0), 2),
            "mean_width_pct": round(float(np.mean(width)), 3),
            "pinball_q10": round(pinball_loss(y_true, lo, self.quantiles[0]), 4),
            "pinball_q50": round(pinball_loss(y_true, med, self.quantiles[1]), 4),
            "pinball_q90": round(pinball_loss(y_true, hi, self.quantiles[2]), 4),
            "width_vs_abs_err_rho": round(float(rho), 4) if np.isfinite(rho) else 0.0,
        }
