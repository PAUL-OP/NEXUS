"""Three-model XGBoost ensemble with disagreement and calibrated probability output."""

from typing import Any, Optional

import numpy as np
import pandas as pd

from src.models.calibration import MulticlassProbabilityCalibrator, evaluate_calibration
from src.models.xgboost_model import MODEL_FEATURES, fit_single_xgb, prepare_feature_matrix
from src.utils.helpers import load_yaml_config


class NexusEnsemble:
    """Three-member XGBoost ensemble with chronological diversity and calibration."""

    def __init__(
        self,
        model_cfg: dict[str, Any] | None = None,
        feature_cols: list[str] | None = None,
    ) -> None:
        cfg = model_cfg if model_cfg is not None else load_yaml_config("config/model_config.yaml")
        self.xgb_cfg: dict[str, Any] = dict(cfg["xgboost"])
        self.cal_method: str = str(cfg.get("calibration", {}).get("method", "sigmoid"))
        self.seeds: list[int] = list(self.xgb_cfg.get("seeds", [42, 137, 256]))
        self.feature_cols: list[str] = list(feature_cols or MODEL_FEATURES)
        self.members: list[Any] = []
        self.calibrator: Optional[MulticlassProbabilityCalibrator] = None
        self.training_metrics: dict[str, Any] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        calibrate: bool = True,
    ) -> "NexusEnsemble":
        """Train three chronologically valid XGBoost models and optionally fit calibrator on val_df."""
        self.members = []
        n_train = len(train_df)
        # Chronological window diversity: full window, recent 85%, full window with distinct seed
        window_starts = [0, max(0, int(n_train * 0.15)), 0]

        for idx, seed in enumerate(self.seeds[:3]):
            start_pos = window_starts[idx] if idx < len(window_starts) else 0
            sub_train = train_df.iloc[start_pos:]
            if len(sub_train) < 50:
                sub_train = train_df
            model = fit_single_xgb(
                sub_train,
                val_df=val_df,
                seed=seed,
                xgb_cfg=self.xgb_cfg,
                feature_cols=self.feature_cols,
            )
            self.members.append(model)

        if calibrate and val_df is not None and not val_df.empty:
            raw_probs, _ = self._raw_member_stats(val_df)
            y_val = val_df["target"].astype(int).to_numpy()
            raw_eval = evaluate_calibration(y_val, raw_probs)

            cal = MulticlassProbabilityCalibrator(method=self.cal_method)
            cal.fit(raw_probs, y_val)
            cal_probs = cal.transform(raw_probs)
            cal_eval = evaluate_calibration(y_val, cal_probs)

            self.calibrator = cal
            self.training_metrics = {
                "val_raw": raw_eval,
                "val_calibrated": cal_eval,
            }
        else:
            self.calibrator = None
            self.training_metrics = {}

        return self

    def _raw_member_stats(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_probs, disagreement) from the 3 raw XGBoost members."""
        if not self.members:
            raise RuntimeError("Ensemble has not been fitted.")
        X = prepare_feature_matrix(df, self.feature_cols)
        member_probs = np.stack([m.predict_proba(X) for m in self.members], axis=0)  # (3, N, 3)
        mean_probs = np.mean(member_probs, axis=0)
        mean_probs = mean_probs / mean_probs.sum(axis=1, keepdims=True)
        class_std = np.std(member_probs, axis=0, ddof=0)  # (N, 3)
        disagreement = np.mean(class_std, axis=1)  # (N,)
        return mean_probs, disagreement

    def predict_with_uncertainty(self, df: pd.DataFrame, apply_calibration: bool = True) -> pd.DataFrame:
        """Predict calibrated class probabilities and ensemble disagreement."""
        mean_probs, disagreement = self._raw_member_stats(df)
        if apply_calibration and self.calibrator is not None and self.calibrator.is_fitted:
            probs = self.calibrator.transform(mean_probs)
        else:
            probs = mean_probs

        return pd.DataFrame(
            {
                "prob_sell": probs[:, 0],
                "prob_hold": probs[:, 1],
                "prob_buy": probs[:, 2],
                "disagreement": disagreement,
            },
            index=df.index,
        )
