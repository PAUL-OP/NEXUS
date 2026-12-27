"""Dedicated 5-class volatility-regime classifier (strictly causal inputs)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

from src.models.xgboost_model import MODEL_FEATURES

V2_REGIME_NAMES = {
    0: "trending_up",
    1: "trending_down",
    2: "sideways",
    3: "low_volatility",
    4: "high_volatility",
}


def build_regime_targets(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Attach 5-session-ahead regime target and explicit maturity timestamp (never used as features)."""
    out = df.copy()
    adj_open = out["Adj Open"] if "Adj Open" in out.columns else out["Open"]
    fwd_ret = (adj_open.shift(-(1 + horizon)) / adj_open.shift(-1)) - 1.0
    fwd_vol_pct = out["volatility_percentile"].shift(-horizon)

    reg = np.where(
        fwd_vol_pct >= 0.80,
        4,
        np.where(
            fwd_vol_pct <= 0.20,
            3,
            np.where(fwd_ret > 0.01, 0, np.where(fwd_ret < -0.01, 1, 2)),
        ),
    )
    out["v2_reg_target"] = pd.Series(reg, index=out.index).where(fwd_ret.notna() & fwd_vol_pct.notna())
    out["v2_reg_maturity"] = pd.Series(out.index, index=out.index).shift(-(1 + horizon))
    return out


class VolatilityRegimeClassifier:
    """XGBoost 5-class volatility-regime classifier."""

    def __init__(self, seed: int = 42, feature_cols: list[str] | None = None) -> None:
        self.feature_cols = list(feature_cols or MODEL_FEATURES)
        self.seed = seed
        self.model = XGBClassifier(
            objective="multi:softprob",
            num_class=5,
            max_depth=3,
            learning_rate=0.05,
            n_estimators=80,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "VolatilityRegimeClassifier":
        X = train_df[self.feature_cols].astype(float).to_numpy()
        y = train_df["v2_reg_target"].astype(int).to_numpy()
        self.model.fit(X, y, verbose=False)
        self.is_fitted = True
        return self

    def predict_proba_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("VolatilityRegimeClassifier must be fitted first.")
        X = df[self.feature_cols].astype(float).to_numpy()
        probs = self.model.predict_proba(X)
        pred_cls = probs.argmax(axis=1)
        out = pd.DataFrame(
            {f"prob_{V2_REGIME_NAMES[i]}": probs[:, i] for i in range(5)},
            index=df.index,
        )
        out["pred_regime_code"] = pred_cls
        out["pred_regime"] = [V2_REGIME_NAMES[int(c)] for c in pred_cls]
        out["max_prob"] = probs.max(axis=1)
        return out

    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        labels = [0, 1, 2, 3, 4]
        target_names = [V2_REGIME_NAMES[i] for i in labels]
        rep = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
        pers = float(np.mean(y_pred[1:] == y_pred[:-1])) if len(y_pred) > 1 else 0.0
        return {
            "accuracy_pct": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
            "balanced_accuracy_pct": round(float(balanced_accuracy_score(y_true, y_pred) * 100.0), 2),
            "persistence_pct": round(pers * 100.0, 2),
            "transition_rate_pct": round((1.0 - pers) * 100.0, 2),
            "per_class": {
                name: {
                    "precision": round(float(rep[name]["precision"]), 4),
                    "recall": round(float(rep[name]["recall"]), 4),
                    "support": int(rep[name]["support"]),
                }
                for name in target_names
            },
            "confusion_matrix": cm,
        }
