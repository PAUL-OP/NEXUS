"""XGBoost multiclass classifier wrapper for NEXUS Trade."""

from typing import Any, Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.features.feature_pipeline import FACTOR_COLUMNS
from src.utils.helpers import load_yaml_config


MODEL_FEATURES = FACTOR_COLUMNS + ["regime_code"]


def prepare_feature_matrix(df: pd.DataFrame, feature_cols: list[str] | None = None) -> np.ndarray:
    """Extract ordered numeric feature matrix for XGBoost."""
    cols = feature_cols or MODEL_FEATURES
    return df[cols].astype(float).to_numpy()


def create_xgb_classifier(
    seed: int = 42,
    xgb_cfg: dict[str, Any] | None = None,
    use_early_stopping: bool = True,
) -> XGBClassifier:
    """Instantiate an XGBClassifier from model_config.yaml."""
    cfg = xgb_cfg if xgb_cfg is not None else load_yaml_config("config/model_config.yaml")["xgboost"]
    params: dict[str, Any] = {
        "objective": cfg.get("objective", "multi:softprob"),
        "num_class": 3,
        "eval_metric": cfg.get("eval_metric", "mlogloss"),
        "max_depth": int(cfg.get("max_depth", 4)),
        "learning_rate": float(cfg.get("learning_rate", 0.05)),
        "n_estimators": int(cfg.get("n_estimators", 300)),
        "subsample": float(cfg.get("subsample", 0.8)),
        "colsample_bytree": float(cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(cfg.get("reg_alpha", 0.5)),
        "reg_lambda": float(cfg.get("reg_lambda", 1.5)),
        "random_state": int(seed),
        "n_jobs": 1,
        "tree_method": "hist",
    }
    if use_early_stopping and cfg.get("early_stopping_rounds"):
        params["early_stopping_rounds"] = int(cfg["early_stopping_rounds"])
    return XGBClassifier(**params)


def fit_single_xgb(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
    xgb_cfg: dict[str, Any] | None = None,
    feature_cols: list[str] | None = None,
) -> XGBClassifier:
    """Fit a single XGBoost classifier chronologically (no shuffling)."""
    X_train = prepare_feature_matrix(train_df, feature_cols)
    y_train = train_df["target"].astype(int).to_numpy()

    use_es = (
        val_df is not None
        and not val_df.empty
        and xgb_cfg is not None
        and xgb_cfg.get("early_stopping_rounds") is not None
    )
    model = create_xgb_classifier(seed=seed, xgb_cfg=xgb_cfg, use_early_stopping=use_es)

    if use_es:
        X_val = prepare_feature_matrix(val_df, feature_cols)
        y_val = val_df["target"].astype(int).to_numpy()
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train, verbose=False)
    return model
