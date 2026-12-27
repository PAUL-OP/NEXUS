"""Phase 36 unit tests: SHAP multiclass shapes, additivity consistency, NaN safety, reproducibility."""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase36_shap.run_phase36_shap import normalize_shap_multiclass
from src.features.feature_pipeline import FACTOR_COLUMNS


def test_shap_multiclass_shape_and_additivity_reproducible() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(120, len(FACTOR_COLUMNS)))
    y = rng.integers(0, 3, size=120)

    clf = xgb.XGBClassifier(n_estimators=20, max_depth=2, random_state=42, eval_metric="mlogloss", verbosity=0).fit(X, y)
    exp1 = shap.TreeExplainer(clf)
    s1 = normalize_shap_multiclass(exp1.shap_values(X[:15]), 15, len(FACTOR_COLUMNS), 3)
    s2 = normalize_shap_multiclass(shap.TreeExplainer(clf).shap_values(X[:15]), 15, len(FACTOR_COLUMNS), 3)

    assert s1.shape == (15, len(FACTOR_COLUMNS), 3)
    assert np.allclose(s1, s2, atol=1e-6)  # reproducibility

    base = np.asarray(exp1.expected_value, dtype=float).ravel()
    margin = clf.predict(X[:15], output_margin=True)
    assert np.max(np.abs((base[None, :] + s1.sum(axis=1)) - margin)) < 1e-3  # additivity


def test_logreg_shap_matches_decision_function_and_handles_nan_via_impute() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, size=(90, len(FACTOR_COLUMNS)))
    y = rng.integers(0, 3, size=90)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    lr = LogisticRegression(C=0.5, max_iter=500, random_state=7).fit(Xs, y)

    X_eval = Xs[:10].copy()
    X_eval[0, 0] = np.nan
    X_eval_clean = np.nan_to_num(X_eval, nan=0.0)  # zero = training mean in standardized space

    exp = shap.LinearExplainer(lr, Xs)
    sv = normalize_shap_multiclass(exp.shap_values(X_eval_clean), 10, len(FACTOR_COLUMNS), 3)
    base = np.asarray(exp.expected_value, dtype=float).ravel()
    dec = lr.decision_function(X_eval_clean)
    assert sv.shape == (10, len(FACTOR_COLUMNS), 3)
    assert np.max(np.abs((base[None, :] + sv.sum(axis=1)) - dec)) < 1e-4
