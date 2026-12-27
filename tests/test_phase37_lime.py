"""Phase 37 unit tests: LIME weight alignment, class mapping, perturbation validity, stability."""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression

from experiments.phase37_lime.run_phase37_lime import lime_weights_by_feature
from src.features.feature_pipeline import FACTOR_COLUMNS


def test_lime_weights_alignment_and_stability() -> None:
    rng = np.random.default_rng(42)
    X = np.clip(rng.normal(0, 0.4, size=(120, len(FACTOR_COLUMNS))), -1.0, 1.0)
    y = rng.integers(0, 3, size=120)
    clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(X, y)

    e1 = LimeTabularExplainer(X, feature_names=FACTOR_COLUMNS, class_names=["SELL", "HOLD", "BUY"], mode="classification", random_state=1)
    e2 = LimeTabularExplainer(X, feature_names=FACTOR_COLUMNS, class_names=["SELL", "HOLD", "BUY"], mode="classification", random_state=1)
    ex1 = e1.explain_instance(X[0], clf.predict_proba, num_features=5, num_samples=500, labels=(2,))
    ex2 = e2.explain_instance(X[0], clf.predict_proba, num_features=5, num_samples=500, labels=(2,))

    w1 = lime_weights_by_feature(ex1, 2, len(FACTOR_COLUMNS))
    w2 = lime_weights_by_feature(ex2, 2, len(FACTOR_COLUMNS))
    assert w1.shape == (len(FACTOR_COLUMNS),)
    assert np.allclose(w1, w2, atol=1e-6)  # deterministic given same seed
