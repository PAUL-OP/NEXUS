"""Automated tests for Phase 5 XGBoost ensemble, calibration, and model registry."""

from pathlib import Path
import numpy as np

from src.features.feature_pipeline import build_features
from src.labels.target_generator import chronological_split_with_purge, generate_forward_labels
from src.models.calibration import MulticlassProbabilityCalibrator, evaluate_calibration
from src.models.ensemble import NexusEnsemble
from src.models.model_registry import load_model_version, save_model_version
from tests.test_features import _make_synthetic_market


def test_ensemble_probabilities_disagreement_and_persistence(tmp_path: Path) -> None:
    merged = _make_synthetic_market(360, seed=77)
    feats = build_features(merged, save_output=False)
    labeled = generate_forward_labels(feats)
    train_df, val_df, test_df = chronological_split_with_purge(labeled, purge_sessions=5)

    ens = NexusEnsemble()
    ens.fit(train_df, val_df=val_df, calibrate=True)

    preds = ens.predict_with_uncertainty(test_df)
    prob_cols = ["prob_sell", "prob_hold", "prob_buy"]
    row_sums = preds[prob_cols].sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5)
    assert (preds[prob_cols] >= 0.0).all().all()
    assert (preds[prob_cols] <= 1.0).all().all()
    assert (preds["disagreement"] >= 0.0).all()

    save_model_version(
        ens,
        version="v_test_1",
        training_start=train_df.index.min().strftime("%Y-%m-%d"),
        training_end=train_df.index.max().strftime("%Y-%m-%d"),
        validation_metrics=ens.training_metrics,
        base_dir=tmp_path,
    )
    loaded_ens, meta = load_model_version("v_test_1", base_dir=tmp_path)
    assert meta["version"] == "v_test_1"
    preds_loaded = loaded_ens.predict_with_uncertainty(test_df)
    np.testing.assert_allclose(preds.to_numpy(), preds_loaded.to_numpy(), atol=1e-7)


def test_calibration_alternatives_and_ece() -> None:
    rng = np.random.default_rng(123)
    raw = rng.dirichlet([2.0, 2.0, 2.0], size=120)
    y = rng.integers(0, 3, size=120)

    for method in ("isotonic", "sigmoid", "platt_multiclass", "temperature"):
        cal = MulticlassProbabilityCalibrator(method=method).fit(raw[:80], y[:80])
        out = cal.transform(raw[80:])
        assert out.shape == (40, 3)
        assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)
        assert (out >= 0.0).all()
        assert (out <= 1.0).all()
        metrics = evaluate_calibration(y[80:], out)
        assert 0.0 <= metrics["ece"] <= 1.0
        assert metrics["brier_score"] >= 0.0
