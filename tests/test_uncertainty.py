"""Automated tests for Phase 6 uncertainty estimation."""

import numpy as np

from src.intelligence.uncertainty import compute_normalized_entropy, evaluate_uncertainty


def test_normalized_entropy_bounds() -> None:
    uniform = compute_normalized_entropy([1 / 3, 1 / 3, 1 / 3])
    certain = compute_normalized_entropy([1.0, 0.0, 0.0])
    assert np.isclose(uniform, 1.0, atol=1e-6)
    assert np.isclose(certain, 0.0, atol=1e-6)


def test_uncertainty_gates_reject_unreliable_predictions() -> None:
    # Passes all gates
    ok = evaluate_uncertainty(0.10, 0.15, 0.75, disagreement=0.05, adaptive_threshold=0.60)
    assert ok.passes_gates
    assert ok.predicted_action == "BUY"
    assert ok.rejection_reasons == []

    # Fails disagreement gate
    high_dis = evaluate_uncertainty(0.10, 0.15, 0.75, disagreement=0.25, adaptive_threshold=0.60)
    assert not high_dis.passes_gates
    assert any("disagreement" in r.lower() for r in high_dis.rejection_reasons)

    # Fails entropy gate
    high_ent = evaluate_uncertainty(0.30, 0.30, 0.40, disagreement=0.02, adaptive_threshold=0.35)
    assert not high_ent.passes_gates
    assert any("entropy" in r.lower() for r in high_ent.rejection_reasons)
