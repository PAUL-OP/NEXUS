"""Phase 38 unit tests: unified XAI top-contributor extraction and artifact consistency."""

import json
from pathlib import Path

from dashboard.explainability import extract_top_contributors


def test_extract_top_contributors_orders_correctly() -> None:
    w = {"a": 0.12, "b": -0.30, "c": 0.05, "d": -0.02, "e": 0.25}
    pos, neg = extract_top_contributors(w, k=3)
    assert pos == [("e", 0.25), ("a", 0.12), ("c", 0.05)]
    assert neg == [("b", -0.30), ("d", -0.02)]


def test_phase37_artifact_schema_matches_xai_panel() -> None:
    p = Path("experiments/phase37_lime/phase37_results.json")
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    for model_name in ["XGBoost", "ExtraTrees", "LogReg"]:
        assert model_name in data["local_explanations"]
        for cls in ["SELL", "HOLD", "BUY"]:
            entry = data["local_explanations"][model_name][cls]
            assert set(entry["lime_weights"].keys()) == set(entry["shap_values"].keys())
            assert "output_scale" in entry
            assert -1.0 <= entry["rank_agreement_spearman"] <= 1.0
            assert -1.0 <= entry["seed_stability_spearman"] <= 1.0
