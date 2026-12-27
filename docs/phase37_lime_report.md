# Phase 37 — LIME Local Explainability & SHAP Comparison Report

**Status:** Complete — strictly post-hoc, zero production model/config/risk edits  
**Dataset:** `RELIANCE.NS` (strict maturity-purged chronological split)  
**Script:** [run_phase37_lime.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase37_lime/run_phase37_lime.py) · **Outputs:** [phase37_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase37_lime/phase37_results.json) & `experiments/phase37_lime/plots/*.png`

---

## 1. Summary Metrics

| Model | LIME Output Scale | SHAP Output Scale | LIME vs SHAP Rank Agreement (Mean `ρ`) | 5-Seed Stability (Mean `ρ`) |
| --- | --- | --- | ---: | ---: |
| **`LogReg`** | Raw probability | Standardized log-odds | **`+0.9333`** | **`+0.9800`** |
| **`ExtraTrees`** | Raw probability | Raw probability | **`+0.9000`** | **`+0.9867`** |
| **`XGBoost`** | Raw probability | Raw margin | **`+0.6667`** | **`+0.9300`** |

- **Perturbation Range Validity:** **`95.92%`** of Gaussian-perturbed samples remain within realistic factor bounds `[-1, 1]`.
- **Why `XGBoost` shows lower agreement (`+0.6667`):** Discretized LIME explains `predict_proba` locally using Gaussian perturbations, whereas `TreeExplainer` explains exact tree `output_margin` paths (including nonlinear interactions).
- **Dashboard Integration:** Added as an optional collapsed expander (`Local XAI Audit: LIME vs SHAP`) inside `dashboard/explainability.py` (`Historical Replay`). No new tab; `Overview` untouched.

## 2. Saved Plots
- `experiments/phase37_lime/plots/01_lime_shap_agreement_and_stability.png`
- `experiments/phase37_lime/plots/02_xgb_buy_lime_vs_shap_local.png`

## 3. Safety & Limitations
- Explains **raw model outputs only** (not post-hoc calibrated probabilities, decision-engine gates, or risk locks).
- Output scales are **never mixed or summed** across models.
- No causal claims; CatBoost excluded; production models, checkpoints, configs, and risk limits unchanged.
