# Phase 32 — Multi-Objective ML Model Benchmark Report

**Status:** Complete — strictly experimental, zero changes to production models, configs, or UI  
**Date:** 2026-12-27  
**Script:** [run_phase32_benchmark.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase32_benchmark/run_phase32_benchmark.py)  
**Outputs:** [phase32_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase32_benchmark/phase32_results.json) & `experiments/phase32_benchmark/plots/*.png`

---

## 1. Executive Summary (5-Stock Mean, Strict Maturity-Purged Chronological Splits)

| Task | Best Model | Key Metric | Beats Baseline? | Production Recommendation |
| --- | --- | --- | --- | --- |
| **A. Directional (5d 3-class)** | `XGBoost` (Bal Acc `0.3620`) / `ExtraTrees` (Log Loss `1.0778`) | Marginal vs random `0.3333` | Weakly on accuracy only | **Do not promote** |
| **B. Volatility (5d RV reg)** | **`Ridge`** (`MAE 0.0694`, `ρ +0.2310`, `6.9 ms`) / `RFReg` (`ρ +0.2385`) | Beats `TrainMean` (`0.0710`) & `HistRV20` (`0.0756`) | **Yes (both baselines)** | **Best candidate for Phase 33 risk sizing** |
| **C. Trade Quality (`net > 0`)** | `HistGB` (`ROC-AUC 0.5377`) / `ExtraTrees` (`Log Loss 0.6955`) | All 6 models negative (`-7.91%` to `-15.66%`) | No positive net alpha | **Do not promote** |

## 2. Detailed Reports
- [phase32_directional_results.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_directional_results.md)
- [phase32_volatility_results.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_volatility_results.md)
- [phase32_trade_quality_results.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_trade_quality_results.md)
- [phase32_feature_ablation.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_feature_ablation.md)
- [phase32_model_selection.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_model_selection.md)
- [phase32_validation_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase32_validation_report.md)

## 3. Scope & Honest Disclosures
- Round-trip NSE delivery cost used: **`0.370%`** (including slippage).
- All splits are strict chronological `70% / 30%` with explicit `label_maturity_date < eval_start` purging.
- `lightgbm` and `catboost` are not installed in this environment; benchmarked all 6 available classifiers and 5 regressors plus 2 simple baselines.
- Historical windows (`2024–2026`) have been previously examined; none is untouched out-of-sample data.
