# Phase 34 — Validation & Integrity Report

**Status:** Complete — zero production files modified. CatBoost excluded.  
**Date:** 2026-12-27

## Controls Verified
- Strict chronological 3-way split (`55% train / 15% cal / 30% eval`) with explicit `mat_date_h < cal_start` and `mat_date_h < eval_start` purging.
- All scalers fitted inside `sklearn.pipeline.Pipeline` on training data only.
- Calibration fitted strictly on the isolated middle chronological split.
- No random splits, no `2026` untouched-OOS claims, no fabricated metrics, no CatBoost.

## Generated Artifacts
- [run_phase34_refinement.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase34_refinement/run_phase34_refinement.py)
- [phase34_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase34_refinement/phase34_results.json)
- `experiments/phase34_refinement/plots/01_dir5_log_loss.png`
- `experiments/phase34_refinement/plots/02_calibration_ece.png`

## Production Integrity
- `models/`: **Unchanged**
- `config/*.yaml`: **Unchanged**
- `src/`, `dashboard/`, `app.py`: **Unchanged**
