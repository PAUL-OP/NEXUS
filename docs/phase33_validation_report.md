# Phase 33 — Final Validation & Decision Report

**Status:** Complete — zero production models, checkpoints, configs, or UI modified.  
**Date:** 2026-12-27

## Direct Answers to Required Questions

1. **Do longer horizons outperform 5 sessions?**
   - **Yes on volatility forecasting metrics:** `Ridge` rank correlation increases monotonically from **`+0.2310` (5d)** → **`+0.3033` (10d)** → **`+0.3519` (20d)** (`+0.3661` with `F_F_minus_vol_press`), and `MAE` falls from `0.0694 → 0.0568 → 0.0485`. Caveat: smoother targets + overlapping labels reduce effective independent sample count.
2. **Does Ridge consistently beat historical volatility?**
   - **Yes.** Across `5d`, `10d`, and `20d`, `Ridge` beats both `Baseline_HistRV20` and `Baseline_TrainMean` on MAE, RMSE, `R²`, and Spearman `ρ`.
3. **Does volatility-informed sizing improve net performance?**
   - **No.** Mean net return fell from `-0.505%` (`V1_FixedATR`) to `-0.589%` (`V3_Ridge_Size`) because reducing size during high-volatility episodes dampened rebound gains.
4. **Does stop-distance adaptation add independent value?**
   - **No.** `V4_Ridge_SizeAndStop` cut mean gap-loss INR (`₹449.22 → ₹327.32`), but worsened net return (`-0.702%`) and profit factor (`0.302`) compared with both `V1` and `V3`.
5. **Does drawdown improve without sacrificing excessive returns?**
   - **Marginal trade-off only.** `V3_Ridge_Size` lowered MaxDD on **4/5 stocks** (mean `-0.059%`, 95% CI `[-0.135, -0.007]`) at the cost of `-0.085%` lower mean net return.
6. **Suitable for prospective shadow testing?**
   - **Yes — for `V3_Ridge_Size` (sizing-only volatility logger)** as a non-invasive shadow forecast alongside `Baseline_HistRV20`. Do **not** include dynamic stop-widening (`V4`).
7. **Is any production promotion justified?**
   - **No. Retain the existing production risk engine (`V1_FixedATR`, `2.0× ATR`, `0.50%` max risk/trade, `1.50%` daily lock, `8.00%` max DD lock).**

## Strict Constraints Verified
- `models/`: **Unchanged**
- `config/*.yaml`: **Unchanged**
- `src/`, `dashboard/`, `app.py`: **Unchanged**
- Live broker integration / real orders: **None**
- All outputs isolated in `experiments/phase33_vol_risk/` and `docs/phase33_*.md`.
