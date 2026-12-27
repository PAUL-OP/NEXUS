# Phase 33 — Volatility Audit (Phase 32 Metric Reconciliation)

**Status:** Complete — strictly analytical, zero production edits  
**Date:** 2026-12-27  
**Source Artifacts:** [phase32_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase32_benchmark/phase32_results.json), [phase33_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase33_vol_risk/phase33_results.json)

---

## 1. Phase 32 Metric & Target Verification

| Check | Finding |
| --- | --- |
| Target transformation & units | **Original annualized realized volatility** (`rolling(h).std() * sqrt(252)`), decimal units (e.g., `0.0694` = `6.94%` annualized volatility MAE). No log transform was applied in Phase 32. |
| Inverse transformation | Not applicable — predictions are generated directly in annualized volatility units and clipped at `>= 0.0`. |
| Why `R²` is negative (`-0.0678`) despite beating `TrainMean` on MAE (`0.0694` vs `0.0710`) | Out-of-sample `R²` uses the *evaluation-period* mean as its denominator (`1 - SSE / SST_eval`). When market volatility shifts downward/upward between the 70% train split and 30% eval split, even `Baseline_TrainMean` gets **`R² = -0.1065`**. `Ridge` improves both MAE (`0.0694` vs `0.0710`) and RMSE (`0.0912` vs `0.0929`) and cuts negative `R²` nearly in half (`-0.0678` vs `-0.1065`), while achieving strong rank correlation (`ρ = +0.2310`). |
| Identical test observations | Verified — all Phase 32/33 Task B models and baselines inside a horizon share identical `warmup_complete` + non-NaN `fwd_rv_h` + `hist_rv_20` rows and identical `mat_date_h < eval_start` purged splits. |
| Feature-set comparison | Across all 3 horizons (`5d`, `10d`, `20d`), `F_G_vol_focused` consistently achieved the **lowest MAE, lowest RMSE, and best `R²`**, while `F_F_minus_vol_press` achieved the **highest Spearman `ρ`**. |

## 2. Feature Set Comparison (`Ridge`, 5-Stock Mean)

| Horizon | Feature Set | MAE ↓ | RMSE ↓ | `R²` ↑ | Spearman `ρ` ↑ |
| ---: | --- | ---: | ---: | ---: | ---: |
| `5` | `F_A_base5` | `0.0694` | `0.0912` | `-0.0678` | `0.2310` |
| `5` | `F_F_minus_vol_press` | `0.0693` | `0.0910` | `-0.0615` | **`0.2393`** |
| `5` | `F_G_vol_focused` | **`0.0687`** | **`0.0907`** | **`-0.0435`** | `0.2158` |
| `10` | `F_A_base5` | `0.0568` | `0.0723` | `-0.1185` | `0.3033` |
| `10` | `F_F_minus_vol_press` | `0.0567` | `0.0722` | `-0.1165` | **`0.3077`** |
| `10` | `F_G_vol_focused` | **`0.0563`** | **`0.0717`** | **`-0.0875`** | `0.2694` |
| `20` | `F_A_base5` | `0.0485` | `0.0598` | `-0.3117` | `0.3519` |
| `20` | `F_F_minus_vol_press` | `0.0482` | `0.0595` | `-0.3022` | **`0.3661`** |
| `20` | `F_G_vol_focused` | **`0.0465`** | **`0.0568`** | **`-0.1763`** | `0.3625` |

## 3. Audit Verdict
No metric bug or target-transform discrepancy was found in Phase 32. The negative `R²` is a classic level-shift artifact across chronological equity volatility regimes; relative error and rank-order metrics (`MAE`, `RMSE`, `ρ`) confirm genuine predictive information over both `Baseline_TrainMean` and `Baseline_HistRV20`.
