# Phase 35 — Intrinsic Explainability & Shadow Evaluation Report

**Status:** Complete — strictly experimental, zero production changes  
**Date:** 2026-12-27  
**Script:** [run_phase35.py](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase35_shadow/run_phase35.py)  
**Outputs:** [phase35_results.json](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase35_shadow/phase35_results.json), [shadow_predictions_log.csv](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase35_shadow/shadow_predictions_log.csv) (`1,538` rows), `experiments/phase35_shadow/plots/*.png`

---

## 1. Directional / Cost-Aware Benchmark (`5d bin_margin`, `B_minus_vp`, 5-Stock Mean)

Strict chronological 3-way maturity-purged split (`55% train / 15% cal / 30% eval`).  
*Honest Package Note:* `interpret` (EBM) and `pygam` are not installed; included sklearn-native `SplineTransformer + LogisticRegression` as an additive GAM proxy.

| Model | Bal Acc ↑ | Macro F1 ↑ | ROC-AUC ↑ | Precision ↑ | Recall ↑ | Log Loss ↓ | Brier ↓ | ECE ↓ | Inf (ms) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`LogReg_L2`** | **`0.5371`** | **`0.5104`** | **`0.5553`** | **`0.5309`** | **`0.2992`** | `0.6701` | `0.2386` | `0.0594` | **`0.420`** |
| `GAM_Spline_LogReg` | `0.5283` | `0.4791` | `0.5445` | `0.4339` | `0.1727` | **`0.6621`** | **`0.2347`** | `0.0682` | `1.322` |
| `XGBoost` | `0.5214` | `0.4793` | `0.5360` | `0.3482` | `0.2176` | `0.6739` | `0.2405` | `0.0734` | `0.858` |
| `ExtraTrees` | `0.5136` | `0.4692` | `0.5477` | `0.3360` | `0.1616` | `0.6650` | `0.2361` | **`0.0565`** | `14.698` |

## 2. Intrinsic Explainability (`LogReg_L2` Standardized Coefficients, 5-Stock Mean ± SD)

| Feature | Mean Coef | SD Across 5 Stocks | Interpretation |
| --- | ---: | ---: | --- |
| **`factor_trend`** | **`-0.2150`** | **`0.0542`** | Consistently negative (mean-reverting) across all 5 stocks |
| `factor_market_regime` | `-0.0746` | `0.1031` | Weakly negative (higher-risk/lower-regime rebounds) |
| `factor_momentum` | `-0.0313` | `0.0847` | Near zero / minor mean reversion |
| `factor_volatility` | `+0.0485` | `0.1958` | Unstable sign across stocks |

Plot: `experiments/phase35_shadow/plots/02_logreg_intrinsic_coefs.png`

## 3. Calibration Comparison (`LogReg_L2`, Strictly on Chronological Cal Split)

| Method | Log Loss ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: |
| **`raw`** *(intrinsically calibrated)* | **`0.6701`** | **`0.2386`** | **`0.0594`** |
| `temperature` | `0.6791` | `0.2430` | `0.0845` |
| `platt` | `0.7205` | `0.2601` | `0.0997` |
| `isotonic` | `2.4456` | `0.3406` | `0.2505` |

> **Finding:** L2 Logistic Regression is already well calibrated out of the box. Fitting any post-hoc calibrator (especially `isotonic`) on a small chronological calibration partition degrades out-of-sample probability quality.  
Plot: `experiments/phase35_shadow/plots/01_reliability_diagram.png`

## 4. Retained `Ridge` Volatility Model (`C_vol_focused`, 5-Stock Mean)

| Horizon | MAE ↓ | RMSE ↓ | `R²` ↑ | Spearman `ρ` ↑ |
| ---: | ---: | ---: | ---: | ---: |
| `5d` | `0.0687` | `0.0907` | `-0.0457` | `+0.2162` |
| `10d` | `0.0565` | `0.0719` | `-0.0972` | `+0.2726` |
| `20d` | `0.0472` | `0.0575` | `-0.2186` | **`+0.3835`** |

## 5. Shadow Evaluation Log
- File: [shadow_predictions_log.csv](file:///c:/Users/Acer/Desktop/Nexus/experiments/phase35_shadow/shadow_predictions_log.csv) (`1,538` sequential rows across all 5 NSE stocks, explicitly tagged `HISTORICAL_REPLAY_NOT_LIVE`).
- Records: `timestamp`, `stock`, `mode`, `model_name`, `model_version`, `factor_trend`, `factor_momentum`, `factor_volatility`, `factor_market_regime`, `raw_prob_margin`, `cal_prob_temp`, `pred_signal`, `ridge_5d_vol_forecast`, `realized_5d_net_ret`, `realized_5d_margin_hit`.

## 6. Production Preservation
- `models/`, `config/*.yaml`, `src/`, `dashboard/`, and `app.py`: **Unchanged**
- No automatic promotion or live broker integration.
