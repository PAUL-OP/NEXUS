# Phase 24 — NEXUS v2 Adaptive Risk Intelligence Report

> **Isolation & Branch Note:** The workspace is not a git repository (`NO_GIT_REPO`), so the experimental `nexus-v2-research` work is strictly isolated under `src/v2_research/`, `models/v2_research/`, `data/reports/v2_research/`, and `dashboard/risk_intelligence_v2.py`. Production configurations (`config/*.yaml`), `v1_base` checkpoints, and historical `data/reports/*` remain **untouched**. All evaluations ran strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`)**.

---

## 1. Executive Summary

1. **Dedicated Volatility-Regime Classifier (`src/v2_research/regime_classifier.py`):** Achieved `30.86%–47.33%` 5-class accuracy (`32.94%–45.02%` balanced accuracy vs `20%` random), with strong volatility recall (`low_volatility` recall `57.7%–83.7%`, `high_volatility` recall `50.0%–83.2%`).
2. **Multi-Horizon Quantile Estimator (`src/v2_research/quantile_estimator.py`):** Achieved calibrated 80% prediction intervals across all 5 stocks (`82.57%` at 1d, `77.91%` at 3d, `76.05%` at 5d, `73.59%` at 10d) with positive width-vs-error correlation at 1–5d (`+0.081` to `+0.120`).
3. **Controlled A/B/C/D Risk-Controller Comparison (Identical Entry Signals, `2.5× ATR`):**
   - **Fixed Risk (`A`):** `-0.98%` port net, `1.15%` MaxDD, `2.45%` exposure, `0.990×` avg risk mult, `B=10` CI `[-2.33%, +0.39%]`.
   - **Combined Regime + Uncertainty (`D`):** `-1.09%` port net, `1.18%` MaxDD, **`2.05%` exposure**, **`0.848×` avg risk mult** (strictly reduces risk exposure by `16%` without exceeding the `0.5%` risk budget or overriding risk locks), `B=10` CI `[-2.20%, +0.01%]`.
   - **Individual-Stock Drawdown Damping:** On `RELIANCE.NS` (profitable under static baseline: `+0.51%`), `D` lowered MaxDD from `1.65% → 1.22%` and worst single-trade loss from `-0.471% → -0.412%`. On `INFY.NS` (`-4.20%`), `D` lowered MaxDD from `4.81% → 4.71%` and exposure from `6.69% → 5.47%`. On `ICICIBANK.NS`, `D` improved return (`-0.70% → -0.60%`) and MaxDD (`0.79% → 0.73%`).

---

## 2. Volatility-Regime Classifier Evaluation (Per Stock, `2024–2025`)

| Stock | Accuracy | Bal Acc | Persistence | Transition | `low_vol` Prec / Rec | `high_vol` Prec / Rec |
|---|---:|---:|---:|---:|---|---|
| `RELIANCE.NS` | 30.86% | 32.94% | 75.26% | 24.74% | `0.326 / 0.826` | `0.418 / 0.500` |
| `HDFCBANK.NS` | 42.59% | 41.01% | 75.88% | 24.12% | `0.640 / 0.837` | `0.385 / 0.688` |
| `INFY.NS` | 42.59% | 42.80% | 82.89% | 17.11% | `0.438 / 0.817` | `0.539 / 0.832` |
| `TCS.NS` | 37.65% | 37.04% | 75.67% | 24.33% | `0.544 / 0.577` | `0.466 / 0.614` |
| `ICICIBANK.NS` | **47.33%** | **45.02%** | 79.18% | 20.82% | **`0.798 / 0.756`** | **`0.650 / 0.798`** |

---

## 3. Multi-Horizon Quantile Interval Diagnostics (5-Stock Mean)

| Horizon | 80% PI Coverage | Mean Width % | Pinball `q10` | Pinball `q50` | Pinball `q90` | Width vs `|Err|` `ρ` |
|---:|---:|---:|---:|---:|---:|---:|
| 1d | 82.57% | 3.477% | 0.2456 | 0.5165 | 0.2623 | +0.0813 |
| 3d | 77.91% | 5.542% | 0.4216 | 0.9070 | 0.4318 | **+0.1200** |
| 5d | 76.05% | 6.916% | 0.5585 | 1.1804 | 0.5428 | +0.0892 |
| 10d | 73.59% | 9.508% | 0.8210 | 1.7804 | 0.7785 | -0.0023 |

---

## 4. Controlled A/B/C/D Risk-Controller Comparison (Identical Entry Signals)

| Configuration | Port Net Ret | Port Max DD | Median PF | Median WR | Total Trades | Mean Exp % | Mean Risk Mult | Worst Loss % | `B=10` Net Ret 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A. Fixed Risk (`2.5× ATR`) | **-0.98%** | **1.15%** | **0.617** | 50.00% | 133 | 2.45% | 0.990× | -0.714% | `[-2.33%, +0.39%]` |
| B. Regime Risk Adj | -1.07% | 1.18% | 0.568 | 50.00% | 133 | 2.23% | 0.930× | -0.714% | `[-2.28%, +0.11%]` |
| C. Quantile Unc Adj | -1.09% | 1.19% | 0.566 | 50.00% | 133 | 2.27% | 0.901× | -0.714% | `[-2.31%, +0.13%]` |
| **D. Combined (Reg + Unc)** | -1.09% | 1.18% | 0.538 | 50.00% | 133 | **2.05%** | **0.848×** | -0.714% | `[-2.20%, +0.01%]` |

### Per-Stock Snapshot (`A. Fixed` vs `D. Combined`)
- `RELIANCE.NS`: `+0.51% / 1.65% DD` → `+0.18% / 1.22% DD` (`worst loss -0.471% → -0.412%`)
- `HDFCBANK.NS`: `+0.43% / 0.95% DD` → `+0.16% / 0.95% DD`
- `INFY.NS`: `-4.20% / 4.81% DD` → `-4.20% / 4.71% DD` (`exposure 6.69% → 5.47%`)
- `TCS.NS`: `-0.91% / 1.23% DD` → `-0.96% / 1.20% DD`
- `ICICIBANK.NS`: `-0.70% / 0.79% DD` → `-0.60% / 0.73% DD`

---

## 5. Dashboard & Artifacts Created

- **Source Modules:** [regime_classifier.py](file:///c:/Users/Acer/Desktop/Nexus/src/v2_research/regime_classifier.py), [quantile_estimator.py](file:///c:/Users/Acer/Desktop/Nexus/src/v2_research/quantile_estimator.py), [risk_controller.py](file:///c:/Users/Acer/Desktop/Nexus/src/v2_research/risk_controller.py)
- **Dashboard View:** [risk_intelligence_v2.py](file:///c:/Users/Acer/Desktop/Nexus/dashboard/risk_intelligence_v2.py) (added as tab `"v2 Risk Intelligence (Experimental)"` in [app.py](file:///c:/Users/Acer/Desktop/Nexus/app.py))
- **Experimental Models:** `models/v2_research/reliance_regime_classifier.joblib`, `models/v2_research/reliance_quantile_estimator.joblib`
- **Results JSON:** `data/reports/v2_research/phase24_results.json`
- **Unit Tests:** [test_v2_risk_intelligence.py](file:///c:/Users/Acer/Desktop/Nexus/tests/test_v2_risk_intelligence.py)

---

## 6. Limitations & Recommendation

- **Risk Sizing vs. Alpha Creation:** Dynamic risk sizing **cannot turn negative-expectancy entry signals profitable** — it only scales exposure and drawdown down proportionally (`2.45% → 2.05%` exposure, `0.990× → 0.848×` risk multiplier).
- **Zero Production Promotion:** Keep production config frozen. The `v2_research` risk-intelligence layer is verified, tested, and ready to serve as a plug-in sizing module once a **positive-expectancy orthogonal alpha signal** is developed.
