# Phase 23 — Predictive Signal Redesign Report

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, historical `data/reports/*`, the corrected `label_maturity_date`-aware engine, and the pre-registered 5-stock NSE basket (`RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`) were **preserved unchanged**. All evaluations ran strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`)**.

---

## 1. Executive Summary

1. **Where Real Out-of-Sample Signal Exists (Volatility & Uncertainty, Not Direction):**
   - **Experiment A (Regime Prediction):** Five-class accuracy **`40.21%`** / balanced accuracy **`39.75%`** (2× random `20%`), driven by **volatility predictability** (`low_volatility` precision `52.62%`, `high_volatility` precision `48.68%`). Predicted `high_volatility` (`n = 717`) yielded **`+0.354%` mean 5d net return (`52.58%` net WR)** vs `-1.262%` in predicted `sideways`.
   - **Experiment B (Quantile Uncertainty):** Expected-return regression fails (`ρ = -0.034 to +0.031`, all `>0.37%` signals net negative), **but 80% quantile prediction intervals are well-calibrated** (`78.98%` coverage at 3d, `75.93%` at 5d) and interval width correlates positively with realized absolute error (`ρ = +0.183` at 3d, `+0.138` at 5d).
2. **Where Signal Fails (Directional Return & Short-Horizon Ranking):**
   - **Experiment C (Cross-Sectional Ranking):** Using the current 5 technical factors, XGBoost relative ranking is **inverted** (`5d` Spearman `-0.0351`, `10d` Spearman `-0.0614`; `10d` top-minus-bottom gross spread **`-0.868%`**, 95% CI `[-1.563%, -0.169%]`), underperforming both simple `ROC_10` ranking (`+0.101%` net at 10d) and equal-weight allocation (`+0.018%`).

---

## 2. Experiment A — Market Regime Prediction (`5`-Session Ahead, 5 Classes)

- **Overall Accuracy:** **`40.21%`** | **Balanced Accuracy:** **`39.75%`** (vs `20.0%` random baseline)
- **Per-Stock Accuracy:** `ICICIBANK.NS` `47.33%`, `HDFCBANK.NS` `42.59%`, `INFY.NS` `42.59%`, `TCS.NS` `37.65%`, `RELIANCE.NS` `30.86%`
- **Persistence / Transition Rate:** `77.77%` same-regime persistence / `22.23%` daily transition rate

| Predicted Regime | Count | Precision | False Rate | Mean 5d Net Return | Net Win Rate |
|---|---:|---:|---:|---:|---:|
| `trending_up` | 720 | 26.81% | 73.19% | -0.408% | 44.17% |
| `trending_down` | 190 | 18.42% | 81.58% | -0.112% | 44.74% |
| `sideways` | 98 | 29.59% | 70.41% | -1.262% | 34.69% |
| `low_volatility` | 705 | **52.62%** | 47.38% | -0.298% | 45.53% |
| **`high_volatility`** | 717 | **48.68%** | 51.32% | **+0.354%** | **52.58%** |

---

## 3. Experiment B — Return Distribution & Quantile Regression (`1, 3, 5, 10` Sessions)

| Horizon | `n` | MAE% | RMSE% | Spearman `ρ` (`p`) | Dir Acc | 80% PI Cov | Width vs `|Err|` `ρ` | Mean Pred vs Realized | `>0.37%` Days | `>0.37%` Mean Net (95% CI) |
|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 1d | 2,450 | 1.071 | 1.467 | +0.031 (0.121) | 51.76% | **82.57%** | +0.118 | `+0.071% / +0.040%` | 283 | -0.256% `[-0.397, -0.102]` |
| 3d | 2,440 | 1.958 | 2.553 | -0.018 (0.389) | 48.81% | **78.98%** | **+0.183** | `+0.133% / +0.124%` | 436 | -0.214% `[-0.506, +0.049]` |
| 5d | 2,430 | 2.496 | 3.268 | -0.015 (0.469) | 50.08% | **75.93%** | **+0.138** | `+0.229% / +0.207%` | 452 | -0.175% `[-0.544, +0.202]` |
| 10d | 2,405 | 3.748 | 4.843 | -0.034 (0.097) | 49.65% | 73.76% | +0.079 | `+0.177% / +0.388%` | 464 | -0.160% `[-0.888, +0.685]` |

---

## 4. Experiment C — Cross-Sectional Relative Strength Ranking (`5` Stocks)

| Horizon | Dates | Mean Spearman | Mean Kendall | XGB Top Net (95% CI) | Top−Bottom Spread (95% CI) | XGB Top Hit | `ROC_10` Top Net | `ROC_10` Hit | Equal-Weight Net | Same-Top Stability |
|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| 5d | 486 | -0.0351 | -0.0303 | -0.385% `[-0.789, +0.036]` | -0.090% `[-0.520, +0.379]` | 13.58% | -0.164% | 19.96% | -0.163% | 69.07% |
| 10d | 481 | -0.0614 | -0.0450 | -0.351% `[-1.102, +0.359]` | **-0.868%** `[-1.563, -0.169]` | 15.80% | **+0.101%** | 17.05% | +0.018% | 65.83% |

---

## 5. Statistical Comparison vs. Current NEXUS

| Approach | Predictive Metric | Fails / Passes Decision Rules? |
|---|---|---|
| Current 5-Factor Classifier (Phase 22) | `ρ = -0.0006`, Bal Acc `34.4%` | **Fail** (no directional edge) |
| Exp A: 5-State Regime Classifier | **Bal Acc `39.75%`** (`vol` `49%–53%` prec) | **Pass for volatility/risk gating only** |
| Exp B: Return Regression + Quantiles | `ρ = -0.034..+0.031`; **Width–Error `ρ = +0.183`** | **Fail for direction; Pass for risk sizing** |
| Exp C: Cross-Sectional XGBoost Ranking | `ρ = -0.061`, 10d spread `-0.868%` | **Fail** (inverted vs `ROC_10` `+0.101%`) |

---

## 6. Limitations & Recommended Architecture for Next Experimental Version

- **Limitations:** Five-stock universe is too narrow for robust cross-sectional learning; current 5 factors are all daily price/volume transforms with no fundamental, earnings, or delivery-percentage signals.
- **Recommended Next Experimental Architecture (`NEXUS v2 Research`):**
  1. **Keep ML focused on what empirically works:** Use **volatility-regime classification** (Exp A) and **quantile prediction-interval width** (Exp B) for **dynamic risk sizing and position scaling** — where out-of-sample predictability is verified (`40%` 5-class bal acc, `~76%–83%` 80% PI coverage, `+0.183` width-error correlation).
  2. **Replace short-horizon ML direction with orthogonal alpha inputs:** Test monthly-rebalanced `20–60`-day **cross-sectional momentum (`ROC_20/60`)** or **NSE bhavcopy delivery-volume / fundamental factors** before reintroducing an ML directional classifier.
