# Phase 31 — Phase 32 Model Benchmarking Plan

**Objective:** Fair, zero-leakage comparison of candidate models on identical chronological splits, features, targets, and transaction costs.

---

## 1. Environment & Feasibility Check
- **Dataset Size:** `1,223` post-warmup rows (`RELIANCE.NS`), `981` each for the other 4 NSE stocks (~`5,147` pooled rows). Small tabular dataset — high-capacity deep models risk severe overfitting.
- **Installed Libraries Verified:** `xgboost 3.2.0`, `scikit-learn 1.9.1`, `torch 2.14.0+cpu`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 3.0.6`.
- **Not Installed:** `lightgbm`, `catboost`, `seaborn`, `statsmodels` (skip LightGBM/CatBoost unless installed in an isolated research venv).

## 2. Prioritized Candidate Models

| Priority | Model | Rationale | Compute Cost |
| --- | --- | --- | --- |
| 1 | **Existing XGBoost Ensemble** *(baseline)* | Frozen production reference | Low |
| 2 | **Logistic Regression (L2, calibrated)** | Strong low-variance baseline on `~1,000` noisy rows | Negligible |
| 3 | **Random Forest / Extra Trees** | Bagged low-variance comparison vs boosting | Low |
| 4 | **Linear / RBF SVM (`probability=True`)** | Margin-based classifier on bounded `[-1, +1]` factors | Low |
| 5 | **Small Regularized MLP** | Nonlinear baseline with dropout & early stopping | Low–Med |
| *Defer* | LightGBM / CatBoost | Not installed; unlikely to outperform XGBoost on `N ≈ 1,000` | — |
| *Defer* | LSTM / Temporal CNN | High overfitting risk on `~1,000` daily rows; test only on pooled 5-stock panel | High |

## 3. Experimental Protocol
- **Splits:** Strict chronological walk-forward with **explicit `label_maturity_date < dt` purging** and internal train/calibration purge (no random splits, no `2026` as untouched OOS).
- **Feature Sets to Compare:**
  - `F0`: Existing 5 factors (baseline).
  - `F1`: Existing 5 factors + 3 low-redundancy candidates (`cand_nifty_rs_20`, `cand_range_pct`, `cand_vix_chg_5`).
- **Targets to Compare:**
  - `T0`: Existing 5d `BUY/SELL/HOLD`.
  - `T1`: 10d binary `net_return > 0`.
  - `T2`: 5d/10d realized volatility regression (risk controller signal).
- **Evaluation Metrics:**
  - *Classification:* Balanced Accuracy, Macro F1, Per-class Precision/Recall, Confusion Matrix, Log Loss, ECE / Brier Score.
  - *Trading:* Net Return after `0.37%` RT costs, MaxDD, Profit Factor, Win Rate, Avg Net Trade Return, Trade Count, Exposure, Sharpe/Sortino.
  - *Robustness:* All 5 stocks, market regimes, temporal block bootstrap (5/10/20 sessions), cost sensitivity (`0.20%`–`1.00%`).
