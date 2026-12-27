# Phase 32 — Model Selection & Ranking

| Category | Winner | Evidence |
| --- | --- | --- |
| **Task A — Directional Prediction** | `ExtraTrees` *(calibrated)* / `XGBoost` *(Bal Acc)* | Weak overall; neither justifies replacing production. |
| **Task B — Volatility Prediction** | **`Ridge`** *(overall/efficiency)* / `RandomForestReg` *(rank `ρ`)* | Beat both `TrainMean` & `HistRV20` baselines across 5 stocks (`MAE 0.0694`, `6.9 ms`). |
| **Task C — Cost-Aware Trade Quality** | *None profitable* (`XGBoost` least bad at `-7.91%`) | `ROC-AUC 0.516–0.538` does not overcome `0.37%` RT costs. |
| **Best Simple Baseline** | `LogisticRegression` (A/C) & `Ridge` (B) | Near-best calibration at `<17 ms` training time. |
| **Worst / Overfitting Models** | `HistGradientBoosting` | Worst log loss on Task A (`1.1930`) & worst net loss on Task C (`-15.66%`). |

## Recommended Phase 33 Plan
1. Keep production `RELIANCE.NS` `v1_base` directional model **frozen** (no challenger demonstrated reliable directional alpha).
2. Advance **`Ridge` volatility prediction (`F_G_vol_focused` / `F_F_minus_vol_press`)** strictly as an experimental **dynamic risk-sizing & stop-distance engine**, validated via prospective paper trading.
3. Test **longer holding horizons (10–20 sessions)** where `0.37%` RT costs eat `<10%` of typical price moves, instead of chasing 5-day classification.
