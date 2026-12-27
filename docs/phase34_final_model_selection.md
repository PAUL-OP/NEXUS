# Phase 34 — Final Model Selection & Recommendations

**CatBoost Status:** Explicitly excluded.  
**Production Changes Made:** None (all models, checkpoints, configs, and UI untouched).

## Three Required Recommendations

| Slot | Selected Experimental Candidate | Evidence |
| --- | --- | --- |
| **A. Best Predictive Model** | **Volatility:** `Ridge` (`C_vol_focused`, `5d/10d/20d`) · **Directional:** `XGB_reg_strong` (`10d` Log Loss `0.9892`, `5d` `1.0253`) / `ExtraTrees_bal` (`5d` Bal Acc `0.3665`) | `Ridge` beats both `HistRV20` and `TrainMean` at every horizon (`ρ = +0.216 → +0.383`). |
| **B. Best Overall Experimental Trading Config** | **`5d bin_margin` cost-aware LogReg (`gross > rt_cost + 0.50%`) + Temperature Scaling (`T ≈ 1.51`) + `B_minus_vp` features** *(with production hard risk limits)* | Only candidate showing positive mean simulated net return (`+1.266%`, `52.18%` WR, `15.2` trades/stock), strictly exploratory pending prospective validation. |
| **C. Best Interpretable Baseline for Phase 35** | **L2 `LogisticRegression` (cost-aware `bin_margin`) + `Ridge` (`C_vol_focused` volatility)** | Fast, linear, auditable, low overfitting risk on `~1,000` daily rows. |

## Production Replacement Decision
**No production replacement is justified yet.** All results rely on previously examined `2024–2026` datasets and small trade counts. Phase 35 should run **prospective shadow evaluation** comparing the frozen production `v1_base` engine against the new `5d bin_margin` + `temperature` + `Ridge` shadow candidate.
