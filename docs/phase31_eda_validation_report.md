# Phase 31 (EDA & Signal Audit) — Final Validation Report

> **Note:** Saved as `phase31_eda_validation_report.md` to preserve the earlier UI enhancement report [phase31_validation_report.md](file:///c:/Users/Acer/Desktop/Nexus/docs/phase31_validation_report.md).

**Status:** Complete — strictly analytical, zero production code/model/config changes.  
**Date:** 2026-12-27

---

## Direct Answers to Required Questions

1. **Which existing features are useful?**
   - **`factor_volatility` and `factor_market_regime`** are strongly and consistently predictive of *future realized volatility* across **5/5 NSE stocks** (`ρ` up to `-0.2637`, `FDR q ≈ 0.000`).
   - Directionally, **`factor_market_regime`** (`5d ρ = -0.0903`, `q = 0.0162`; `10d ρ = -0.1168`, `q = 0.0009`) shows weak negative (mean-reverting) IC on `RELIANCE.NS`.
2. **Which are redundant or weak?**
   - **`factor_volume_pressure`** has no statistically significant directional or volatility IC at 5 or 10 sessions (`q > 0.05`).
   - Moderate overlap exists between `volatility ↔ market_regime` (`+0.565`), `momentum ↔ volume_pressure` (`+0.533`), and `trend ↔ momentum` (`+0.513`).
3. **Is there measurable predictive information?**
   - **Yes for volatility/risk** (strong, consistent across 5/5 stocks).
   - **Weak and unstable for direction** (`factor_trend` flipped from `-0.328` in 2022 to `+0.121` in 2024 to `-0.362` in 2026).
4. **Which additional features deserve testing?**
   - **`cand_nifty_rs_20`**, **`cand_range_pct`**, and **`cand_vix_chg_5`** (low redundancy, measurable signal). Skip `ATR%`, `EMA20/50 dist`, `BB %B`, `VWAP dev`, and raw `RSI(14)` (`|ρ| = 0.88–0.95` vs existing factors).
5. **Is `BUY/SELL/HOLD` the right target?**
   - Suboptimal for a noisy 5-day equity series with `0.37%` RT costs (`15.2%` cost-to-`|move|` ratio). **10-session binary `net_return > 0`** (cost drag `10.7%`) and **realized volatility regression** are stronger experimental targets.
6. **Which models should be benchmarked first?**
   - Existing **XGBoost baseline**, **L2 Logistic Regression**, **Random Forest / Extra Trees**, **SVM**, and a **small regularized MLP**. Defer LSTM/CNN unless pooling all 5 stocks; LightGBM/CatBoost are not currently installed.
7. **Biggest dataset limitations?**
   - Short history (`~4–5` years, `~1,000` rows/stock), overlapping forward labels (`N_eff ≈ N/5`), no market-breadth series, `2024–2025`/`2026` already examined, and high delivery cost drag at short horizons.
8. **What should Phase 32 implement?**
   - Run the controlled multi-model benchmark (`XGBoost`, `LogReg`, `RF`, `ExtraTrees`, `SVM`, `MLP`) comparing `(F0, F1)` × `(T0, T1, T2)` under strict maturity-purged walk-forward validation across all 5 stocks, with prospective paper trading as the only true out-of-sample gate.

## Strict Constraints Verified
- Production checkpoints (`models/`): **Unchanged**
- Production configs (`config/*.yaml`): **Unchanged**
- Execution / risk / dashboard code: **Unchanged**
- No fabricated data or profitability claims.
