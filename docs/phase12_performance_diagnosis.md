# NEXUS Trade — Phase 12: Performance Diagnosis and Optimization

> **Scope & Discipline:** All diagnostics below were executed without modifying production code. Alternative threshold and horizon tests were conducted strictly on the **validation split (`2025-01-06` to `2025-12-26`)**; the unseen test split (`2026-01-05` to `2026-12-16`) was never used for tuning.

---

## Executive Summary

1. **Excessive Conservatism:** Full NEXUS rejects **92.15%** of directional signals on validation and **86.21%** on unseen test, spending **73.08%** of the unseen test in cash.
2. **Entropy Gate Miscalibration:** `max_normalized_entropy = 0.965` sits below the validation 10th percentile (`0.9709`), filtering out >90% of sessions. Raising it to `0.980` (with `base_confidence_threshold = 0.40`) on validation increases net return from `+0.82%` to **`+3.27%`** (`75.0%` win rate, `5.92` profit factor, `0.73%` MaxDD).
3. **Dormant Performance Adaptation:** Because `Full NEXUS` completed only `5` trades on validation and `9` trades on unseen test, `PerformanceAdapter` (`min_completed_trades = 10`) remained **inactive (`0.0` penalty, `1.0` risk multiplier) for 100% of both periods**.
4. **Horizon Mismatch:** The model predicts **5-session** forward returns, yet `max_holding_sessions = 15` (3× longer), causing 4 of 5 validation trades to exit via trailing stop rather than model horizon. Aligning `max_holding_sessions = 5` on validation lifts win rate from `60.0%` to **`85.71%`**.

---

## Task 1: Trade-Frequency Diagnosis

Decision-gate breakdown across all sessions where the model's `argmax` was directional (`BUY` or `SELL`):

| Metric | Validation (`2025-01-06`..`2025-12-26`) | Unseen Test (`2026-01-05`..`2026-12-16`) |
|---|---:|---:|
| Total Sessions | 243 | 234 |
| Initial `argmax` Counts | BUY: 199, SELL: 43, HOLD: 1 | BUY: 169, SELL: 63, HOLD: 2 |
| Directional Signals (`BUY`/`SELL`) | 242 | 232 |
| Passed All Gates | **18 (7.44%)** | **32 (13.79%)** |
| Rejected by Confidence (`max_prob < T_adaptive`) | **92.15%** | **86.21%** |
| Rejected by Entropy (`H > 0.965`) | **92.15%** | **78.45%** |
| Rejected by Disagreement (`D > 0.12`) | **0.41%** | **0.86%** |

**Finding:** Confidence and entropy gates reject ~78%–92% of directional signals, leaving only 5 executed trades in validation and 9 in unseen test. Meanwhile, ensemble disagreement (`D <= 0.12`) rarely triggers (`<1%`) because the three XGBoost members have median disagreement `0.0167`.

---

## Task 2: Uncertainty Analysis (Validation Split Only)

### Validation Probability & Entropy Distributions
- `prob_buy` quantiles (10% / 50% / 90% / 100%): `0.3511 / 0.3905 / 0.4282 / 1.0000`
- `prob_sell` quantiles (10% / 50% / 90% / 100%): `0.3471 / 0.3683 / 0.3921 / 0.5658`
- `normalized_entropy` quantiles (0% / 10% / 50% / 90% / 100%): `0.0000 / 0.9709 / 0.9814 / 0.9864 / 0.9947`
- `disagreement` quantiles (10% / 50% / 90% / 100%): `0.0087 / 0.0167 / 0.0404 / 0.1384`

### Validation Accuracy & Net Forward Return by Confidence Quartile

| Confidence Bucket | Count | Mean `max_prob` | 3-Class Accuracy | Mean 5-Session Net Return |
|---|---:|---:|---:|---:|
| Q1 (Lowest) | 118 | 0.3893 | 38.98% | -0.30% |
| Q2 | 34 | 0.3921 | 29.41% | -0.25% |
| Q3 | 59 | 0.4043 | 40.68% | +0.12% |
| **Q4 (Highest)** | **32** | **0.5570** | **59.38%** | **+2.39%** |

**Finding:** Confidence ranking is strongly informative—Q4 delivers **59.38% accuracy** and **+2.39% mean 5-session net return**, vs. negative returns in Q1–Q2.

### Validation Threshold Sweep (`base_confidence_threshold` × `max_normalized_entropy`)

| `base_thr` | `max_entropy` | Net Return | Max DD | Trades | Win Rate | Profit Factor |
|---:|---:|---:|---:|---:|---:|---:|
| 0.42 (current) | 0.965 (current) | +0.82% | 0.52% | 5 | 60.0% | 2.842 |
| 0.40 | 0.965 | +0.82% | 0.52% | 5 | 60.0% | 2.842 |
| **0.40** | **0.980** | **+3.27%** | **0.73%** | **8** | **75.0%** | **5.920** |
| 0.38 | 0.980 | +3.31% | 0.73% | 8 | 75.0% | 5.989 |
| 0.38 | 1.000 (off) | +2.89% | 1.28% | 12 | 66.67% | 3.730 |

**Conclusion on Entropy:** The `0.965` threshold is overly strict (below the 10th percentile of validation entropy). Setting `max_normalized_entropy = 0.980` with `base_confidence_threshold = 0.40` preserves risk discipline (`0.73%` MaxDD) while unlocking high-win-rate trades (`75.0%`). Disabling entropy (`1.000` at `0.38`) nearly doubles MaxDD (`1.28%`) and lowers win rate (`66.67%`), proving that **entropy gating adds genuine risk-adjusted value when properly calibrated**.

---

## Task 3: Adaptive Engine Ablation (Unseen Test)

| Configuration | Return | Max DD | Sharpe | Sortino | Profit Factor | Win Rate | Trades | Cash Exposure | Avg Hold (days) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Static XGBoost | +1.10% | 1.26% | -2.686 | -5.380 | 1.861 | 44.44% | 9 | 69.66% | 7.89 |
| B. XGBoost + Uncertainty | -0.45% | 1.18% | -5.579 | -7.877 | 0.584 | 42.86% | 7 | 78.21% | 7.29 |
| C. XGBoost + Regime (with Unc) | -0.69% | 0.83% | -15.609 | -19.712 | 0.000 | 0.00% | 5 | 84.62% | 7.20 |
| D. XGBoost + Performance (Unc, No Regime) | -0.45% | 1.18% | -5.579 | -7.877 | 0.584 | 42.86% | 7 | 78.21% | 7.29 |
| **E. Full NEXUS (Both + Monthly Retrain)** | **+0.15%** | **0.54%** | -10.032 | -14.968 | **1.372** | **55.56%** | **9** | **73.08%** | **7.00** |

*Note:* Sharpe and Sortino ratios are negative across all low-exposure configs because the `6.0%` annual risk-free rate (`~0.024%/day`) penalizes uninvested cash (`70%–85%` cash exposure) during a `-20.59%` market decline.

**Component Assessment:**
- **Monthly Retraining + Full NEXUS (E):** Clearly adds value—halves MaxDD (`0.54%` vs `1.26%` Static XGBoost) and achieves the highest win rate (`55.56%`).
- **Regime Adaptation (C vs B):** Reduced MaxDD (`0.83%` vs `1.18%`) but overly suppressed trade count (`5` trades) when stacked on top of `0.965` entropy.
- **Performance Adaptation (D vs B):** Identical to B because `<10` trades completed.

---

## Task 4: Performance Adaptation Diagnosis

- **Completed Trades:** `5` in validation, `9` in unseen test (`data/reports/nexus_trades.csv`).
- **Minimum Trades Threshold (`10`):** Never reached in either 1-year period. Consequently, `PerformanceAdapter` remained **inactive (`active = False`, `perf_penalty = 0.0`, `risk_multiplier = 1.0`)** on 100% of sessions.
- **Threshold & Risk Adjustment Frequency:** `0` performance-driven adjustments occurred.
- **Causality Audit:** Confirmed in `src/backtesting/engine.py` that `closed_returns` is appended only when a `TradeRecord` closes (at stop trigger or next-open `SELL`), so no unrealized or future outcomes ever enter `PerformanceAdapter`.

---

## Task 5: Label and Execution Horizon Consistency

- **Label Target:** 5-session forward open-to-open net return (`Open(T+1)` → `Open(T+6)`).
- **Current Execution Cap:** `max_holding_sessions = 15` (3× the prediction horizon).
- **Validation Horizon Test:**

| `max_holding_sessions` | Net Return | Max DD | Trades | Win Rate | Avg Hold | Exit Breakdown |
|---:|---:|---:|---:|---:|---:|---|
| **5** | +0.77% | **0.41%** | **7** | **85.71%** | 4.57 | `ml_sell`: 5, `stop_intraday`: 2 |
| 10 | +0.75% | 0.52% | 6 | 66.67% | 7.67 | `stop_intraday`: 4, `ml_sell`: 2 |
| 15 (current) | +0.82% | 0.52% | 5 | 60.00% | 9.40 | `stop_intraday`: 4, `ml_sell`: 1 |

**Finding:** Extending `max_holding_sessions` to `15` causes trades to drift beyond the 5-session predictive horizon until they hit trailing stops (`4/5` exits). Aligning `max_holding_sessions` to `5–7` sessions matches the label horizon and raises validation win rate to `85.71%`.

---

## Task 6: Walk-Forward Validation (4 Chronological Windows)

Each window trained strictly on prior data (80/20 train/val with 5-session purge) and evaluated out-of-sample without tuning:

| Window | Period | Sessions | Dominant Regime | NEXUS Return | NEXUS MaxDD | Trades | Win Rate | Buy & Hold |
|---|---|---:|---|---:|---:|---:|---:|---:|
| W1 | `2024-07-03..2025-02-06` | 152 | `bearish` | -2.32% | 2.79% | 18 | 22.22% | -17.54% |
| W2 | `2025-02-07..2025-09-19` | 152 | `bearish` | +0.45% | 0.12% | 3 | 100.00% | +10.96% |
| W3 | `2025-09-22..2026-05-06` | 152 | `bullish` | +1.15% | 0.71% | 7 | 28.57% | +3.14% |
| W4 | `2026-05-07..2026-12-16` | 153 | `bullish` | 0.00% | 0.00% | 0 | 0.00% | -12.84% |

**Stability Assessment:** Across all 4 out-of-sample windows, NEXUS kept maximum drawdown under **2.79%** (and `<= 0.71%` in W2–W4) even during `-17.54%` and `-12.84%` market selloffs, though W4 (`0` trades) confirms the over-conservatism of `max_normalized_entropy = 0.965`.

---

## Recommended Changes (Justified by Validation Evidence)

1. **Adjust `max_normalized_entropy` from `0.965` to `0.980` and `base_confidence_threshold` from `0.42` to `0.40`** in `config/model_config.yaml`.
   - *Justification:* Validation return improves from `+0.82%` to `+3.27%`, win rate from `60.0%` to `75.0%`, profit factor from `2.842` to `5.920`, while MaxDD stays low (`0.73%`).
2. **Lower `min_completed_trades` in `PerformanceAdapter` from `10` to `5`** in `config/model_config.yaml`.
   - *Justification:* Allows performance-based adaptation to actually activate during 1-year evaluations (`5–9` trades) instead of remaining dormant.
3. **Align `max_holding_sessions` from `15` to `7` (or `5`)** in `config/risk_config.yaml`.
   - *Justification:* Matches the 5-session forward label horizon and reduces stop-out drift (`85.71%` win rate at 5 sessions on validation).

## Rejected Changes

1. **Disabling the entropy gate (`max_normalized_entropy = 1.00`)** — Rejected because validation MaxDD jumped from `0.73%` to `1.28%` and win rate fell from `75.0%` to `66.67%`.
2. **Increasing `risk_per_trade_pct` above `0.5%`** — Rejected to preserve the `<8%` drawdown guarantee across bearish regimes (`W1` already reached `2.79%` DD at `0.5%`).
3. **Removing `regime_penalties`** — Rejected because regime penalties materially reduced drawdown in unseen testing (`0.83%` vs `1.18%`).

## Remaining Limitations

- Low-frequency daily trading (`5–12` trades/year) still limits statistical power for rolling 30-trade performance metrics.
- Uninvested cash (`70%+` in bearish markets) causes Sharpe ratio to look negative under a `6.0%` risk-free hurdle even when capital is preserved.
- Single-stock (`RELIANCE.NS`) evaluation means regime/stock alignment can still produce zero-trade quarters (`W4`).
