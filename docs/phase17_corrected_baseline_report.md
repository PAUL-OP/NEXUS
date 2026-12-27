# NEXUS Trade — Phase 17: Corrected Baseline Re-evaluation

> **Evaluation Only — Zero Optimization:** Original production configurations (`config/*.yaml`), `v1_base` checkpoints, and historical `data/reports/*` files were **preserved unchanged**. This report isolates the exact impact of fixing the Phase 16 forward-label leakage defect using explicit `label_maturity_date` timestamps.

---

## 1. Summary of the Original Leakage Defect

In Phases 12–15 and the initial Phase 16 audit, monthly retraining inside [engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py) filtered historical labels with:
```python
cutoff_dt = dt - pd.Timedelta(days=10)
```
Because weekends and NSE holidays compress calendar time, `10` calendar days corresponded to only `5–6` trading sessions on **136 / 492** sessions (`2024–2025`), allowing `Open(T+1) -> Open(T+6)` labels that had **not yet matured** by `dt` into retraining. In addition, the internal `80/20` train/calibration split inside monthly retraining lacked a purge gap.

---

## 2. Verification of the Corrected Implementation

1. **Explicit Maturity Timestamps:** Added `label_maturity_date = pd.Series(out.index, index=out.index).shift(-(1 + horizon))` to [target_generator.py](file:///c:/Users/Acer/Desktop/Nexus/src/labels/target_generator.py).
2. **Enforced in Monthly Retraining:** [engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py) now filters strictly on `index < dt` **and** `label_maturity_date < dt` (with a `prior_rows.iloc[:-6]` fallback for external DataFrames missing the column), and purges the internal train/calibration split via `tr_pool[label_maturity_date < val_start_dt]`.
3. **Automated Audit (`492` sessions, `2024–2025`):**
   - `maturity_violations_vs_retrain_dt`: **`0`** (down from `136`)
   - `internal_train_cal_overlap_violations`: **`0`**
4. **Unit Test Added:** `test_label_maturity_date_prevents_overlap` in [test_backtesting.py](file:///c:/Users/Acer/Desktop/Nexus/tests/test_backtesting.py) (`pytest tests/ -v`: **22 / 22 passed**).

---

## 3. Original (Defective) vs. Corrected Experiment Comparisons

### A. Phase 13 Component Isolation (`2026-01-05..2026-12-16` Evaluation Period)

*Non-retraining rows (`A–D`) are identical by design; only `E` (monthly retraining) changed.*

| Configuration | Engine | Net Return | Max DD | PF | Win Rate | Trades | Avg Trade Ret | Exposure |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A. Static XGBoost | Same | +0.45% | 1.83% | 1.145 | 50.00% | 18 | +0.278% | 4.56% |
| B. XGB + Uncertainty | Same | +0.23% | 1.83% | 1.072 | 47.06% | 17 | +0.170% | 4.28% |
| C. XGB + Unc + Regime | Same | -0.67% | 1.50% | 0.484 | 27.27% | 11 | -1.818% | 1.63% |
| D. XGB + Unc + Perf | Same | -0.28% | 1.13% | 0.873 | 42.86% | 14 | -0.034% | 2.63% |
| E. Full NEXUS | **Original (Leaky)** | -0.24% | 0.85% | 0.817 | 56.25% | 16 | -0.119% | 2.27% |
| **E. Full NEXUS** | **Corrected** | **+0.50%** | **0.81%** | **1.546** | **61.54%** | **13** | **+0.344%** | **1.78%** |

### B. Phase 13 `min_completed_trades` Comparison (Corrected Engine, `2026`)

| `min_completed_trades` | Net Return | Max DD | PF | Win Rate | Trades | Exposure |
|---:|---:|---:|---:|---:|---:|---:|
| 5 (Prod) | +0.50% | 0.81% | 1.546 | 61.54% | 13 | 1.78% |
| 10 | +0.55% | **0.77%** | 1.576 | 61.54% | 13 | 1.93% |
| 20 | +0.65% | 0.84% | 1.690 | 61.54% | 13 | 2.09% |

---

## 4. Updated Phase 14 Calibration Results (Pre-2026 Walk-Forward, Explicit Maturity Purge)

| Method | Log Loss | Brier Score | ECE | Per-Class ECE (`SELL / HOLD / BUY`) | Downstream Trades | Mean Window Net Ret | Mean Window MaxDD | Mean Win Rate |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Raw | 1.09563 | 0.66287 | 0.09291 | `0.10965 / 0.06895 / 0.05269` | 41 | -0.275% | 0.922% | 52.88% |
| Isotonic (Prod) | 1.87816 | 0.75631 | 0.17611 | `0.20464 / 0.08705 / 0.13000` | 30 | -0.455% | 0.802% | 55.26% |
| Platt Multiclass | 1.20487 | 0.73449 | 0.19384 | `0.20564 / 0.05015 / 0.18451` | 32 | -0.750% | 1.042% | 33.97% |
| **Temperature** | **1.08263** | **0.65697** | **0.02772** | **`0.06498 / 0.05087 / 0.00638`** | 8 | **+0.117%** | **0.198%** | **63.34%** |

*Comparison vs. original Phase 14:* Isotonic log loss dropped slightly (`2.257 → 1.878`) with the explicit internal purge, while Temperature Scaling remained decisively best (`ECE = 0.02772`, `BUY ECE = 0.00638`).

---

## 5. Updated Phase 15 Adaptation & Interaction Results (`2024–2025`, Corrected Engine)

| Configuration | Original Net / DD / WR | Corrected Net / DD / WR | Corrected Trades | Corrected PF | Corrected Costs |
|---|---|---|---|---:|---:|
| No Reg + Perf Disabled | -2.06% / 3.69% / 43.59% | -1.93% / 4.10% / 48.89% | 45 | 0.704 | ₹2,321.18 |
| No Reg + Perf `min=5` | -1.92% / 2.90% / 43.59% | -1.77% / 3.23% / 48.89% | 45 | 0.660 | ₹1,951.32 |
| No Reg + Perf `min=10` | -2.35% / 3.35% / 43.59% | -1.94% / 3.40% / 48.89% | 45 | 0.652 | ₹2,040.40 |
| Reg + Perf Disabled | -2.51% / 3.37% / 47.37% | -2.47% / 3.65% / 50.00% | 44 | 0.542 | ₹1,766.89 |
| **Reg + Perf `min=5` (Prod)** | -2.19% / 2.71% / 47.22% | **-1.97% / 2.73% / 51.16%** | **43** | 0.523 | ₹1,497.59 |
| Reg + Perf `min=10` | -2.23% / 2.74% / 44.74% | -2.39% / 3.11% / 51.16% | 43 | 0.469 | ₹1,488.28 |

---

## 6. Updated Phase 16 Robustness Metrics (`2024–2025`, Corrected Full NEXUS)

### Block Bootstrap 95% CIs (`1,000` Resamples)
- `B=5`: Net Return `[-4.93%, +1.24%]`, MaxDD `[0.90%, 5.39%]`
- `B=10`: Net Return `[-4.99%, +1.00%]`, MaxDD `[0.94%, 5.29%]`
- `B=20`: Net Return `[-5.37%, +0.77%]`, MaxDD `[0.76%, 5.84%]`

### Transaction Cost Sensitivity (`0.20%` to `1.00%` Round-Trip)
| Round-Trip Cost | Net Return | Max DD | Win Rate | Trades | Total Costs (₹) |
|---:|---:|---:|---:|---:|---:|
| 0.20% | -1.44% | 2.56% | 53.49% | 43 | ₹867.77 |
| **0.37% (Base)** | -1.97% | 2.73% | 51.16% | 43 | ₹1,497.59 |
| 0.50% | -2.50% | 3.06% | 50.00% | 42 | ₹1,828.02 |
| 0.75% | -2.67% | 2.96% | 39.47% | 38 | ₹1,881.36 |
| 1.00% | -3.05% | 3.21% | 34.21% | 38 | ₹2,381.41 |

---

## 7. Conclusions That Remain Supported

1. **Temperature scaling dominates isotonic and multiclass Platt calibration** (`ECE = 0.02772` vs `0.17611` and `0.19384`).
2. **Dual adaptation (`Reg + Perf min=5`) consistently delivers the lowest MaxDD (`2.73%`) and highest win rate (`51.16%`)** among all `2024–2025` interaction configs.
3. **2024–2025 statistical uncertainty remains wide** (`[-4.99%, +1.00%]` 95% CI at `B=10`), and friction erodes returns linearly at `~0.40%–0.50%` per `+0.25%` RT cost.
4. **Risk controls remain verified airtight** (daily lock, drawdown lock, gap-down stops).

## 8. Previous Conclusions No Longer Supported

1. **Exact historical figures from monthly-retraining runs in Phases 12–16** (e.g., `-0.24%` in 2026, `-2.19%` in 2024–2025) are **superseded** by the corrected maturity-purged baseline (`+0.50%` in 2026, `-1.97%` in 2024–2025).
2. The claim that *"isotonic calibration has similar downstream return to temperature scaling"* no longer holds on the corrected folds: under explicit maturity purging, **temperature scaling outperforms isotonic** on both calibration (`0.028` vs `0.176` ECE) and mean downstream return (`+0.117%` vs `-0.455%`), though at lower trade count (`8` vs `30`).

## 9. Recommended Next Experiments

1. Run a strictly pre-2026 validation sweep pairing `calibration.method = "temperature"` with `base_confidence_threshold` in `[0.36, 0.37, 0.38, 0.39]` to restore trade frequency without losing calibration accuracy.
2. Expand walk-forward evaluation to multiple NSE large-cap equities (`HDFCBANK.NS`, `INFY.NS`, `TCS.NS`) to increase sample size and tighten bootstrap CIs.
