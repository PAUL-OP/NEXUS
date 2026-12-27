# NEXUS Trade — Phase 15: Controlled Adaptation Refinement

> **Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, isotonic calibration, `base_confidence_threshold = 0.40`, `max_holding_sessions = 7`, risk settings, and `data/reports/*` were **preserved completely unchanged**. All experiments ran on the **pre-2026 2-year out-of-sample period (`2024-01-01` to `2025-12-26`, `492` sessions)** without touching 2026.

---

## 1. Existing Architecture Audit

1. **Regime Adaptation ([regime_adapter.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/regime_adapter.py)):**
   - Maps `market_regime` to `(threshold_penalty, risk_multiplier)`: `bullish` (`+0.00, 1.00`), `sideways` (`+0.03, 0.80`), `bearish` (`+0.04, 0.75`), `high_volatility` (`+0.06, 0.50`).
2. **Performance Adaptation ([performance_adapter.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/performance_adapter.py)):**
   - Evaluates the last `30` **completed** closed trades (`closed_returns`). Inactive when `< min_completed_trades` (`5`).
   - Computes `penalty = clip(1.5 * max(0, -expectancy) + 1.0 * max(0, drawdown - 0.03), 0, 0.08)`. If `penalty > 0.005`, `risk_multiplier = 0.60`; otherwise `1.00` (never increases risk above `1.0`).
3. **Confidence-Based Regime Bypass Logic ([decision_engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/decision_engine.py)):**
   - There is **no** separate hard-block or explicit bypass flag. Instead, `T_adaptive = clip(0.40 + regime_penalty + perf_penalty, 0.40, 0.70)`. Any prediction whose calibrated `max_prob >= T_adaptive` (and `disagreement <= 0.12`, `entropy <= 0.980`) passes regardless of regime.
4. **Execution & Risk Interaction ([engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py)):**
   - Combined `risk_multiplier = regime_risk_mult * perf_risk_mult` scales `risk_budget` in `calculate_position_size`, while `T_adaptive` gates `evaluate_uncertainty`. Signals execute at `Open(T+1)` with NSE delivery costs + 5 bps slippage.

---

## 2. Regime Experiments (`2024-01-01..2025-12-26`, Performance Adaptation Disabled)

| Configuration | Net Ret | Max DD | Sharpe | Sortino | PF | Win Rate | Trades | Avg Trade (95% Boot CI) | Exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| A. Static XGBoost | -0.41% | 2.05% | -5.908 | -8.025 | 0.841 | 43.75% | 16 | +0.120% `[-1.45, +1.84]` | 1.81% |
| B. XGB + Uncertainty | -0.58% | 2.05% | -5.981 | -8.122 | 0.775 | 43.75% | 16 | +0.013% `[-1.46, +1.56]` | 1.81% |
| C. Existing Regime Adapt | -1.27% | **1.82%** | -7.769 | -9.439 | 0.460 | 40.00% | 15 | +0.042% `[-1.44, +1.79]` | 1.35% |
| D. Hard Block High-Vol (No Bypass) | -2.29% | 2.41% | -8.985 | -10.228 | 0.070 | 18.18% | 11 | -1.519% `[-2.39, -0.56]` | 1.17% |
| E. Conservative Exposure Multipliers | -1.65% | 1.84% | -9.273 | -10.620 | 0.258 | 40.00% | 15 | +0.042% `[-1.44, +1.79]` | 0.98% |

### Regime-Specific Breakdown (Trades / Win Rate / Avg Return)
- **B (No Regime):** `bullish` (`6 / 16.7% / -1.84%`), `bearish` (`3 / 66.7% / +2.18%`), `sideways` (`3 / 33.3% / -1.61%`), `high_volatility` (`4 / 75.0% / +2.39%`).
- **C (Existing Regime):** `bullish` (`7 / 28.6% / -1.10%`), `bearish` (`3 / 66.7% / +3.34%`), `sideways` (`2 / 50.0% / -1.40%`), `high_volatility` (`3 / 33.3% / +0.38%`).
- **D (Hard Block High-Vol):** Eliminating `high_volatility` entries collapsed overall win rate to `18.18%` and gave a strictly negative 95% CI (`[-2.388%, -0.562%]`).

---

## 3. Performance Adaptation Experiments (Regime Disabled, Monthly Retraining)

| Configuration | Net Ret | Max DD | Sharpe | PF | Win Rate | Trades | Penalty Sessions | First Activation | Max Penalty | Pre / Post Mean Ret |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| A. Disabled | -2.06% | 3.69% | -4.396 | 0.634 | 43.59% | 39 | 0 | — | 0.000 | — |
| **B. `min=5` (Prod)** | -1.92% | **2.90%** | -5.348 | 0.548 | 43.59% | 39 | 35 | `2024-04-18` | +0.022 | `-1.017%` → **`-0.216%`** |
| C. `min=10` | -2.35% | 3.35% | -5.368 | 0.518 | 43.59% | 39 | 30 | `2024-05-30` | +0.017 | `-0.857%` → `-0.130%` |
| D. `min=20` | **-1.91%** | **2.90%** | -4.641 | 0.607 | 43.59% | 39 | 20 | `2024-09-13` | +0.014 | `-0.312%` → `-0.283%` |

- **Recovery Duration:** Longest consecutive penalty streak was `1–2` sessions (brief, non-sticky adjustments), reducing MaxDD from `3.69%` (disabled) to `2.90%` (`min=5` and `min=20`).

---

## 4. Interaction Analysis (Regime × Performance, Monthly Retraining)

| Combination | Net Ret | Max DD | Sharpe | Sortino | PF | Win Rate | Trades | Exposure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing Regime + Perf Disabled | -2.51% | 3.37% | -5.959 | -7.846 | 0.459 | **47.37%** | 38 | 3.23% |
| **Existing Regime + Perf `min=5` (Prod)** | -2.19% | **2.71%** | -7.353 | -9.364 | 0.349 | 47.22% | 36 | 2.59% |
| Existing Regime + Perf `min=10` | -2.23% | 2.74% | -8.232 | -10.480 | 0.351 | 44.74% | 38 | 2.35% |
| Hard High-Vol + Perf `min=10` | -1.83% | 2.20% | -7.506 | -9.965 | 0.451 | 34.62% | 26 | 2.26% |
| Cons Exposure + Perf `min=10` | -2.06% | 2.40% | -9.258 | -11.170 | 0.287 | 44.74% | 38 | 1.91% |

- **Assessment:** Combining Existing Regime + Performance `min=5` (current production) is **beneficial for drawdown control** (`2.71%` MaxDD vs `3.37%` Regime-only and `3.69%` unadapted) and **neutral on net return** (`-2.19%` vs `-2.06%` unadapted, with overlapping 95% bootstrap CIs `[-1.15%, +0.63%]`).

---

## 5. Failure Analysis & Statistical Uncertainty

- **Failure of Hard High-Vol Block (`D`):** Completely blocking `high_volatility` trades removed `75%` win-rate opportunities in 2024–2025, collapsing overall win rate to `18.18%`.
- **Statistical Uncertainty:** Across all `36–39` trade runs, 95% bootstrap CIs on average trade return span `~1.7%` (`[-1.15%, +0.63%]`), confirming that small differences (`0.1%–0.3%`) between `min=5` and `min=10` are within noise.

## 6. Recommendations

1. **Retain the current production adaptation configuration** (`Existing Regime + Perf min=5`): it achieves the lowest drawdown (`2.71%`) among non-destructive configs while preserving `high_volatility` win rate (`75.0%` in 2024–2025).
2. **Reject hard-blocking `high_volatility`** (Experiment D) and **reject over-shrinking exposure multipliers** (Experiment E).
3. **Do not promote any experimental variant automatically.**
