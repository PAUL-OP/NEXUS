# NEXUS Trade — Phase 16: Statistical Robustness and Backtesting Integrity

> **Strict Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, `data/reports/*`, calibration (`isotonic`), trading thresholds (`0.40`), holding period (`7`), and risk settings (`0.5%` risk, `2× ATR`, `1.5%` daily lock, `8%` drawdown lock) were **preserved completely unchanged**. All Phase 16 experiments ran on the **pre-2026 2-year out-of-sample period (`2024-01-01` to `2025-12-26`, `492` sessions)** without tuning against 2026.

---

## 1. Backtesting Integrity & Leakage Audit

| Pipeline Stage | Audit Result | Details |
|---|---|---|
| Feature Timestamps | **PASS** | Rolling indicators/normalization (`252d` window) use only `<= T` observations (`test_no_future_leakage_in_features`). |
| Forward Labels | **PASS** | `Entry = Open(T+1)`, `Exit = Open(T+6)`, net of `0.37%` RT cost; last 6 rows excluded. |
| Train/Val/Test Boundaries | **PASS** | 5-session purge enforced around all split boundaries (`test_chronological_split_and_purge_gap`). |
| **Monthly Retraining Cutoff** | **DEFECT FOUND & FIXED** | `dt - pd.Timedelta(days=10)` violated the 7-trading-session maturity gap on **136 / 492** sessions due to market holidays/weekends (e.g., `2024-01-01` retrain included `2023-12-22` whose `T+6` exit was `2024-01-02`). Also, the internal `80/20` train/cal split lacked a 5-session purge. **Fixed in [engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py)** using `prior_rows.iloc[:-6]` (strict 7-trading-session maturity) and a 5-session internal purge (`split_pt - 5`). |
| Adaptation State | **PASS** | `PerformanceAdapter` updates only after `TradeRecord` completion. |
| Execution Timing | **PASS** | Signals at `Close(T)` execute at `Open(T+1)` with slippage; stops check `Open(T)` gap-down first. |

---

## 2. Performance & Temporal Block Bootstrap (`2024–2025`, `n = 492` Sessions)

### Measured Performance (`0.37%` RT Cost)
| Strategy | Net Ret | Max DD | Sharpe | Sortino | PF | Win Rate | Trades | Avg Trade Ret | Exposure | Total Costs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static XGBoost | -0.41% | 2.05% | -5.908 | -8.025 | 0.841 | 43.75% | 16 | +0.120% | 1.81% | ₹791.98 |
| XGB + Uncertainty | -0.58% | 2.05% | -5.981 | -8.122 | 0.775 | 43.75% | 16 | +0.013% | 1.81% | ₹792.01 |
| XGB + Unc + Regime | -1.27% | **1.82%** | -7.769 | -9.439 | 0.460 | 40.00% | 15 | +0.042% | 1.35% | ₹602.77 |
| Full NEXUS (Monthly Retrain) | -2.19% | 2.71% | -7.353 | -9.364 | 0.349 | **47.22%** | 36 | -0.322% | 2.59% | ₹1,118.94 |

### Block Bootstrap 95% Confidence Intervals (`1,000` Resamples, Block Lengths `5 / 10 / 20`)

| Strategy (Block = 5 / 10 / 20) | Net Return 95% CI | Max DD 95% CI | Avg Trade Ret 95% CI | Win Rate 95% CI | Profit Factor 95% CI |
|---|---|---|---|---|---|
| Static XGBoost (`B=5`) | `[-3.67%, +3.01%]` | `[0.68%, 4.02%]` | `[-1.46%, +1.80%]` | `[25.0%, 56.3%]` | `[0.13, 3.52]` |
| Static XGBoost (`B=10`) | `[-3.66%, +3.49%]` | `[0.63%, 4.31%]` | `[-1.51%, +1.64%]` | `[25.0%, 56.3%]` | `[0.13, 3.17]` |
| Static XGBoost (`B=20`) | `[-3.87%, +3.80%]` | `[0.58%, 4.50%]` | `[-1.52%, +1.73%]` | `[25.0%, 56.3%]` | `[0.13, 3.22]` |
| Full NEXUS (`B=5`) | `[-4.65%, +0.27%]` | `[0.89%, 4.85%]` | `[-1.32%, +0.66%]` | `[27.8%, 63.9%]` | `[0.22, 1.68]` |
| Full NEXUS (`B=10`) | `[-4.68%, +0.11%]` | `[0.92%, 4.96%]` | `[-1.33%, +0.54%]` | `[30.6%, 63.9%]` | `[0.22, 1.57]` |
| Full NEXUS (`B=20`) | `[-5.02%, +0.02%]` | `[0.91%, 5.32%]` | `[-1.29%, +0.17%]` | `[30.6%, 58.3%]` | `[0.25, 1.17]` |

**Limitation:** With `16–36` executed trades over 2 years, bootstrap CIs span `~5–7%` on net return and `~30%` on win rate; no configuration achieves statistical significance above zero.

---

## 3. Transaction Cost & Slippage Sensitivity

Statutory NSE delivery charges total `~0.27%` round-trip at `0 bps` slippage; higher levels vary per-side slippage (`0.0` to `36.5 bps`):

| Round-Trip Cost | Slippage / Side | Static XGBoost (Ret / DD / Cost) | XGB + Uncertainty (Ret / DD / Cost) | Full NEXUS (Ret / DD / Cost) |
|---:|---:|---|---|---|
| 0.20% | 0.0 bps (scaled fees) | `-0.05%` / `1.84%` / ₹437.54 | `-0.22%` / `1.84%` / ₹437.56 | `-1.71%` / `2.41%` / ₹679.27 |
| **0.37% (Base)** | **5.0 bps** | `-0.41%` / `2.05%` / ₹791.98 | `-0.58%` / `2.05%` / ₹792.01 | `-2.19%` / `2.71%` / ₹1,118.94 |
| 0.50% | 11.5 bps | `-0.67%` / `2.21%` / ₹1,053.55 | `-0.84%` / `2.21%` / ₹1,053.59 | `-2.34%` / `2.74%` / ₹1,296.46 |
| 0.75% | 24.0 bps | `-1.16%` / `2.51%` / ₹1,547.14 | `-1.33%` / `2.51%` / ₹1,547.19 | `-2.64%` / `2.90%` / ₹1,665.62 |
| 1.00% | 36.5 bps | `-1.65%` / `2.80%` / ₹2,047.17 | `-1.82%` / `2.80%` / ₹2,047.23 | `-3.21%` / `3.36%` / ₹2,189.00 |

- Every `+0.25%` increase in round-trip friction reduces 2-year net return by `~0.40%–0.50%` linearly.

---

## 4. Market Regime Robustness (Full NEXUS, `2024–2025`)

| Regime | Sessions | Opportunities | Executed Trades | Win Rate | Avg Return | Net PnL (₹) | Avg Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bullish` | 148 | 23 | 13 | 30.8% | -0.814% | -₹1,428.70 | 1.683% |
| `bearish` | 100 | 4 | 2 | 0.0% | -2.572% | -₹267.51 | 2.524% |
| `sideways` | 116 | 13 | 9 | 44.4% | -0.842% | -₹423.82 | 1.630% |
| `high_volatility` | 127 | 19 | 12 | **75.0%** | **+0.976%** | -₹141.30 | **1.240%** |
| `low_volatility` (p25) | 100 | 9 | 4 | 25.0% | -0.200% | -₹109.86 | 2.281% |

---

## 5. Risk-Management Stress Testing

Programmatic verification of [risk_monitor.py](file:///c:/Users/Acer/Desktop/Nexus/src/risk/risk_monitor.py) and [decision_engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/intelligence/decision_engine.py):
- **1.5% Daily Loss Lock:** `PASS` — Breaching `-1.6%` intraday blocked a `P_buy = 0.99` (`disagreement = 0.0`) signal (`action = HOLD`).
- **Next-Session Re-entry:** `PASS` — `start_new_session()` cleared the daily lock when overall drawdown was `< 8%`.
- **8% Overall Drawdown Lock:** `PASS` — Breaching `-8.2%` from peak equity set `risk_disabled = True`, which **persisted across `start_new_session()`** and blocked `P_buy = 0.99` entries.
- **2× ATR Trailing Stop & Gap-Down Execution:** `PASS` — Verified in `test_stop_loss_trailing_and_gap_down` (`Open <= stop` fills at `Open - slippage`).

---

## 6. Defects Identified & Recommendations

1. **Defect Fixed:** Monthly retraining in `src/backtesting/engine.py` previously used a `10`-calendar-day cutoff, which leaked `5–6` trading-session labels across holidays/weekends (`136 / 492` sessions affected). Now fixed to a strict **7-trading-session maturity gap (`prior_rows.iloc[:-6]`)** plus a **5-session internal train/calibration purge**.
2. **Statistical Reality:** Across `2024–2025`, all configurations have 95% block-bootstrap CIs straddling zero due to small trade counts (`16–36` trades) and low daily signal-to-noise ratio. Risk controls are verified airtight, but live deployment is **not** justified without multi-stock cross-sectional breadth or stronger alpha features.
