# Phase 19 — Decision and Execution Attribution Report

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, model architecture, risk limits, holding period (`7` sessions), and historical `data/reports/*` files were **preserved completely unchanged**. All analyses used the corrected `label_maturity_date`-aware monthly retraining engine strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`, `492` sessions)**.

---

## 1. Executive Summary

1. **Primary Bottleneck Identified (Confidence Gate, Not Entropy Alone):** Under temperature scaling, turning off the entropy gate completely (`max_entropy = 1.000`) only raised trades from `8 → 10` (`409 / 492` sessions still rejected by `max_prob < T_adaptive`), because calibrated probabilities center around `0.38`.
2. **Primary Loss Driver Identified (Stops & Overnight Entry Gap, Not `ml_sell` Exits):** Under production `isotonic_prod` (`43` trades, `-₹2,033.14` net PnL):
   - **`ml_sell` / time-limit exits (`27` trades):** **`74.1%` win rate, `+₹1,229.98` net PnL.**
   - **`stop_intraday` (`14` trades) + `stop_gap_down` (`2` trades):** **`-₹3,263.12` combined net PnL.**
   - **Transaction Costs + Slippage:** `₹1,462.74` (dominated by STT `₹760.22` and slippage `₹380.11`).
   - **Entry Delay (`Close(T)` → `Open(T+1) + 5 bps`):** Averaged **`+38.53 bps`** unfavorable drift.
3. **Hypothetical Rejected BUY Signals (Temperature, Non-Portfolio):** The `280` rejected `BUY` argmax signals had a hypothetical `+0.458%` gross / `+0.087%` net 5-session return (`53.21%` WR), indicating temperature scaling rejected positive-expectancy signals due to fixed threshold mismatch.

---

## 2. Signal Rejection Analysis (`2024–2025`, Fixed Pre-2024 Initial Ensemble)

*Hypothetical rejected-signal outcomes below are **not** actual portfolio performance.*

| Metric | Isotonic (`ent <= 0.980`, `thr=0.40`) | Temperature (`ent <= 0.980`, `thr=0.40`) |
|---|---:|---:|
| Total `BUY` `argmax` Signals | 56 | 280 |
| Accepted `BUY` Signals | 54 | 0 |
| Rejected `BUY` Signals | 2 | 280 |
| Rejected by Entropy Gate | 1 | 280 |
| Rejected by Confidence Gate | 2 | 280 |
| Rejected by Disagreement Gate | 0 | 0 |
| Hyp. Mean Gross 5d Return | -1.016% | +0.458% |
| Hyp. Mean Net 5d Return (`-0.37%` RT) | -1.386% | +0.087% |
| Hyp. Win Rate | 50.00% | 53.21% |
| Hyp. Mean MFE (7d) | +2.142% | +2.674% |
| Hyp. Mean MAE (7d) | -2.606% | -2.190% |
| Hyp. Would Hit `2× ATR` Stop | 50.00% | 20.71% |

---

## 3. Entropy Gate Experiments (`temperature` Scaling, `thr=0.40`, Monthly Retraining)

| `max_entropy` | Signals (`B/S`) | Rej (Entropy) | Rej (Conf) | Trades | Net Ret | Max DD | PF | Win Rate | Avg Trade | Exposure | False HC | `B=10` Net Ret 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.970 | 8 | 400 | 408 | 7* | -1.66% | 1.66% | 0.003 | 14.29% | -1.957% | 0.59% | 17 | `[-3.47%, -0.25%]` |
| 0.980 (Prod) | 11 | 363 | 403 | 8* | -1.42% | 1.55% | 0.072 | 25.00% | -1.395% | 0.80% | 17 | `[-3.22%, +0.03%]` |
| 0.985 | 12 | 342 | 408 | 9* | -1.72% | 1.85% | 0.058 | 11.11% | -1.571% | 0.91% | 17 | `[-3.96%, -0.04%]` |
| 0.990 | 14 | 299 | 409 | 10* | -1.83% | 1.96% | 0.055 | 10.00% | -1.622% | 1.01% | 17 | `[-4.01%, -0.16%]` |
| 0.995 | 14 | 219 | 409 | 10* | -1.83% | 1.96% | 0.055 | 10.00% | -1.622% | 1.01% | 17 | `[-4.01%, -0.16%]` |
| 1.000 (Off) | 14 | 0 | 409 | 10* | -1.83% | 1.96% | 0.055 | 10.00% | -1.622% | 1.01% | 17 | `[-4.01%, -0.16%]` |

*\*Flagged as insufficient sample size (`< 20` executed trades).*

---

## 4. Trade Attribution (`2024–2025`, Monthly Retraining)

### By Exit Reason
| Configuration | Exit Reason | Trades | Win Rate | Net PnL (₹) | Avg Hold (d) |
|---|---|---:|---:|---:|---:|
| `isotonic_prod` | `ml_sell` / time-limit | 27 | **74.1%** | **+₹1,229.98** | 4.37 |
| `isotonic_prod` | `stop_intraday` | 14 | 14.3% | -₹2,622.16 | 2.93 |
| `isotonic_prod` | `stop_gap_down` | 2 | 0.0% | -₹640.96 | 2.00 |
| `temp_no_entropy` | `ml_sell` / time-limit | 4 | 25.0% | -₹261.02 | 5.00 |
| `temp_no_entropy` | `stop_intraday` | 5 | 0.0% | -₹1,075.27 | 4.60 |
| `temp_no_entropy` | `stop_gap_down` | 1 | 0.0% | -₹498.20 | 1.00 |

### By Market Regime
| Configuration | `bullish` (n / WR / Net) | `bearish` (n / WR / Net) | `sideways` (n / WR / Net) | `high_volatility` (n / WR / Net) |
|---|---|---|---|---|
| `isotonic_prod` | `15 / 33.3% / -₹1,269.81` | `5 / 40.0% / -₹366.73` | `10 / 50.0% / -₹383.88` | **`13 / 76.9% / -₹12.72`** (`+₹158.30` gross) |
| `temp_no_entropy` | `7 / 14.3% / -₹1,465.71` | `1 / 0.0% / -₹121.67` | `2 / 0.0% / -₹247.11` | `0 / — / ₹0.00` |

---

## 5. Execution Attribution

| Metric | `isotonic_prod` (`43` trades) | `temp_no_entropy` (`10` trades) |
|---|---:|---:|
| Gross PnL | -₹941.97 | -₹1,491.35 |
| Total Transaction Costs | ₹1,462.74 (STT: ₹760.22, Slippage: ₹380.11, Brokerage: ₹228.06) | ₹459.94 (STT: ₹233.63, Slippage: ₹116.82, Brokerage: ₹70.09) |
| Net PnL | -₹2,033.14 | -₹1,834.49 |
| Mean Entry Delay (`Close(T) → Fill`) | **+38.53 bps** | **+27.84 bps** |
| Mean Exit vs `Open(T+6)` | +0.205% | -0.165% |

- **Measured Finding:** Statutory charges + slippage (`₹1,462.74`) exceed gross prediction loss (`-₹941.97`) in `isotonic_prod`. Delayed next-open entry (`+38.53 bps` average adverse gap + slippage) further erodes expected 5-session returns.

---

## 6. Statistical Validation & Hypotheses

- **Measured Result:** All `temperature` entropy-sweep configurations have `< 20` executed trades (`7–10`), flagged as **insufficient statistical power**. Block-bootstrap 95% CIs (`B=5, 10, 20`) are strictly negative for `ent=0.970, 0.990, 0.995, 1.000`.
- **Hypothesis (Supported):** Tight `2× ATR` intraday stops (`-₹2,622.16` across `14` trades in `isotonic_prod`) cut trades prematurely before the 5-session label horizon (`2.93d` avg hold vs `4.37d` for profitable `ml_sell` exits).
- **Hypothesis (Supported):** Switching from `isotonic` to `temperature` **cannot** be evaluated purely via entropy relaxation; it requires lowering `base_confidence_threshold` below `0.37` (or switching to a relative margin `P_buy - P_sell` rule).

---

## 7. Limitations

- Single-equity scope (`RELIANCE.NS`) limits statistical power (`7–43` trades over 2 years).
- Hypothetical rejected-signal returns assume constant friction and do not model portfolio cash contention.
- No production settings were modified per Phase 19 restrictions.

## 8. Recommended Next Experiments

1. **Test wider stop distances (`2.5×` / `3.0× ATR`)** on pre-2026 validation data to check whether `stop_intraday` whipsaws (`-₹2,622.16`) can be reduced without increasing max drawdown beyond `4%`.
2. **Test a relative probability-margin gate (`P_buy - P_sell > delta`)** with `temperature` scaling so calibration accuracy (`ECE = 0.028`) is preserved without starving trade count.
3. **Expand to a multi-stock NSE basket** (`HDFCBANK.NS`, `INFY.NS`, `TCS.NS`) to achieve `> 100` out-of-sample trades for statistically meaningful evaluation.
