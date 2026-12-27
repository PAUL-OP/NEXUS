# Phase 20 — Stop-Loss Optimization and Decision-Gate Experiments

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, model architecture, training procedure, and historical `data/reports/*` files were **preserved unchanged**. All experiments used the corrected `label_maturity_date`-aware monthly retraining engine strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`, `492` sessions)**.

---

## 1. Accounting Reconciliation (Exact Cash-Flow Verification)

| Line Item | Amount (₹) | Notes |
|---|---:|---|
| Portfolio Total PnL (`final_equity - 100,000`) | **-1,966.77** | Mark-to-market at `2025-12-26` close |
| Sum of Closed Trades `net_pnl` (`43` trades) | **-2,033.14** | Exact cash-flow `exit_inflow - entry_outflow` |
| Open Position at End (`11` shares @ `₹1,559.20`) | **+66.37** | Unrealized PnL net of entry charges (`-2,033.14 + 66.37 = -1,966.77`) |
| Sum of Closed Trades `gross_pnl` (slipped fills) | -941.97 | Computed as `(fill_exit - fill_entry) * qty` (slippage **embedded**) |
| Sum of Closed Trades `total_costs` (incl. slippage) | 1,462.74 | Statutory charges (`1,091.16`) + slippage (`371.58`) |
| Sum of Closed Trades Statutory Charges Only | 1,091.16 | Brokerage + STT + Exchange + SEBI + GST + Stamp Duty |
| Sum of Closed Trades Slippage Only | 371.58 | `5 bps` per side across `43` closed trades |
| Naive Diff `(gross_slipped - total_costs) - net_pnl` | **-371.57** | **Double-counts slippage** |
| **Reconciled Diff `(gross_slipped - statutory) - net_pnl`** | **+0.01** | **Exact match (1 paisa rounding)** |

**Explanation of the Phase 19 `₹371.57` Discrepancy:** In [engine.py](file:///c:/Users/Acer/Desktop/Nexus/src/backtesting/engine.py), `net_pnl` is computed directly from cash flows (`exit_inflow - entry_outflow`) and deducts **brokerage, STT, exchange charges, GST, stamp duty, and slippage EXACTLY ONCE**. However, the display field `gross_pnl` used slipped fill prices (`Open * (1 ± 5 bps)`), while `total_costs` also included slippage (`₹371.58`). Subtracting `total_costs` from slipped `gross_pnl` double-counted slippage by **`₹371.57`**. Accounting **reconciles to `₹0.01`**.

---

## 2. ATR Stop-Loss Comparison (`isotonic`, `2024–2025`, `492` Sessions)

*Note on Position Sizing:* Because `quantity = floor(risk_budget / (atr_mult * atr))`, widening the ATR stop keeps **rupee risk per trade constant at `0.5%`** while reducing share count and average market exposure.

| Stop Mult | Net Ret | Max DD | PF | Win Rate | Trades | Avg Trade | Avg Hold | Exp % | Stops (`n` / PnL) | Gap-Downs (`n` / PnL) | MFE / MAE | `B=10` Net Ret 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| **2.0× (Prod)** | -1.97% | 2.73% | 0.523 | 51.16% | 43 | -0.228% | 3.79d | 2.94% | `16` / -₹3,263.12 | `2` / -₹640.96 | `+1.93% / -1.30%` | `[-4.99%, +1.00%]` |
| **2.5×** | **-1.59%** | **2.20%** | **0.564** | **55.00%** | 40 | **-0.223%** | 4.28d | 2.48% | `10` / -₹2,539.83 | **`0` / ₹0** | `+1.93% / -1.57%` | `[-4.28%, +0.95%]` |
| 3.0× | -1.39% | 1.81% | 0.453 | 56.76% | 37 | -0.371% | 4.78d | 1.91% | `7` / -₹1,501.76 | `0` / ₹0 | `+1.82% / -1.99%` | `[-3.07%, +0.32%]` |

- **Observation:** `2.5× ATR` strictly dominates `2.0× ATR` on net return (`-1.59%` vs `-1.97%`), MaxDD (`2.20%` vs `2.73%`), PF (`0.564` vs `0.523`), win rate (`55.0%` vs `51.16%`), and average trade return (`-0.223%` vs `-0.228%`), while cutting stop-outs from `16 → 10` (`2 → 0` gap-downs). `3.0× ATR` lowers exposure further (`1.91%`) but degrades PF (`0.453`) and avg trade return (`-0.371%`).

---

## 3. Probability-Margin Gate (`temperature`, `P_buy - P_sell > delta`)

### A. With Existing Adaptive & Uncertainty Gates (`ent <= 0.980`, `thr=0.40`)
| `delta` | Accepted / Rejected | Trades | Net Ret | Max DD | PF | Win Rate | Avg Trade | Exp % | False HC | `B=10` Net Ret 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.05 | `10 / 72` | 10* | -1.64% | 1.74% | 0.108 | 30.00% | -1.111% | 1.28% | 17 | `[-3.65%, +0.07%]` |
| 0.10 | `9 / 22` | 9* | -1.16% | 1.65% | 0.147 | 33.33% | -0.876% | 1.19% | 17 | `[-3.05%, +0.21%]` |
| 0.15 | `6 / 7` | 6* | -0.86% | 1.51% | 0.205 | 33.33% | -0.963% | 0.61% | 17 | `[-2.52%, +0.39%]` |
| 0.20 | `4 / 0` | 4* | -0.49% | 1.09% | 0.428 | 50.00% | -0.807% | 0.54% | 17 | `[-1.68%, +0.48%]` |

### B. Isolated Margin Gate (`disagreement <= 0.12` Only)
| `delta` | Accepted / Rejected | Trades | Net Ret | Max DD | PF | Win Rate | Avg Trade | Exp % | False HC | `B=10` Net Ret 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.05 | `34 / 0` | 34 | -3.24% | 4.04% | 0.463 | 44.12% | -0.643% | 3.93% | 17 | `[-7.13%, +0.46%]` |
| 0.10 | `16 / 0` | 16* | -1.91% | 2.54% | 0.358 | 31.25% | -0.956% | 2.18% | 17 | `[-4.90%, +0.39%]` |
| 0.15 | `7 / 0` | 7* | -0.81% | 1.52% | 0.304 | 28.57% | -0.757% | 0.75% | 17 | `[-2.67%, +0.65%]` |
| 0.20 | `4 / 0` | 4* | -0.49% | 1.09% | 0.428 | 50.00% | -0.807% | 0.54% | 17 | `[-1.68%, +0.48%]` |

*\*Flagged as insufficient sample size (`< 20` executed trades).*

---

## 4. Controlled Interaction Experiment (`2.5× ATR` × Isolated Margin `delta = 0.10`)

| Configuration | Trades | Net Ret | Max DD | PF | Win Rate | Avg Trade | Exp % | `B=10` Net Ret 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2.5× ATR` + Isolated Margin (`0.10`) | 16* | -1.44% | 2.02% | 0.402 | 31.25% | -0.824% | 2.01% | `[-3.88%, +0.48%]` |

- Adding `2.5× ATR` improves the margin gate (`-1.91% → -1.44%`, MaxDD `2.54% → 2.02%`, PF `0.358 → 0.402`), but remains worse per trade than **`isotonic + 2.5× ATR`** (`PF 0.564`, `55.0%` WR, `-0.223%` avg trade, `40` trades).

---

## 5. Limitations & Recommended Next Phase

- **Single-Stock Signal-to-Noise Ceiling:** Even with `2.5× ATR` stops and exact cash-flow accounting, every `2024–2025` configuration shows a negative net return (`-1.39%` to `-3.24%`) and 95% block-bootstrap CIs straddling zero.
- **Recommended Next Phase (Phase 21):** Keep production config unchanged for now, and run a **multi-stock NSE large-cap cross-sectional validation** (`RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`) comparing `2.0×` vs `2.5× ATR` stops under the corrected engine to test whether `2.5× ATR` generalizes across equities and whether the five-factor XGBoost signal has positive net alpha at larger sample size (`> 150` trades).
