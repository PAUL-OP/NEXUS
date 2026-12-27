# Phase 21 — ATR Robustness and Multi-Stock Generalization Report

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, model architecture, `0.5%` risk per trade, `7`-session holding period, and historical `data/reports/*` files were **preserved unchanged**. Additional stock data was cached separately under `data/cache/phase21/`. All evaluations used the corrected `label_maturity_date`-aware monthly retraining engine strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`)**.

---

## 1. Executive Summary

1. **Cross-Stock Robustness of `2.5× ATR` vs `2.0× ATR` (Confirmed 5/5 Stocks):** Moving from `2.0×` to `2.5× ATR` improved **net return (5/5 stocks)**, **max drawdown (5/5)**, **win rate (5/5)**, **stop-loss count (5/5)**, **gap-down exits (`15 → 4` total)**, and **profit factor (4/5)** across the pre-registered NSE basket (`RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`).
2. **Equal-Weight 5-Stock Portfolio:** `2.5× ATR` lowered portfolio loss from `-1.50% → -1.09%`, MaxDD from `1.81% → 1.32%`, and raised median PF (`0.523 → 0.564`) and median win rate (`38.46% → 41.67%`).
3. **Critical Generalization Finding (Negative Net Expectancy):** All **5/5 stocks** and **all 3 ATR multipliers** have **negative net returns** and **strictly negative correlated block-bootstrap 95% CIs** (`2.5× ATR`, `B=10`: `[-2.23%, -0.07%]`). While `2.5× ATR` is robustly better than `2.0× ATR`, the current five-factor XGBoost signal does **not** yet generate positive net alpha after NSE equity delivery costs (`0.37%` RT).

---

## 2. Regime-Based ATR Comparison (`RELIANCE.NS`, `2024–2025`)

| Stop | Regime | Trades | Win Rate | Avg Trade | Net PnL (₹) | Stops | Gap-Downs | Avg Hold (d) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2.0×` | `bullish` | 15 | 33.3% | -0.595% | -₹1,269.81 | 5 | 1 | 3.40 |
| `2.0×` | `bearish` | 5 | 40.0% | -1.462% | -₹366.73 | 3 | 0 | 2.60 |
| `2.0×` | `sideways` | 10 | 50.0% | -0.793% | -₹383.88 | 5 | 1 | 4.50 |
| `2.0×` | `high_volatility` | 13 | 76.9% | +1.105% | -₹12.72 | 3 | 0 | 4.15 |
| `2.5×` | `bullish` | 14 | 35.7% | -0.857% | -₹1,372.01 | 4 | 0 | 3.64 |
| `2.5×` | `bearish` | 3 | 66.7% | -0.888% | -₹86.85 | 1 | 0 | 2.67 |
| `2.5×` | `sideways` | 9 | 55.6% | -0.195% | -₹15.31 | 1 | 0 | 5.67 |
| `2.5×` | `high_volatility` | 14 | 71.4% | +0.537% | -₹171.65 | 4 | 0 | 4.36 |
| `3.0×` | `bullish` | 12 | 41.7% | -0.876% | -₹796.47 | 4 | 0 | 4.17 |
| `3.0×` | `bearish` | 4 | 100.0% | +1.129% | +₹132.71 | 0 | 0 | 3.75 |
| `3.0×` | `sideways` | 8 | 50.0% | -0.332% | -₹158.90 | 0 | 0 | 6.38 |
| `3.0×` | `high_volatility` | 13 | 61.5% | -0.390% | -₹612.13 | 3 | 0 | 4.69 |

---

## 3. Position-Sizing & Risk Audit

- **Intended Risk per Trade:** `Risk Budget = 0.5% × Equity` (`₹500` on `₹1,00,000`).
- **Share Quantity Formula:** `floor(Risk Budget / (atr_mult × ATR))`, bounded by `95%` max exposure and available cash.
- **Why Exposure Decreases with Wider Stops:** Increasing `atr_mult` from `2.0× → 2.5× → 3.0×` increases the denominator (`stop_distance`) by `25%–50%`, proportionally shrinking share count and average portfolio exposure (`RELIANCE`: `2.94% → 2.48% → 1.91%`).
- **Worst Realized Single-Trade Loss (% of Initial ₹1,00,000 Capital):**
  - `HDFCBANK.NS`: `-0.882%` (`2.0×`, gap-down), `-0.714%` (`2.5×`), `-0.588%` (`3.0×`) — confirms gap-down openings can exceed the planned `0.5%` risk budget, though wider stops reduce position size and therefore dollar gap exposure.
  - `RELIANCE.NS`: `-0.522%` (`2.0×`), `-0.498%` (`2.5×`), `-0.401%` (`3.0×`).

---

## 4. Multi-Stock NSE Evaluation (`2024–2025`, Pre-Registered Basket)

### A. Individual Stock Results
| Stock | `2.0×` Ret / DD / PF / WR / Trades | `2.5×` Ret / DD / PF / WR / Trades | `3.0×` Ret / DD / PF / WR / Trades |
|---|---|---|---|
| `RELIANCE.NS` | -1.97% / 2.73% / 0.523 / 51.2% / 43 | **-1.59% / 2.20% / 0.564 / 55.0% / 40** | -1.39% / 1.81% / 0.453 / 56.8% / 37 |
| `HDFCBANK.NS` | -1.79% / 2.08% / 0.696 / 42.9% / 42 | -1.15% / 1.46% / 0.728 / 46.2% / 39 | **-0.96% / 1.22% / 0.743 / 51.3% / 39** |
| `INFY.NS` | -1.42% / 2.69% / 0.655 / 32.3% / 31 | -0.99% / 1.90% / 0.662 / 33.3% / 30 | **-0.73% / 1.48% / 0.693 / 33.3% / 30** |
| `TCS.NS` | -1.30% / 1.55% / 0.471 / 38.5% / 26 | -0.83% / 1.03% / 0.510 / 41.7% / 24 | -0.64% / 0.90% / 0.540 / 42.1% / 19* |
| `ICICIBANK.NS` | -1.22% / 1.42% / 0.435 / 28.6% / 21 | -1.07% / 1.19% / 0.316 / 30.0% / 20 | -1.17% / 1.27% / 0.242 / 31.6% / 19* |

*\*Flagged as insufficient sample size (`< 20` trades).*

### B. Aggregate Equal-Weight Portfolio & Cross-Stock Distribution
| Stop Mult | Port Net Ret | Port Max DD | Total Trades | Median Stock Ret (`Min..Max`) | Median DD | Median PF | Median WR | `B=5` CI | `B=10` CI | `B=20` CI |
|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|
| `2.0×` | -1.50% | 1.81% | 163 | -1.42% (`-1.97%..-1.22%`) | 2.08% | 0.523 | 38.46% | `[-2.86%, -0.16%]` | `[-2.98%, -0.21%]` | `[-3.09%, -0.34%]` |
| **`2.5×`** | **-1.09%** | **1.32%** | **153** | **-1.07% (`-1.59%..-0.83%`)** | **1.46%** | **0.564** | **41.67%** | `[-2.21%, -0.04%]` | `[-2.23%, -0.07%]` | `[-2.27%, -0.25%]` |
| `3.0×` | -0.95% | 1.14% | 144 | -0.96% (`-1.39%..-0.64%`) | 1.27% | 0.540 | 42.11% | `[-1.80%, -0.09%]` | `[-1.86%, -0.12%]` | `[-1.83%, -0.27%]` |

*Bootstrap resampled date-aligned daily portfolio returns so cross-stock correlation is fully preserved.*

---

## 5. Transaction-Cost Stress Test (`RELIANCE.NS`, `2024–2025`)

| Scenario | `2.0×` Ret / DD / PF | `2.5×` Ret / DD / PF | `3.0×` Ret / DD / PF |
|---|---|---|---|
| Base (`0.37%` RT) | -1.97% / 2.73% / 0.523 | **-1.59% / 2.20% / 0.564** | -1.39% / 1.81% / 0.453 |
| Moderate (`0.55%` RT) | -2.44% / 2.91% / 0.404 | **-1.81% / 2.23% / 0.468** | -1.56% / 1.81% / 0.298 |
| High (`0.85%` RT) | -2.71% / 2.94% / 0.222 | **-2.19% / 2.41% / 0.254** | -1.82% / 1.95% / 0.277 |

---

## 6. Limitations

- **Survivorship Bias:** The 5-stock basket consists of current NIFTY 50 bellwethers; historical delisted/demoted constituents were not included.
- **No Positive Net Alpha:** All 5 stocks had negative net returns after `0.37%` RT delivery costs over `2024–2025`.
- **Single-Sector Concentration:** Banking (`2`) and IT (`2`) represent 80% of the basket.

## 7. Final Recommendation

- **`2.5× ATR` generalizes robustly over `2.0× ATR`** (5/5 stocks improved on return, MaxDD, win rate, and stop frequency; 4/5 improved on PF; total gap-downs fell `15 → 4`).
- **Keep production config unchanged for now** per Phase 21 restrictions. Before deploying live capital or promoting any parameter, focus future work on **higher-signal feature engineering / longer horizons** (e.g., 10–20 trading sessions where expected move clearly exceeds NSE delivery friction of `0.37%` RT).
