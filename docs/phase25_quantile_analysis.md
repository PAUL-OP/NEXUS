# Phase 25 — Multi-Horizon Quantile Estimator Validation

> **Evaluation Data:** `2024–2025` (**previously examined validation data**). Nominal target coverage is **80.0%** (`q10` to `q90`).

## Horizon 5-Session Conditional Coverage (Representative Trading Horizon)

| Stock | `n` | Overall Cov | Under / Over | Mean / Med Width | Pinball (`q10/q50/q90`) | Width–`\|Err\|` `ρ` | `2024` / `2025` Cov | `Low-Vol` / `High-Vol` Cov |
|---|---:|---:|---:|---|---|---:|---|---|
| `RELIANCE.NS` | 486 | 78.60% | `11.9% / 9.5%` | `7.43% / 7.05%` | `0.563 / 1.184 / 0.569` | +0.111 | `80.9% / 76.3%` | `76.0% / 80.9%` |
| `HDFCBANK.NS` | 486 | 80.66% | `10.1% / 9.3%` | `7.13% / 6.86%` | `0.581 / 1.063 / 0.494` | +0.125 | `73.6% / 87.9%` | `81.1% / 77.5%` |
| `INFY.NS` | 486 | 72.84% | `11.1% / 16.1%` | `7.37% / 7.18%` | `0.648 / 1.338 / 0.588` | +0.082 | `72.4% / 73.3%` | `73.7% / 66.5%` |
| `TCS.NS` | 486 | 71.40% | `12.8% / 15.8%` | `6.24% / 6.09%` | `0.570 / 1.222 / 0.559` | +0.081 | `68.3% / 74.6%` | `70.9% / 69.6%` |
| `ICICIBANK.NS` | 486 | 76.75% | `10.5% / 12.8%` | `6.41% / 6.62%` | `0.431 / 1.095 / 0.505` | +0.048 | `76.0% / 77.5%` | `78.6% / 77.9%` |

## Cross-Horizon Range (`1d, 3d, 5d, 10d`)
- **1d:** Coverage `79.6%–86.7%` (well calibrated; `width_vs_err_rho: +0.019 to +0.116`).
- **3d:** Coverage `74.2%–81.8%` (`width_vs_err_rho: +0.046 to +0.212`).
- **5d:** Coverage `71.4%–80.7%` (`INFY`/`TCS` under-cover in high-volatility at `66.5%–69.6%`).
- **10d:** Coverage `69.9%–77.8%` (`INFY` high-vol **`61.3%`**, `RELIANCE` high-vol **`67.9%`**, `width_vs_err_rho` collapses to `-0.124..+0.075`).

## Key Finding

The quantile estimator provides useful **short-horizon (1–5d)** conditional uncertainty ordering (`ρ > 0` on 5/5 stocks at 1d, 3d, and 5d), but degrades at `10d` and undercovers during high-volatility regimes on IT stocks (`INFY.NS`, `TCS.NS`).
