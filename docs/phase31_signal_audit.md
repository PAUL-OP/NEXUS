# Phase 31 — Predictive Signal Audit

**Core Question:** Do the existing five factors predict *direction*, *magnitude*, *volatility*, or merely persistence?

---

## 1. Horizon IC Audit (`RELIANCE.NS`, Spearman `ρ` with BH-FDR `q`)

| Factor | 1d Dir `ρ` (`q`) | 3d Dir `ρ` (`q`) | 5d Dir `ρ` (`q`) | 10d Dir `ρ` (`q`) | 5d Vol `ρ` (`q`) | 10d Vol `ρ` (`q`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `factor_trend` | `-0.0052` (`0.900`) | `-0.0361` (`0.322`) | `-0.0521` (`0.174`) | **`-0.0768` (`0.037`)** | **`-0.1354` (`0.000`)** | **`-0.1682` (`0.000`)** |
| `factor_momentum` | `-0.0034` (`0.907`) | `-0.0382` (`0.322`) | `-0.0360` (`0.322`) | `-0.0522` (`0.174`) | **`-0.1363` (`0.000`)** | **`-0.1165` (`0.000`)** |
| `factor_volatility` | `-0.0192` (`0.610`) | `-0.0477` (`0.213`) | `-0.0588` (`0.134`) | **`-0.0785` (`0.037`)** | **`-0.2099` (`0.000`)** | **`-0.2637` (`0.000`)** |
| `factor_volume_pressure` | `-0.0245` (`0.542`) | `-0.0440` (`0.250`) | `-0.0162` (`0.637`) | `-0.0186` (`0.610`) | `-0.0611` (`0.051`) | `-0.0357` (`0.285`) |
| `factor_market_regime` | `-0.0238` (`0.542`) | `-0.0643` (`0.099`) | **`-0.0903` (`0.016`)** | **`-0.1168` (`0.001`)** | **`-0.1922` (`0.000`)** | **`-0.2442` (`0.000`)** |

## 2. Quantile Spreads (Q5 − Q1, 5-Session Net Return, `RELIANCE.NS`)

| Factor | Q1 Mean % | Q5 Mean % | Q5 − Q1 Spread % |
| --- | ---: | ---: | ---: |
| `factor_trend` | `+0.174%` | `-0.664%` | **`-0.838%`** |
| `factor_momentum` | `+0.026%` | `-0.371%` | `-0.397%` |
| `factor_volatility` | `+0.860%` | `-0.361%` | **`-1.221%`** |
| `factor_volume_pressure` | `-0.031%` | `-0.436%` | `-0.405%` |
| `factor_market_regime` | `+0.530%` | `-0.616%` | **`-1.146%`** |

## 3. Cross-Stock Consistency (5-Session Horizon, All 5 NSE Stocks)

| Stock | Trend Dir / Vol | Momentum Dir / Vol | Volatility Dir / Vol | VolPressure Dir / Vol | MktRegime Dir / Vol |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RELIANCE.NS` | `-0.052` / `-0.135` | `-0.036` / `-0.136` | `-0.059` / **`-0.210`** | `-0.016` / `-0.061` | `-0.090` / **`-0.192`** |
| `HDFCBANK.NS` | `-0.131` / `+0.034` | `-0.107` / `+0.009` | `-0.011` / **`-0.249`** | `-0.050` / `+0.023` | `-0.122` / **`-0.186`** |
| `INFY.NS` | `-0.036` / `-0.172` | `+0.007` / `-0.127` | `-0.014` / **`-0.115`** | `-0.015` / `-0.068` | `-0.013` / **`-0.092`** |
| `TCS.NS` | `-0.041` / `-0.151` | `-0.094` / `-0.107` | `-0.052` / **`-0.147`** | `-0.037` / `-0.100` | `-0.009` / **`-0.115`** |
| `ICICIBANK.NS` | `-0.079` / `+0.051` | `-0.043` / `-0.042` | `-0.102` / **`-0.215`** | `-0.022` / `-0.029` | `-0.065` / **`-0.194`** |

## 4. Yearly Instability (`RELIANCE.NS`, 5-Session Direction IC)

| Year | Trend | Momentum | Volatility | VolPressure | MktRegime |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2022` | `-0.3279` | `-0.0907` | `-0.1993` | `+0.0021` | `-0.1687` |
| `2023` | `+0.0070` | `+0.0362` | `+0.0856` | `-0.0212` | `+0.0332` |
| `2024` | **`+0.1210`** | `-0.0190` | `-0.1818` | `-0.0800` | `-0.1878` |
| `2025` | `-0.1335` | `-0.1103` | `-0.0825` | `+0.0077` | `-0.0733` |
| `2026` | **`-0.3619`** | `-0.1133` | `-0.2593` | `-0.0201` | `-0.2035` |

## 5. Key Signal Verdict
1. **Directional signal is weak, mean-reverting (negative IC), and regime-unstable** — `factor_trend` flipped from `-0.33` (2022) to `+0.12` (2024) to `-0.36` (2026).
2. **`factor_volume_pressure` shows no statistically significant directional or volatility IC** at 5 or 10 sessions (`q > 0.05`).
3. **Volatility signal is genuine, strong, and consistent across 5/5 stocks** (`factor_volatility` and `factor_market_regime` both predict future realized volatility with `FDR q ≈ 0.000`).
4. **Statistical correlation ≠ tradable alpha** — overlapping forward labels reduce effective sample size (`N_eff ≈ N / 5`).
