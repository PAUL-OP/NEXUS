# Phase 22 — Signal Edge Investigation Report

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, feature definitions, transaction costs (`0.37%` RT), and historical `data/reports/*` files were **preserved unchanged**. All experiments ran on the pre-registered 5-stock NSE basket (`RELIANCE.NS`, `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`) over **pre-2026 data (`2024-01-01` to `2025-12-26`)** using the corrected `label_maturity_date`-aware engine.

---

## 1. Executive Summary

1. **Root Cause Confirmed — Lack of Directional Signal Edge:** Across `2,448` pooled out-of-sample predictions (`5` NSE large-caps, `2024–2025`), the full five-factor XGBoost model has **zero rank correlation** with 5-session forward net returns (`Spearman ρ = -0.0006`, `p = 0.9754`) and `34.40%` balanced accuracy (barely above `33.33%` random chance).
2. **Market Drift vs. Alpha:** Across horizons `1, 3, 5, 7, 10` sessions, `BUY` mean gross returns (`+0.052% → +0.355%`) are nearly **indistinguishable** from `SELL` mean gross returns (`+0.035% → +0.398%`). The model does not separate winners from losers; it reflects baseline NSE equity drift, which is smaller than `0.37%` round-trip delivery friction at `<= 10`-session horizons.
3. **Model Complexity Hurts Out-of-Sample:** Single-factor diagnostic models using **Volatility** (`+0.06%` mean net BT, `35.40%` bal acc) and **Momentum** (`-0.37%`, `35.24%`, `ρ = +0.0391`, `p = 0.0531`) outperform the full 5-factor model (`-1.47%`, `34.40%`, `ρ = -0.0006`). Removing **Trend** alone improves mean net return from `-1.47% → -0.50%` and log loss from `1.897 → 1.520`.

---

## 2. Factor Ablation (`2.5× ATR`, Static XGBoost, Pooled 5 Stocks)

| Configuration | Log Loss | Brier | ECE | Bal Acc | BUY Prec | SELL Prec | Spearman `ρ` | `p`-value | Mean Net BT Ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full (5 factors)** | 1.89664 | 0.71182 | 0.09327 | 34.40% | 38.22% | 40.94% | -0.0006 | 0.9754 | -1.47% |
| Without `trend` | 1.52030 | 0.68952 | 0.06837 | 34.64% | 36.99% | 41.78% | +0.0162 | 0.4219 | -0.50% |
| Without `momentum` | 1.44840 | 0.69102 | 0.08454 | 33.81% | 37.56% | 40.25% | +0.0124 | 0.5390 | -1.21% |
| Without `volatility` | 1.82076 | 0.71741 | 0.12803 | 33.68% | 35.55% | 40.67% | -0.0265 | 0.1905 | -1.64% |
| Without `volume_pressure` | 1.73660 | 0.70533 | 0.08570 | 34.11% | 37.24% | 40.63% | -0.0040 | 0.8414 | -1.03% |
| Without `market_regime` | 1.87111 | 0.70287 | 0.07507 | 34.25% | 39.43% | 40.36% | +0.0135 | 0.5033 | -0.88% |
| Only `trend` | 1.86466 | 0.72140 | 0.15431 | 33.16% | 36.12% | 40.03% | +0.0199 | 0.3245 | -1.88% |
| Only `momentum` | **1.17009** | **0.66247** | **0.03046** | 35.24% | 37.41% | **42.72%** | **+0.0391** | 0.0531 | -0.37% |
| **Only `volatility`** | 1.49895 | 0.68968 | 0.07330 | **35.40%** | **39.04%** | 41.53% | +0.0324 | 0.1092 | **+0.06%** |
| Only `volume_pressure` | 1.40975 | 0.68623 | 0.08119 | 32.97% | 36.56% | 39.11% | +0.0044 | 0.8268 | -2.26% |
| Only `market_regime` | 1.57174 | 0.69342 | 0.08961 | 31.38% | 34.11% | 38.58% | -0.0289 | 0.1527 | -0.46% |

*Multiple-comparison note: Across 11 tests (Bonferroni threshold `α = 0.05 / 11 = 0.0045`), **no** factor configuration reaches statistical significance on Spearman `ρ`.*

---

## 3. Directional Prediction & Horizon Analysis (Correlated Block Bootstrap)

| Horizon (d) | BUY `n` | BUY Mean Gross | BUY Median Gross | BUY Mean Net (`-0.37%`) | BUY Net 95% CI (Corr. Block) | BUY Gross >0% | SELL `n` | SELL Mean Gross | SELL Hit <0% |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 777 | +0.052% | +0.037% | -0.318% | `[-0.449%, -0.222%]` | 51.22% | 1,666 | +0.035% | 50.84% |
| 3 | 777 | +0.117% | +0.058% | -0.253% | `[-0.543%, +0.055%]` | 51.48% | 1,666 | +0.126% | 48.62% |
| 5 | 777 | +0.223% | +0.329% | -0.147% | `[-0.615%, +0.308%]` | 54.83% | 1,666 | +0.194% | 47.96% |
| 7 | 774 | +0.296% | +0.575% | -0.074% | `[-0.728%, +0.509%]` | 56.46% | 1,661 | +0.284% | 47.56% |
| 10 | 768 | +0.355% | +0.705% | -0.015% | `[-1.016%, +0.727%]` | 56.51% | 1,655 | +0.398% | 45.74% |

- **Measured Finding:** At `10` sessions, `SELL` signals actually gained **`+0.398%`** gross vs `+0.355%` for `BUY` signals. There is no directional edge separating `BUY` from `SELL`.

---

## 4. Benchmark Comparison (`2024–2025`, 5-Stock Basket)

| Strategy | Mean Net Ret | Median Net Ret | Mean Max DD | Median PF | Median WR | Total Trades |
|---|---:|---:|---:|---:|---:|---:|
| Buy & Hold | +13.81% | +15.85% | 24.30% | — | — | 0 |
| Weighted 5-Factor Baseline | -1.10% | -1.32% | 2.64% | 0.341 | 18.75% | 64 |
| Static XGBoost (`2.5× ATR`) | -1.47% | -1.75% | 2.34% | **0.663** | **42.86%** | 168 |
| **Full NEXUS (`2.5× ATR`)** | **-1.13%** | **-1.07%** | **1.56%** | 0.564 | 41.67% | 153 |
| Full NEXUS (`2.0× ATR` Ref) | -1.54% | -1.42% | 2.09% | 0.523 | 38.46% | 163 |

### Simple Rule Signal Baselines (5-Session Forward Net Return, `-0.37%` RT)
- **Simple Momentum (`ROC_10 > 0`):** `n = 1,328`, mean `-0.304%`, WR `43.75%`.
- **MA Trend (`EMA_20 > EMA_50`):** `n = 1,436`, mean `-0.122%`, WR `46.94%`.

---

## 5. Cost-Aware Margin Bucket Analysis (Full 5-Factor Model)

| Margin Bucket (`P_buy - P_sell`) | Count | Mean 5d Net Return | Net Win Rate |
|---|---:|---:|---:|
| `[-1.0, -0.2)` | 118 | **+0.148%** | 43.22% |
| `[-0.2, +0.0)` | 1,553 | -0.203% | 45.46% |
| `[+0.0, +0.2)` | 330 | -0.019% | 50.91% |
| `[+0.2, +0.4)` | 126 | -0.311% | 44.44% |
| `[+0.4, +1.0)` | 321 | -0.215% | 49.22% |

- **Measured Finding:** Net forward return is **not monotonically increasing** with predicted margin. The strongest negative-margin bucket (`[-1.0, -0.2)`) actually outperformed the strongest positive-margin buckets (`[+0.2, +1.0)`).

---

## 6. Measured Findings vs. Hypotheses vs. Recommendations

- **Measured Findings:**
  1. Full five-factor XGBoost has `ρ = -0.0006` (`p = 0.9754`) and fails to beat random class separation (`34.40%` bal acc).
  2. `BUY` and `SELL` predictions earn virtually identical gross forward returns across `1–10` sessions.
  3. Overfitting/noise from combining 5 correlated daily technical factors worsens calibration (`log_loss = 1.897`) vs single-factor `momentum` (`1.170`).
- **Hypothesis:** Short-horizon (`5`-session) single-stock technical indicators on liquid NIFTY 50 equities are near-efficient and lack sufficient signal-to-noise ratio to overcome `0.37%` NSE delivery costs.
- **Recommended Next Steps:**
  1. **Keep production frozen for the hackathon demo** — the engineering, leakage-free backtester, risk controls, uncertainty gating, and honest validation pipeline are complete and verified.
  2. **Future research (post-hackathon):** Test **cross-sectional relative-strength ranking** (long top-decile NSE 50 momentum/low-vol monthly, 20-session horizon) or add **orthogonal non-price features** (earnings/fundamentals, delivery-volume % from NSE bhavcopy, sector-relative spreads).
