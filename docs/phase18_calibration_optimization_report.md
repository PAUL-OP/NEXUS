# NEXUS Trade — Phase 18: Calibration and Decision Optimization

> **Strict Experimental Controls:** Production configurations (`config/*.yaml`), `v1_base` checkpoints, model architecture, risk settings, holding period (`7` sessions), and historical `data/reports/*` files were **preserved unchanged**. All evaluations used the corrected `label_maturity_date`-aware monthly retraining engine strictly on **pre-2026 data (`2024-01-01` to `2025-12-26`, `492` sessions)**.

---

## 1. Experiment Methodology

Five controlled configurations were evaluated identically on `2024-01-01..2025-12-26` (and calibration metrics on the 4 pre-2026 walk-forward folds, `n = 441`):
- **A (Baseline):** `isotonic` — `base_confidence_threshold = 0.40`
- **B:** `temperature` — `base_confidence_threshold = 0.37` (`min_threshold = 0.37`)
- **C:** `temperature` — `base_confidence_threshold = 0.38` (`min_threshold = 0.38`)
- **D:** `temperature` — `base_confidence_threshold = 0.39` (`min_threshold = 0.39`)
- **E:** `temperature` — `base_confidence_threshold = 0.40` (`min_threshold = 0.40`)

---

## 2. Calibration Comparison (Pre-2026 Walk-Forward, `n = 441`)

| Method | Log Loss | Brier Score | Top-Label ECE | Per-Class ECE (`SELL / HOLD / BUY`) |
|---|---:|---:|---:|---|
| Raw | 1.09563 | 0.66287 | 0.09291 | `0.10965 / 0.06895 / 0.05269` |
| A. Isotonic (Prod) | 1.87816 | 0.75631 | 0.17611 | `0.20464 / 0.08705 / 0.13000` |
| **B–E. Temperature** | **1.08263** | **0.65697** | **0.02772** | **`0.06498 / 0.05087 / 0.00638`** |

### Reliability Summary (`BUY` Class)
- **Isotonic:** `0.0–0.2` (`n=59`, pred `0.144` vs obs `0.407`), `0.2–0.4` (`n=223`, `0.331` vs `0.368`), `0.4–0.6` (`n=102`, `0.480` vs `0.333`), `0.6–0.8` (`n=55`, `0.669` vs `0.346`), `0.8–1.0` (`n=2`, `0.911` vs `0.500`).
- **Temperature:** `0.2–0.4` (`n=374`, pred `0.352` vs obs `0.353`), `0.4–0.6` (`n=67`, pred `0.437` vs obs `0.418`).

---

## 3. Confidence Distribution Analysis (Why Trade Frequency Drops)

Quantiles of `max_prob` across `n = 441` walk-forward predictions:

| Method | P10 | P25 | Median (P50) | P75 | P90 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.3985 | 0.4247 | 0.4628 | 0.5231 | 0.5947 | 0.7393 |
| **Isotonic** | 0.3976 | 0.4479 | **0.5045** | **0.6213** | **0.7052** | **1.0000** |
| **Temperature** | 0.3485 | 0.3600 | **0.3816** | **0.4082** | **0.4360** | **0.5755** |

**Explanation:** Isotonic regression artificially pushes the median `max_prob` to `0.5045` (and max to `1.0000`), easily clearing both `T_adaptive` and `entropy <= 0.980`. Temperature scaling compresses probabilities honestly toward the true 3-class base rates (`median = 0.3816`), which causes most predictions to sit above the `0.980` normalized-entropy gate and dramatically lowers trade frequency (`8–14` vs `43` trades).

### Confidence Bucket Accuracy (`n = 441`)
| Bucket | Raw (`n` / Acc%) | Isotonic (`n` / Acc%) | Temperature (`n` / Acc%) |
|---|---|---|---|
| `0.35–0.40` | `47` / 42.55% | `77` / 33.77% | `249` / 40.96% |
| `0.40–0.45` | `146` / 35.62% | `46` / 34.78% | `117` / 37.61% |
| `0.45–0.50` | `99` / 37.37% | `80` / 33.75% | `20` / 60.00% |
| `0.50–0.60` | `106` / 41.51% | `117` / 45.30% | `3` / 33.33% |
| `0.60–1.00` | `42` / 57.14% | `121` / 29.75% | `0` / — |

---

## 4. Trading Performance Comparison (`2024–2025`, `492` Sessions)

| Configuration | Net Ret | Max DD | Sharpe | Sortino | PF | Win Rate | Trades | Avg Trade Ret | Exposure | Costs (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Isotonic (`0.40`, Prod)** | -1.97% | 2.73% | **-6.239** | **-8.427** | **0.523** | **51.16%** | **43** | **-0.228%** | 2.94% | ₹1,497.59 |
| B. Temperature (`0.37`) | -1.28% | 1.56% | -10.229 | -12.148 | 0.191 | 35.71% | 14 | -0.837% | 0.99% | ₹493.77 |
| C. Temperature (`0.38`) | **-1.12%** | **1.40%** | -10.329 | -12.257 | 0.212 | 41.67% | 12 | -0.675% | 0.89% | ₹461.21 |
| D. Temperature (`0.39`) | -1.24% | 1.41% | -10.305 | -12.132 | 0.122 | 36.36% | 11 | -0.843% | 0.85% | ₹424.81 |
| E. Temperature (`0.40`) | -1.42% | 1.55% | -10.443 | -12.173 | 0.072 | 25.00% | 8 | -1.395% | 0.80% | ₹377.71 |

---

## 5. Decision-Quality Analysis

| Configuration | `BUY / SELL` | HOLD % | BUY Prec | SELL Prec | Unc Rejected | Profitable Opps Rejected | False HC (`>=0.50`) | Trades (`Bull / Bear / Side / HVol`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A. Isotonic (`0.40`) | `44 / 27` | 85.54% | 31.82% | 44.44% | 74 | 27 | `144 / 254` | `15 / 5 / 10 / 13` |
| B. Temperature (`0.37`) | `14 / 7` | 95.72% | 35.71% | 57.14% | 346 | 138 | **`17 / 22`** | `7 / 3 / 2 / 2` |
| C. Temperature (`0.38`) | `12 / 7` | 96.13% | 41.67% | 57.14% | 362 | 139 | **`17 / 22`** | `7 / 3 / 1 / 1` |
| D. Temperature (`0.39`) | `11 / 6` | 96.54% | **45.45%** | **66.67%** | 367 | 143 | **`17 / 22`** | `6 / 3 / 2 / 0` |
| E. Temperature (`0.40`) | `8 / 3` | 97.76% | 25.00% | **66.67%** | 394 | 157 | **`17 / 22`** | `6 / 1 / 1 / 0` |

- Temperature scaling slashed false high-confidence (`>= 0.50`) predictions by **88%** (`144 → 17`) and improved `SELL` precision (`57%–67%` vs `44%`), but rejected `138–157` profitable opportunities via the unchanged entropy gate (`0.980`).

---

## 6. Statistical Uncertainty (Block Bootstrap 95% CIs, `1,000` Resamples)

| Configuration | `B=5` Net Ret CI | `B=10` Net Ret CI | `B=20` Net Ret CI | `B=10` MaxDD CI |
|---|---|---|---|---|
| A. Isotonic (`0.40`) | `[-4.93%, +1.24%]` | `[-4.99%, +1.00%]` | `[-5.37%, +0.77%]` | `[0.94%, 5.29%]` |
| B. Temperature (`0.37`) | `[-3.07%, +0.20%]` | `[-3.06%, +0.15%]` | `[-3.21%, +0.02%]` | `[0.36%, 3.28%]` |
| C. Temperature (`0.38`) | `[-2.88%, +0.37%]` | `[-2.84%, +0.29%]` | `[-2.99%, +0.07%]` | `[0.27%, 3.13%]` |
| D. Temperature (`0.39`) | `[-3.03%, +0.20%]` | `[-2.96%, +0.15%]` | `[-3.09%, -0.07%]` | `[0.32%, 3.23%]` |
| E. Temperature (`0.40`) | `[-3.26%, +0.06%]` | `[-3.22%, +0.03%]` | `[-3.31%, -0.11%]` | `[0.36%, 3.41%]` |

---

## 7. Recommendation

**Retain the existing production configuration (`isotonic`, `base_confidence_threshold = 0.40`).**

Although temperature scaling is vastly superior on **probability calibration** (`ECE = 0.028` vs `0.176`) and eliminates false high-confidence signals (`17` vs `144`), lowering the confidence threshold alone (`0.37–0.40`) while keeping `max_normalized_entropy = 0.980` fixed reduces trade count to `8–14` trades over 2 years and **worsens per-trade quality** (PF `0.072–0.212` vs `0.523`; avg trade `-0.675%` to `-1.395%` vs `-0.228%`). Its smaller total loss (`-1.12%` vs `-1.97%`) is strictly an effect of sitting in cash `96%+` of the time.

## 8. Limitations

- Small trade counts under temperature scaling (`8–14` trades) yield wide bootstrap uncertainty and limited statistical power.
- Fixing `max_normalized_entropy = 0.980` confounded the threshold sweep for temperature scaling (which compresses entropy above `0.980`). A future authorized experiment would need to jointly evaluate `temperature` with a relaxed entropy gate (or pure probability-ranking gate) on multi-stock NSE data.
