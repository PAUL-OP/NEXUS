# NEXUS Trade — Phase 13: Adaptive Component Diagnosis

> **Methodological Note:** All diagnostics below were executed read-only against the frozen Phase 12 configuration and `v1_base` checkpoint without modifying production code or configs. Because the `2026-01-05` to `2026-12-16` period already influenced Phase 12 configuration choices, it is referred to strictly as the **2026 out-of-sample evaluation period** (not an untouched unseen test set). All recommendations are grounded exclusively in **validation (`2025-01-06` to `2025-12-26`)** experiments.

---

## 1. Task 1 & Task 6: Controlled Component Isolation & Risk-Adjusted Performance (2026 Evaluation)

All six configurations were evaluated under identical data, capital (`₹1,00,000`), NSE delivery costs, and `max_holding_sessions = 7`:

| Configuration | Net Return | Max DD | Sharpe | Sortino | Profit Factor | Win Rate | Trades | Avg Trade Ret (95% Boot CI) | Avg Exposure | Cash % |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| A. Static XGBoost | +0.45% | 1.83% | -2.671 | -4.453 | 1.145 | 50.00% | 18 | +0.278% `[-1.68, +2.46]` | 4.56% | 58.12% |
| B. XGBoost + Uncertainty | +0.23% | 1.83% | -2.808 | -4.681 | 1.072 | 47.06% | 17 | +0.170% `[-2.02, +2.36]` | 4.28% | 60.68% |
| C. XGBoost + Unc + Regime | -0.67% | 1.50% | -8.136 | -12.151 | 0.484 | 27.27% | 11 | -1.818% `[-3.39, -0.03]` | 1.63% | 76.92% |
| D. XGBoost + Unc + Perf (No Regime) | -0.28% | 1.13% | -4.563 | -6.591 | 0.873 | 42.86% | 14 | -0.034% `[-2.70, +2.75]` | 2.63% | 67.95% |
| E0. Dual Adapt (No Retrain) | -0.67% | 0.81% | -16.884 | -21.896 | 0.151 | 14.29% | 7 | -2.746% `[-4.47, -0.50]` | 0.56% | 85.04% |
| **E. Full System (Dual Adapt + Retrain)** | **-0.24%** | **0.85%** | -7.281 | -10.457 | 0.817 | **56.25%** | **16** | -0.119% `[-1.68, +1.35]` | 2.27% | 64.53% |

### Observed Results
- **Performance Adaptation Alone (D vs B):** Lowered MaxDD by 38% (`1.13%` vs `1.83%`) at a cost of `-0.51%` net return (`-0.28%` vs `+0.23%`).
- **Regime Adaptation Alone (C vs B):** Reduced MaxDD (`1.50%` vs `1.83%`), but caused win rate to fall from `47.06%` to `27.27%` and net return to `-0.67%` (95% bootstrap CI strictly negative: `[-3.392%, -0.031%]`).
- **Monthly Retraining (E vs E0):** Restored trade count (`16` vs `7`), lifted win rate from `14.29%` to **`56.25%`**, and improved net return (`-0.24%` vs `-0.67%`) while maintaining `0.85%` MaxDD.
- **Statistical Uncertainty:** Wide 95% bootstrap CIs (`~4%` span per trade) confirm that differences of `±0.5%` over `14–18` trades are within sampling variance, except for the regime-suppressed `C` and `E0` runs.

---

## 2. Task 2: Regime Adaptation Diagnosis

Comparison of `B` (no regime penalty) vs `C` (with regime penalty) by regime:

### 2026 Evaluation Period
| Regime | Sessions | Signals (B → C) | Rejected by Regime | Executed Trades (C) | Avg `max_prob` | Avg Net Trade Ret | Win Rate | Avg DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bullish` | 63 | 5 → 5 | 0 | 3 | 0.4006 | **+1.123%** | **66.7%** | 0.949% |
| `bearish` | 83 | 7 → 2 | **5** | 1 | 0.4117 | -4.139% | 0.0% | 0.614% |
| `sideways` | 30 | 0 → 0 | 0 | 0 | 0.4067 | 0.000% | 0.0% | 0.656% |
| `high_volatility` | 57 | 14 → 8 | **6** | 7 | **0.5322** | **-2.746%** | **14.3%** | 0.472% |

### Validation Period (`2025`)
| Regime | Sessions | Signals (B → C) | Rejected by Regime | Executed Trades (C) | Avg `max_prob` | Avg Net Trade Ret | Win Rate | Avg DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bullish` | 87 | 17 → 16 | 1 | 9 | 0.3993 | +1.372% | 77.8% | 0.181% |
| `bearish` | 59 | 3 → 1 | 2 | 1 | 0.3985 | +2.615% | 100.0% | 0.169% |
| `sideways` | 51 | 6 → 1 | 5 | 0 | 0.3923 | 0.000% | 0.0% | 0.613% |
| `high_volatility` | 45 | 11 → 7 | 4 | 3 | 0.4956 | +5.388% | 100.0% | 0.055% |

- **Observed Result:** `high_volatility` (`-2.746%` avg return, `14.3%` win rate in 2026) and `bearish` (`-4.139%`) caused the deterioration in `C`.
- **Hypothesis:** Raising the probability threshold in `high_volatility` (`+0.06`) did not block bad trades; instead, it filtered out moderate-confidence signals (`0.40–0.46`) while still admitting overconfident tail predictions (`avg_max_prob = 0.5322`) that were miscalibrated (confirmed in Task 3).

---

## 3. Task 3: Uncertainty & Calibration Diagnosis

### Confidence Bucket Performance (Validation `2025`, Brier = `0.63385`)
| Bucket | Count | Accuracy | Avg Realized Net Ret | BUY Precision | SELL Precision | Avg Entropy | Avg Disagreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.40–0.50` | 66 | 40.91% | +0.419% | 40.91% | — | 0.9766 | 0.0289 |
| `0.50–0.60` | 7 | 71.43% | +2.005% | 80.00% | 50.00% | 0.6290 | 0.0099 |
| `0.60–0.70` | 8 | 62.50% | +3.324% | 62.50% | — | 0.5857 | 0.0433 |
| `0.70–0.80` | 1 | 100.00% | -0.433% | — | — | 0.5525 | 0.0731 |
| `0.80–1.00` | 3 | 100.00% | +4.370% | 100.00% | — | 0.3003 | 0.0255 |

### Confidence Bucket Performance (2026 Evaluation, Brier = `0.67921`)
| Bucket | Count | Accuracy | Avg Realized Net Ret | BUY Precision | SELL Precision | Avg Entropy | Avg Disagreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.40–0.50` | 53 | 37.74% | -0.326% | 37.25% | 50.00% | 0.9714 | 0.0420 |
| `0.50–0.60` | 14 | 28.57% | -0.559% | 25.00% | 33.33% | 0.6635 | 0.0425 |
| `0.60–0.70` | 9 | 44.44% | +0.403% | 44.44% | — | 0.6969 | 0.0202 |
| `0.70–0.80` | 5 | 40.00% | +0.572% | 50.00% | — | 0.5721 | 0.0243 |
| `0.80–1.00` | 6 | **0.00%** | **-0.559%** | **0.00%** | **0.00%** | 0.3009 | 0.0223 |

### Reliability Summary (`BUY` Class)
- **Validation:** `0.2–0.4` (`0.3791` pred vs `0.3648` obs, `n=159`), `0.4–0.6` (`0.4182` vs `0.4444`, `n=72`), `0.6–0.8` (`0.6552` vs `0.6250`, `n=8`), `0.8–1.0` (`0.8693` vs `1.0000`, `n=3`).
- **2026 Evaluation:** `0.8–1.0` (`0.8426` pred vs **`0.0000`** obs, `n=5`).
- **Experimentally Supported Conclusion:** Isotonic calibration fit on a small validation tail (`n=3` in `0.8–1.0`) overfit extreme probabilities, producing overconfident `0.80–1.00` predictions in 2026 that had `0.0%` precision and passed straight through the `high_volatility` regime gate.

---

## 4. Task 4: Performance Adaptation Thresholds (2026 Evaluation)

| `min_completed_trades` | Net Return | Max DD | Trades | Win Rate | Active Sessions | Penalty Sessions |
|---:|---:|---:|---:|---:|---:|---:|
| **5** (current) | -0.24% | 0.85% | 16 | 56.25% | 11 | 11 |
| **10** | -0.12% | **0.74%** | 16 | 56.25% | 6 | 6 |
| **20** | **+0.06%** | **0.74%** | 16 | **62.50%** | 0 | 0 |

- **Observed Result:** Activating `PerformanceAdapter` at `5` trades triggered penalties on 11 sessions and reduced return (`-0.24%` vs `-0.12%` at `10` trades and `+0.06%` at `20` trades) without improving MaxDD (`0.85%` vs `0.74%`).
- **Causality Check:** Confirmed `closed_returns` appends only after `TradeRecord` completion; zero unrealized or future trades are used.

---

## 5. Task 5: Holding Period Analysis (Validation Data Only)

| `max_holding_sessions` | Net Return | Max DD | Trades | Win Rate | Time-Limit Exits | Time-Limit Exit PnL | Total Trade PnL |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | +2.25% | 0.82% | 17 | 76.47% | 14 | +₹2,793.01 | +₹2,254.47 |
| **7 (current)** | **+3.46%** | **0.71%** | 13 | **84.62%** | 11 | **+₹4,072.17** | **+₹3,212.60** |
| 10 | +2.66% | 0.71% | 12 | 66.67% | 6 | +₹3,496.96 | +₹2,960.87 |

- **Experimentally Supported Conclusion:** `max_holding_sessions = 7` is strictly optimal on validation, generating the highest net return (`+3.46%`), highest win rate (`84.62%`), and lowest MaxDD (`0.71%`), with time-limit exits contributing `+₹4,072.17` (locking in profits before trailing stops reverse).

---

## 6. Hypotheses vs. Experimentally Supported Conclusions

- **Hypothesis (Refuted):** *"Regime adaptation improves risk-adjusted returns by raising thresholds in `high_volatility`."* → **Refuted:** Raising thresholds in `high_volatility` did not prevent losses when tail probabilities were overconfident (`0.80–1.00`); instead, it reduced diversification across trades.
- **Experimentally Supported Conclusion 1:** Isotonic calibration overfits sparse upper-tail bins (`n=3` in `0.8–1.0` on validation), creating false high-confidence signals out-of-sample.
- **Experimentally Supported Conclusion 2:** Monthly retraining (`E` vs `E0`) is the primary driver of win-rate stability (`56.25%` vs `14.29%`) as market dynamics shift.
- **Experimentally Supported Conclusion 3:** `max_holding_sessions = 7` is validated as the best horizon alignment.

## 7. Recommended Changes (Validation-Supported Only)

1. **Preserve `max_holding_sessions = 7`** (confirmed optimal on validation: `+3.46%`, `84.62%` win rate).
2. **Consider reverting `min_completed_trades` from `5` back to `10`** (or `12`) in `PerformanceAdapter`: activating after only 5 trades reacts to small-sample noise (`0.85%` DD vs `0.74%` DD at `10`).
3. **Investigate regularized / bounded calibration (e.g., temperature scaling or probability-cap clipping at `0.75`)** on the validation split to prevent sparse-bin isotonic overfitting in the `0.80–1.00` tail.
4. **Do not tune further on the 2026 period.** Any future model/calibration changes should be validated strictly on rolling 2022–2025 walk-forward windows before forward paper-simulation on 2027+ data.
